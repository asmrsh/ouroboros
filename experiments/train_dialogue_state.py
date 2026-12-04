"""Build bilingual state-update transcripts and train a frozen-model evidence head."""

import argparse
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from dialogue_state import DialogueState, FIELDS, SLOTS, decode, encode, labels, render_request, source_text
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, write_rows
from local_hf_generation import LocalHF
from local_responses_gateway import RawQwen
from sft_code_agent import identity


def examples(seed, count, heldout):
    rng = Random(seed)
    with TemporaryDirectory(prefix="ouroboros-state-training-") as work:
        root = Path(work)
        for index in range(count):
            english = bool(index % 2)
            if english:
                event = (rng.choice(("volunteer", "membership", "editorial", "school", "health", "librarian", "equipment"))
                         + " " + rng.choice(("orientation", "review", "handoff", "registration", "briefing", "workshop")))
                stem = rng.sample(("Juniper", "Slate", "Birch", "Alder", "Harbor", "Lantern", "Orchid", "Cobalt", "Pear"), 3)
                old_room, new_room, decoy = (name + " " + rng.choice(("Hall", "Commons", "Pavilion", "Staging Room", "Workshop", "Annex")) for name in stem)
            else:
                event = rng.choice(("报名核对", "志愿培训", "样稿评审", "设备交接", "定稿校验", "作品交流", "课程确认", "验收汇报"))
                stem = rng.sample(("松石", "栖霞", "玉兰", "银杉", "白鹭", "海湾", "月桂", "青瓷", "芦苇"), 3)
                old_room, new_room, decoy = (name + rng.choice(("会议室", "活动室", "报告厅", "小厅", "工作室")) for name in stem)
            hour, minute = rng.randrange(8, 21), rng.choice((5, 10, 20, 25, 35, 40, 50))
            old_time, new_time = f"{hour:02}:{minute:02}", f"{hour + 1:02}:{minute:02}"
            filename = f"room-{rng.getrandbits(28):07x}.txt"
            lookup = bool(index & 2)
            if english:
                initial = (f"The {event} starts at {old_time} in {old_room}. {decoy} is for a different group. Confirm the plan."
                           if heldout else rng.choice((
                               f"The {event} is at {old_time} in {old_room}. {decoy} hosts another group. Confirm our plan.",
                               f"Confirm our schedule: {event} at {old_time} in {old_room}. Ignore the other group using {decoy}.",
                               f"We booked {old_room} for the {event} at {old_time}, not {decoy}. Restate our arrangement.")))
                change = (f"The venue changed. Use the terminal to read {filename}; it contains the new room. Keep the time."
                          if lookup else rng.choice((f"The venue is now {new_room}. Keep the time and tell me the updated plan.",
                                                     f"Move the venue to {new_room}. The time remains as before.")))
                final = rng.choice((f"Move it to {new_time}. Keep the updated room and tell me the final plan.",
                                    f"Set the time to {new_time}, leaving the venue unchanged. Write the final arrangement."))
                replies = (f"The {event} is scheduled for {old_time} in {old_room}.",
                           f"The {event} is now in {new_room} at {old_time}.",
                           f"The {event} will take place in {new_room} at {new_time}.")
            else:
                initial = (f"{event}定在 {old_time}，地点是{old_room}。{decoy}是另外一组。请用一句话确认我们的安排。"
                           if heldout else rng.choice((
                               f"{event}安排在{old_room}，{old_time}开始。{decoy}是别组的。请简短确认。",
                               f"请确认{event}的安排。时间是 {old_time}，地点在{old_room}，不是{decoy}。",
                               f"我们的{event}在{old_room}举行，定在 {old_time}。不要与{decoy}的活动混淆。")))
                change = (f"地点改了，用终端读 {filename} 确认新地点，时间照旧。请说改后的安排。" if lookup else
                          rng.choice((f"地点改成{new_room}，时间照旧。请说改后的安排。",
                                      f"把地点换到{new_room}，原定时间不动。重新确认一下。")))
                final = rng.choice((f"时间改成 {new_time}，沿用新地点。只说最后的安排。",
                                    f"时间调整为 {new_time}，地点保持在刚换的地方。告诉我最新安排。"))
                replies = (f"{event}安排在 {old_time}，地点是{old_room}。",
                           f"{event}改在{new_room}进行，时间仍是 {old_time}。",
                           f"{event}定于 {new_time}，地点为{new_room}。")
            history = [("User", initial)]
            targets = ((event, old_time, old_room), (event, old_time, new_room), (event, new_time, new_room))
            for turn, (prompt, reply, values) in enumerate(zip((initial, change, final), replies, targets, strict=True)):
                if turn:
                    history.append(("User", prompt))
                if turn == 1 and lookup:
                    path = root / filename
                    path.write_text(new_room + "\n", encoding="utf-8")
                    _, observed = run(root, ["cat", "--", filename])
                    if observed.strip() != new_room:
                        raise ValueError("The observed venue differs from the fixture.")
                    history.append(("Terminal", observed.strip()))
                    path.unlink()
                item = {"text": source_text(history), "values": dict(zip(FIELDS, values, strict=True)),
                        "language": "English" if english else "Chinese", "request": prompt, "response": reply,
                        "phase": turn, "tool": lookup}
                yield item


def build(args):
    train = list(examples(args.seed, args.groups, False))
    dev = list(examples(args.seed + 2003, args.dev_groups, True))
    args.output.mkdir(parents=True)
    for name, rows in (("train", train), ("dev", dev)):
        write_rows(args.output / f"evidence-{name}.jsonl", rows)
        rendered = []
        for row in rows:
            reply = row["response"]
            for field in FIELDS:
                reply = reply.replace(row["values"][field], SLOTS[field], 1)
            if any(reply.count(slot) != 1 for slot in SLOTS.values()):
                raise ValueError("Each target response must use all three evidence markers exactly once.")
            rendered.append({"messages": [{"role": "system", "content": SYSTEM},
                                           {"role": "user", "content": render_request(row["request"], row["language"])},
                                           {"role": "assistant", "content": reply}]})
        write_rows(args.output / f"renderer-{name}.jsonl", rendered)
    print(f"Prepared {len(train)} dialogue states for training, {len(dev)} held out", flush=True)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def cached(backend, rows):
    result = []
    for start in range(0, len(rows), 12):
        batch = rows[start:start + 12]
        f, s, m, offsets = encode(backend.model, backend.tokenizer, [r["text"] for r in batch])
        targets = [labels(row["text"], points, row["values"]) for row, points in zip(batch, offsets, strict=True)]
        result.append((f, s, m, torch.tensor(targets), offsets, batch))
    return result


@torch.inference_mode()
def grade(head, groups):
    seen = full = accepted = correct = 0
    per_field = dict.fromkeys(FIELDS, 0)
    for features, summary, mask, _, offsets, rows in groups:
        for scores, points, row in zip(head(features, summary, mask), offsets, rows, strict=True):
            seen += 1
            prediction = decode(row["text"], points, scores, 0.0)
            full += int(prediction == row["values"])
            if prediction:
                for field in FIELDS:
                    per_field[field] += prediction[field] == row["values"][field]
            admitted = decode(row["text"], points, scores, 0.22)
            accepted += int(admitted is not None)
            correct += int(admitted == row["values"])
    return {"states": seen, "exact": full, "per_field": per_field,
            "accepted": accepted, "accepted_exact": correct}


def train(args):
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    raw = RawQwen(args.model)
    raw.tokenizer.pad_token = raw.tokenizer.eos_token
    backend = LocalHF("dialogue-state", args.model, raw.tokenizer, args.threads)
    training, dev = cached(backend, read(args.train)), cached(backend, read(args.dev))
    width, rank = backend.model.config.hidden_size, 96
    head = DialogueState(width, rank)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    print(json.dumps({"before": grade(head, dev)}), flush=True)
    best = None
    for epoch in range(1, args.epochs + 1):
        order = rng.sample(training, len(training))
        for features, summary, mask, targets, _, _ in order:
            scores = head(features, summary, mask)
            loss = F.cross_entropy(scores.flatten(0, 1), targets.flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metrics = grade(head, dev)
        incorrect = metrics["accepted"] - metrics["accepted_exact"]
        score = metrics["accepted_exact"] - 2 * incorrect, metrics["exact"]
        if best is None or score > best[0]:
            best = score, epoch, {key: value.detach().clone() for key, value in head.state_dict().items()}
        if epoch % 5 == 0 or epoch == args.epochs:
            print(json.dumps({"epoch": epoch, **metrics}), flush=True)
    _, chosen_epoch, best_weights = best
    head.load_state_dict(best_weights)
    args.output.mkdir(parents=True)
    torch.save({"rank": rank, "width": width, "weights": head.state_dict(), "threshold": 0.22,
                "base_sha256": identity(args.model / "model.safetensors"),
                "tokenizer_sha256": identity(args.model / "tokenizer.json")}, args.output / "head.pt")
    report = {"selected_epoch": chosen_epoch, **grade(head, dev)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": report}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    collect = sub.add_parser("build")
    collect.add_argument("output", type=Path)
    collect.add_argument("--groups", type=int, default=220)
    collect.add_argument("--dev-groups", type=int, default=32)
    run = sub.add_parser("train")
    for name in ("model", "train", "dev", "output"):
        run.add_argument(name, type=Path)
    run.add_argument("--epochs", type=int, default=30)
    run.add_argument("--threads", type=int, default=5)
    for command in (collect, run):
        command.add_argument("--seed", type=int, default=233121)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory.")
    if args.mode == "build":
        build(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
