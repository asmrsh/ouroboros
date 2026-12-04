"""Build paired bilingual schedules with and without a real terminal lookup."""

import argparse
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript, turn_messages
from codex_preamble_curriculum import make_preamble
from grounded_repair_curriculum import run
from local_agent_cases import write_rows


ENGLISH_ROOMS = ("Alder Annex", "Harbor Studio", "Lantern Workshop", "Orchid Gallery", "Cobalt Office", "Pear Hall")
CHINESE_ROOMS = ("银杉工坊", "白鹭展室", "海湾小厅", "月桂教室", "青瓷会馆", "芦苇书室")


def examples(seed, groups):
    rng = Random(seed)
    with TemporaryDirectory(prefix="ouroboros-schedule-tool-") as directory:
        root = Path(directory)
        for index in range(groups):
            english = index % 2 == 0
            old, new, elsewhere = rng.sample(ENGLISH_ROOMS if english else CHINESE_ROOMS, 3)
            hour, minute = rng.randrange(8, 21), rng.randrange(0, 60, 5)
            initial_time = f"{hour:02}:{minute:02}"
            updated_time = f"{hour + 1:02}:{minute:02}"
            filename = f"agenda_{rng.getrandbits(28):07x}.txt"
            file = root / filename
            file.write_text(new + "\n", encoding="utf-8")
            lookup = run(root, ["cat", "--", filename])
            observed = lookup[1].strip()
            if observed != new:
                raise ValueError("The recorded room differs from the terminal output.")
            if english:
                event = rng.choice(("poster review", "equipment handoff", "design check", "training session"))
                prompt = (f"The {event} is at {initial_time} in {old}. {elsewhere} hosts a different event. "
                          "Confirm our plan in a sentence.")
                first = f"The {event} is at {initial_time} in {old}."
                typed = (f"The venue changed to {new}. Keep the time and write the updated plan in one sentence.")
                from_file = (f"The venue changed. Read {filename} with the terminal to find the new room. "
                             "Keep the original time and write the updated plan in a sentence.")
                revised = f"The {event} is now in {observed} at {initial_time}."
                followup = f"Move it to {updated_time}. Keep the current venue and give only the final plan."
                final = f"The {event} is in {observed} at {updated_time}."
            else:
                event = rng.choice(("样稿评审", "设备交接", "手作培训", "相册复核"))
                prompt = f"{event}定在 {initial_time}，地点是{old}。{elsewhere}是另一场活动。请用一句话确认我们的安排。"
                first = f"{event}定在 {initial_time}，地点是{old}。"
                typed = f"地点换成{new}。时间保持原样，用一句话说改后的安排。"
                from_file = f"地点改了。请用终端读 {filename} 获取新地点，时间照旧，用一句话说改后的安排。"
                revised = f"{event}改在{observed}进行，时间仍是 {initial_time}。"
                followup = f"时间推迟到 {updated_time}。地点沿用刚改的地点，只说最终安排。"
                final = f"{event}定在 {updated_time}，地点是{observed}。"
            preamble = make_preamble(rng, 6) if (index // 2) % 2 else None
            facts = ({"event": event, "time": initial_time, "room": old, "stale": [elsewhere]},
                     {"event": event, "time": initial_time, "room": new, "stale": [old, elsewhere]},
                     {"event": event, "time": updated_time, "room": new, "stale": [old, elsewhere, initial_time]})
            for middle, commands in ((typed, ()), (from_file, (lookup,))):
                row = transcript(prompt, (), first)
                row["messages"].extend(turn_messages(middle, commands, revised))
                row["messages"].extend(turn_messages(followup, (), final))
                if commands:
                    row["tools"] = transcript(middle, commands, revised)["tools"]
                if preamble:
                    row["messages"].insert(1, {"role": "user", "content": preamble})
                yield {**row, "scenario": "schedule_revision", "language": "en" if english else "zh",
                       "tool_required": bool(commands), "group": f"schedule-{seed}-{index}", "facts": facts}
            file.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, default=64)
    parser.add_argument("--seed", type=int, default=233076)
    args = parser.parse_args()
    if args.output.exists() or args.groups < 1:
        parser.error("Use a new dataset path and a positive number of pairs.")
    write_rows(args.output, examples(args.seed, args.groups))
    print(f"Verified {args.groups} bilingual schedule pairs, including {args.groups} real terminal reads.")


if __name__ == "__main__":
    main()
