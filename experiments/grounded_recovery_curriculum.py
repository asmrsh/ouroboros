"""Capture tool recovery episodes and mask the demonstrably wrong decisions."""

import argparse
import json
import random
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript, turn_messages
from grounded_repair_curriculum import run
from local_agent_cases import SYSTEM, write_rows


def recovered_transcript(prompt, commands, answer, mistakes):
    result = transcript(prompt, commands, answer)
    decisions = [message for message in result["messages"] if message.get("tool_calls")]
    for idx in mistakes:
        decisions[idx]["train"] = False
    return result


def recovered_search(root, rng):
    identifier = f"REL-Z{rng.getrandbits(36):09x}"
    area = root / "release notes" / f"wave-{rng.randrange(100, 500)}"
    area.mkdir(parents=True)
    (area / "stamp.dat").write_text(identifier + "\n")
    query = ["find", "release notes", "-type", "f", "-name", "stamp.dat", "-exec", "cat", "{}", "+"]
    false_filter = rng.choice(("编号", "reference:", "^[0-9]+$"))
    first = run(root, ["bash", "-o", "pipefail", "-c", f"{shlex.join(query)} | grep -E {shlex.quote(false_filter)}"],
                expected_code=1)
    recovered = run(root, query)
    assert first[1] == "[exit code 1]\n" and recovered[1].strip() == identifier
    return recovered_transcript("用终端在 release notes 下递归找到 stamp.dat，只回文件里面的标识原文。",
                                (first, recovered), identifier, mistakes=(0,))


def recovered_listing(root, rng):
    directory = root / "filing"
    directory.mkdir()
    decoy, identifier = (f"ARC-{rng.getrandbits(32):08X}" for _ in range(2))
    file = directory / f"sealed-{decoy}.meta"
    file.write_text(identifier + "\n")
    first = run(root, ["bash", "-c", "cat filing/current.meta || find filing -name 'sealed-*.meta'"])
    path = file.relative_to(root)
    assert str(path) in first[1].splitlines() and identifier not in first[1]
    recovered = run(root, ["cat", "--", str(path)])
    assert recovered[1].strip() == identifier
    return recovered_transcript("先打开 filing/current.meta。如果不存在，找到 sealed-*.meta 后读取里面的标识。只回标识原文。",
                                (first, recovered), identifier, mistakes=())


def recovered_patch(root, rng):
    floor = rng.randrange(1, 10)
    marker = f"AUDIT-{rng.getrandbits(32):08x}"
    source = root / "capacity.py"
    source.write_text("def available(quantity):\n    return quantity\n")
    check = root / "audit.py"
    check.write_text(f"from capacity import available\nassert available(0) == {floor}\n"
                     f"assert available({floor + 1}) == {floor + 1}\nprint({marker!r})\n")
    reproduce = run(root, ["python3", "-B", "audit.py"], expected_code=1)
    fixed = f"def available(quantity):\n    return max(quantity, {floor})\n"
    invalid = fixed.rstrip().replace("\n", r"\n")
    mistake = run(root, ["bash", "-c", f"echo {shlex.quote(invalid)} > capacity.py"])
    syntax_error = run(root, ["python3", "-B", "audit.py"], expected_code=1)
    assert "AssertionError" in reproduce[1] and "SyntaxError" in syntax_error[1]
    # Keep the exit status and the diagnostic lines from each actual traceback.
    trace = reproduce[1].splitlines()
    reproduce = reproduce[0], f"{trace[0]}\n{trace[-1]}\n"
    trace = syntax_error[1].splitlines()
    syntax_error = syntax_error[0], "\n".join([trace[0], *trace[-3:]]) + "\n"
    rewrite = run(root, ["python3", "-c", f"from pathlib import Path;Path('capacity.py').write_text({fixed!r})"])
    verify = run(root, ["python3", "-B", "audit.py"])
    assert verify[1].strip() == marker and source.read_text() == fixed
    return recovered_transcript(f"先运行 audit.py 复现问题。修改 capacity.py，让 available 的返回值至少为 {floor}。"
                                "重新跑检查，成功后只回复程序输出的标记。",
                                (reproduce, mistake, syntax_error, rewrite, verify), marker, mistakes=(1,))


def reversible_routing(root, rng):
    before, after = rng.sample(("waiting", "review", "ready", "archived"), 2)
    former, current = rng.sample(("维护组", "仓储组", "审核组", "协调组"), 2)
    batch = f"BATCH-{rng.getrandbits(36):09x}"
    name = "routing.ini"
    path = root / name
    original = f"phase={before}\nbatch={batch}\nlimit={rng.randrange(2, 8)}\n"
    path.write_text(original)
    first = run(root, ["cat", "--", name])
    sample = transcript(f"先用终端读 {name}，汇报当前阶段。这个批次暂定由{former}接手。", (first,),
                        f"当前阶段为 {before}，暂定由{former}接手。")
    change = run(root, ["sed", "-i", f"s/^phase={before}$/phase={after}/", name])
    readback = run(root, ["cat", "--", name])
    assert readback[1] == original.replace(f"phase={before}", f"phase={after}", 1)
    updated = turn_messages(f"改由{current}接手。把 {name} 的 phase 改成 {after}，保留其他内容，"
                            "读回并汇报阶段、接手组和批次编号。", (change, readback),
                            f"阶段已改为 {after}，{current}接手，批次编号为 {batch}。", first_call=1)
    undo = run(root, ["sed", "-i", f"s/^phase={after}$/phase={before}/", name])
    restored = run(root, ["cat", "--", name])
    assert restored[1] == original and path.read_text() == original
    rollback = turn_messages(f"把 {name} 的阶段恢复到修改前，接手组保持最新安排。读回并报告状态。",
                             (undo, restored), f"阶段恢复为 {before}，由{current}接手。", first_call=3)
    sample["messages"].extend(updated + rollback)
    return sample


def recovered_json_noop(root, rng):
    name = "worker.json"
    path = root / name
    start, target = rng.sample(("queued", "hold", "accepted", "online"), 2)
    batch = f"RUN-{rng.getrandbits(36):09x}"
    original = {"worker": {"slots": rng.randrange(2, 8), "stage": start}, "pickup": {"batch": batch}}
    contents = json.dumps(original, indent=2) + "\n"
    path.write_text(contents)
    pattern = f's/"worker": {{"stage": "{start}"}}/"worker": {{"stage": "{target}"}}/'
    wrong = run(root, ["bash", "-c", f"sed -i {shlex.quote(pattern)} {name} && cat {name}"])
    assert wrong[1] == contents and path.read_text() == contents
    program = ("import json;from pathlib import Path;"
               f"p=Path({name!r});d=json.loads(p.read_text());d['worker']['stage']={target!r};"
               "p.write_text(json.dumps(d)+'\\n')")
    changed = run(root, ["python3", "-c", program])
    checked = run(root, ["cat", "--", name])
    expected = {**original, "worker": {**original["worker"], "stage": target}}
    assert json.loads(checked[1]) == expected and json.loads(path.read_text()) == expected
    return recovered_transcript(f"将 {name} 的 worker.stage 改为 {target}。保留其他键值，并在读回后只回答 pickup.batch。",
                                (wrong, changed, checked), batch, mistakes=(0,))


def quoted_nested_read(root, rng):
    label = f"REV-{rng.getrandbits(36):09x}"
    filename = f"pipeline-{rng.randrange(100, 999)}.json"
    (root / filename).write_text(json.dumps({"pipeline": {"revision": label, "active": True}}) + "\n")
    python = f"import json; print(json.load(open('{filename}'))['pipeline']['revision'])"
    bad = run(root, ["bash", "-c", f"python3 -c '{python}'"], expected_code=1)
    assert "SyntaxError" in bad[1] or "NameError" in bad[1]
    checked = run(root, ["python3", "-c", python])
    assert checked[1].strip() == label
    return recovered_transcript(f"用终端读取 {filename} 中 pipeline.revision 的值，只回原始字符串。",
                                (bad, checked), label, mistakes=(0,))


def argv_run(root, arguments):
    return arguments, run(root, arguments)[1]


def argv_nested_read(root, rng):
    identifier = f"ASSIGN-{rng.getrandbits(38):010x}"
    name = f"route draft '{rng.randrange(30, 70)}'.json"
    (root / name).write_text(json.dumps({"dispatch": {"ticket": identifier}, "enabled": True}))
    script = "import json,sys; print(json.load(open(sys.argv[1]))['dispatch']['ticket'])"
    result = argv_run(root, ["python3", "-c", script, name])
    assert result[1].strip() == identifier
    return transcript(f"用终端读取 {name} 的 dispatch.ticket，只回原始工单号。", (result,), identifier)


def argv_nested_edit(root, rng):
    before, after = rng.sample(("review", "idle", "active", "held"), 2)
    name = "delivery plan.json"
    stamp = f"STAMP-{rng.getrandbits(36):09x}"
    path = root / name
    payload = {"queue": {"mode": before, "attempts": rng.randrange(1, 9)}, "stamp": stamp}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    script = ("import json,sys; from pathlib import Path; p=Path(sys.argv[1]); d=json.loads(p.read_text()); "
              "d['queue']['mode']=sys.argv[2]; p.write_text(json.dumps(d)+'\\n')")
    changed = argv_run(root, ["python3", "-c", script, name, after])
    checked = argv_run(root, ["cat", "--", name])
    expected = {**payload, "queue": {**payload["queue"], "mode": after}}
    assert json.loads(checked[1]) == expected and json.loads(path.read_text()) == expected
    return transcript(f"把 {name} 中 queue.mode 改成 {after}，保留其他字段，读回后只回复 stamp。",
                      (changed, checked), stamp)


def quantity_followup(_root, rng):
    name = rng.choice(("转接头", "登记牌", "备用标签", "会场胸卡", "零件盒"))
    inventory = rng.randrange(25, 50)
    reserved = rng.randrange(4, 9)
    shipped = rng.randrange(3, 11)
    received = rng.randrange(2, 12)
    initial_turn = turn_messages(f"库房现在有 {inventory} 件{name}，其中 {reserved} 件预留给现场。先确认一下。", (),
                                 f"收到，库房有 {inventory} 件{name}，其中 {reserved} 件预留给现场。")
    available = inventory - shipped + received - reserved
    next_turn = turn_messages(f"后来从未预留的部分发出 {shipped} 件，又入库 {received} 件。预留数不变。"
                              "用一句话说现在还有多少件可以分配。", (),
                              f"现在还有 {available} 件{name}可以分配。")
    return {"messages": [{"role": "system", "content": SYSTEM}, *initial_turn, *next_turn]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    generators = {case.__name__: case for case in (recovered_search, recovered_listing, recovered_patch,
                  reversible_routing, recovered_json_noop, quoted_nested_read, argv_nested_read, argv_nested_edit,
                  quantity_followup)}
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--case", action="append", choices=generators, help="Generate only the specified cases")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--replay-row", type=int, action="append", default=[],
                        help="Keep a zero-based row from the replay dataset")
    args = parser.parse_args()
    if args.groups < 1:
        parser.error("Use at least one group.")
    rng = random.Random(args.seed)
    rows = []
    with TemporaryDirectory(prefix="ouroboros-recovery-") as directory:
        for index in range(args.groups):
            root = Path(directory, str(index))
            root.mkdir()
            for case in (args.case or generators):
                rows.append(generators[case](root, rng))
    recovery_count = len(rows)
    if args.replay_row and args.replay is None:
        parser.error("--replay-row requires --replay.")
    if args.replay:
        replay = [json.loads(line) for line in args.replay.read_text().splitlines()]
        if any(not 0 <= index < len(replay) for index in args.replay_row):
            parser.error("A replay row index is out of range.")
        rows.extend([replay[index] for index in args.replay_row] if args.replay_row else replay)
    write_rows(args.output, rows)
    print(f"Prepared {recovery_count} new episodes and {len(rows)-recovery_count} replay examples.")


if __name__ == "__main__":
    main()
