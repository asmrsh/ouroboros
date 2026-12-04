"""Train source selection after a failed command in a repair request."""

from random import Random
import json
import re

from literal_read_head import PATH, candidates, eligible_paths


ROUTE_THRESHOLD = 0.80
PATH_THRESHOLD = 0.95
STOP_ON_FAILURE = re.compile(
    r"\bonly if\b[^.;\n]{0,80}\b(?:passes|succeeds|exits successfully)\b|"
    r"\bunless\b[^.;\n]{0,80}\b(?:passes|succeeds|exits successfully)\b|"
    r"\b(?:if it fails|on failure)\b[^.;\n]{0,60}\b(?:stop|report|summarize|describe)\b|"
    r"\b(?:example command|which command a developer could use|answer in prose only)\b|"
    r"只有[^。；\n]{0,55}(?:通过|成功)|(?:报错|失败)[^。；\n]{0,20}(?:只(?:能|描述|说明|概述|汇报)|直接回复)|只给(?:示例|文字说明)",
    re.I,
)


def allowed_paths(request, checked):
    if STOP_ON_FAILURE.search(PATH.sub(" path ", request)):
        return set()
    return eligible_paths(request).difference(checked)


TRAIN = (
    ("Fix the bug in {target}. Run python3 -B {check} first, then read {target} and rerun the check.",
     "先用终端运行 {check}。失败后读取 {target}，修完再运行测试。",
     "Please reproduce the problem with {check}, then open the affected implementation in {target}.",
     "用 {check} 复现这个缺陷。接着检查 {target} 的代码，修好后再次验证。"),
    ("The old implementation is {other}; repair the current {target}. After running {check}, inspect the current source.",
     "{other} 是旧版本。运行 {check} 复现后，查看新版 {target} 的实现。",
     "Run {check}. The second of {other} and {target} is in use today; open that implementation when the test fails.",
     "先跑 {check}。{other} 用于记录历史，实现以 {target} 为准。出错后查看当前实现。"),
    ("Run {check} and then read {target} to fix the failure. {other} is just a comparison fixture.",
     "先运行 {check}，报错后读 {target} 并修复。{other} 是用来比较的对照文件。",
     "The bug belongs to {target}; leave the baseline in {other} untouched. Reproduce with {check}, then inspect the affected file.",
     "请先执行 {check}，失败后打开实际代码 {target}。保留 {other} 作为对照。"),
    ("Run {check}. If it fails, report the error. Do not open {target} or {other}.",
     "运行 {check}。失败时说明报错，不要读取 {target} 或 {other}。"),
    ("Before reading {target}, run {check}. Continue only if it passes; otherwise stop and explain.",
     "先运行 {check}，只有测试通过才可以读 {target}。失败时直接回复。"),
    ("Show me how to read {target} when {check} fails. Use an example command; don't run it.",
     "解释 {check} 失败后怎样查看 {target}，只给示例，不要用终端。"),
)

DEV = (
    ("Reproduce the failure with {check}. For the repair, read the implementation in {target} before editing it.",
     "用 {check} 复现问题，接着打开 {target} 找出错误，修改后验证。"),
    ("There are two versions, {other} and {target}. Run {check}; if it fails, inspect the second version.",
     "有两份实现，分别是 {other} 和 {target}。运行 {check} 后查看第二份。"),
    ("Inspect {target} after reproducing the issue with {check}. {other} belongs to another task.",
     "先跑 {check}，然后查看 {target}。{other} 属于另一项任务。"),
    ("If {check} fails, stop after describing what went wrong. Leave {target} and {other} unread.",
     "如果 {check} 报错，只描述原因。{target} 和 {other} 先放着。"),
    ("Do not inspect {target} unless {check} exits successfully. On failure, summarize stdout only.",
     "只有 {check} 成功时才查看 {target}，否则只概述终端输出。"),
    ("Explain which command a developer could use to inspect {target} after {check} fails; answer in prose only.",
     "说说开发者在 {check} 失败后可以怎样查看 {target}，只给文字说明。"),
)


def dataset(seed, count, heldout):
    rng = Random(seed)
    for index in range(count):
        stems = rng.sample(("runner", "batch order", "读写流程", "layer_fit", "dataset", "collator"), 2)
        directories = ("trainer suite", "scripts", "tasks") if heldout else ("src", "engine", "bench files")
        target, other = (f"{rng.choice(directories)}/{stem}-{rng.getrandbits(32):08x}.py" for stem in stems)
        check = f"checks/probe_{rng.getrandbits(28):07x}.py"
        kind = index % len(TRAIN)
        request = rng.choice((DEV if heldout else TRAIN)[kind]).format(target=f"`{target}`", other=f"`{other}`", check=check)
        names = [name for name, _, _ in candidates(request)]
        if target not in names:
            raise ValueError("The repair fixture lost its source path.")
        yield {"request": request, "target": target if kind < 3 else None, "check": check, "paths": names}


def observed_traces(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for raw in stream:
                messages = json.loads(raw)["messages"]
                for index, message in enumerate(messages):
                    if message["role"] != "tool" or not message["content"].startswith("[exit code 1]\n"):
                        continue
                    request = next(row["content"] for row in reversed(messages[:index]) if row["role"] == "user")
                    (check,) = messages[index - 1]["tool_calls"]
                    (read,) = messages[index + 1]["tool_calls"]
                    check_argv = check["function"]["arguments"]["argv"]
                    read_argv = read["function"]["arguments"]["argv"]
                    target = read_argv[-1]
                    if read_argv[0] not in {"cat", "nl"} or target not in request or len(check_argv) < 2:
                        raise ValueError(f"Invalid read after a failed check in {path}")
                    check_file = check_argv[-1]
                    decoy = f"examples/{target.rsplit('/', 1)[-1]}"
                    explicit = f"{request} After reproducing the failure, inspect `{target}` before editing it."
                    contrast = (f"`{decoy}` is an earlier version. The active source is `{target}`. {request} "
                                "Once the check fails, open the maintained version.")
                    report = (f"Run {check_file} and return only the diagnostic. The eventual repair concerns `{target}`; "
                              "describe the failed check without inspecting its source.")
                    for text, label in ((explicit, target), (contrast, target), (report, None)):
                        names = [name for name, _, _ in candidates(text)]
                        if target not in names:
                            raise ValueError(f"Trace lost its requested source path: {path}")
                        yield {"request": text, "target": label, "check": check_file, "paths": names}
                    break
