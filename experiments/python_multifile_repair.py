"""Plan two independently generated Python edits and test them together."""

from hashlib import sha256
from itertools import product
import json
import re
import shlex

from python_patch_choices import TRIAL_ACCEPTED, TRIAL_REJECTED


MULTIFILE_REQUEST = re.compile(
    r"\b(?:fix|repair|edit|change|modify|update)\b[^.;\n]{0,45}\b(?:both|each|the two)\s+"
    r"(?:python\s+)?(?:source\s+|implementation\s+)?(?:files?|implementations?)\b|"
    r"(?:修复|修改|改动)[^。；\n]{0,30}(?:两个文件|两份实现|每个文件|每个实现)",
    re.I,
)
TWO_LINE_BUDGET = re.compile(r"\b(?:at most|up to|exactly)\s+(?:two|2)\s+(?:existing\s+)?(?:source\s+)?lines\b", re.I)

GROUP_TRIAL = f"""
from contextlib import ExitStack
from hashlib import sha256
import json
from os import fstat
from os.path import samestat
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

spec = json.loads(sys.argv[1])
checked = sys.argv[2:]
base = Path.cwd()

def write(handle, content):
    handle.seek(0)
    handle.write(content)
    handle.truncate()
    handle.flush()

with ExitStack() as opened:
    files = []
    for record in spec:
        name, digest = record[:2]
        edits = [record[2:]] if len(record) == 4 else record[2]
        if not isinstance(edits, list) or not 1 <= len(edits) <= 2:
            raise SystemExit(2)
        path = base / name
        if not path.is_relative_to(base) or path.resolve() != path or not path.is_file():
            raise SystemExit(2)
        handle = opened.enter_context(path.open('r+b'))
        identity = fstat(handle.fileno())
        if any(samestat(identity, old_identity) for _, _, old_identity, _, _ in files):
            raise SystemExit(2)
        original = handle.read()
        if sha256(original).hexdigest() != digest:
            raise SystemExit(2)
        lines = original.splitlines(keepends=True)
        touched = set()
        for number, line in edits:
            if type(number) is not int or not 1 < number <= len(lines) or number in touched:
                raise SystemExit(2)
            if not isinstance(line, str) or '\\n' in line or '\\r' in line:
                raise SystemExit(2)
            touched.add(number)
            current = lines[number - 1]
            suffix = current[len(current.rstrip(b'\\r\\n')):]
            lines[number - 1] = line.encode() + suffix
        files.append((path, handle, identity, original, b''.join(lines)))

    def still_candidate(item):
        path, _, identity, _, candidate = item
        return (not path.is_symlink() and path.is_file() and samestat(path.stat(), identity)
                and path.read_bytes() == candidate)

    accepted = False
    staged = []
    try:
        for item in files:
            path, handle, identity, original, candidate = item
            if not samestat(path.stat(), identity) or path.read_bytes() != original:
                raise SystemExit(2)
            staged.append(item)
            write(handle, candidate)
        with TemporaryFile() as log:
            try:
                checked_ok = subprocess.run(checked, stdout=log, stderr=subprocess.STDOUT, timeout=10).returncode == 0
            except subprocess.TimeoutExpired:
                checked_ok = False
            log.seek(max(0, log.tell() - 1600))
            output = log.read(1600)
        intact = all(still_candidate(item) for item in files)
        accepted = checked_ok and intact
    finally:
        if not accepted:
            for item in reversed(staged):
                _, handle, _, original, _ = item
                if still_candidate(item):
                    write(handle, original)

if not intact:
    raise SystemExit(2)
print({TRIAL_ACCEPTED!r} if accepted else {TRIAL_REJECTED!r})
print(output.decode(errors='replace'), end='')
raise SystemExit(0 if accepted else 1)
"""


def group_trial_argv(sources, choices, check):
    records = [(path, sha256(source.encode()).hexdigest(), *choice) if isinstance(choice[0], int)
               else (path, sha256(source.encode()).hexdigest(), choice)
               for (path, source), choice in zip(sources, choices, strict=True)]
    return ["python3", "-c", GROUP_TRIAL, json.dumps(records, ensure_ascii=False), *check]


def group_trial_choices(argv):
    records = json.loads(argv[3])
    return [(entry[2], entry[3]) if len(entry) == 4 else tuple(map(tuple, entry[2])) for entry in records]


def tracked_group_trial(argv, sources, check):
    if len(argv) != 7 or argv[:3] != ["python3", "-c", GROUP_TRIAL]:
        return False
    try:
        return group_trial_argv(sources, group_trial_choices(argv), check) == argv
    except (IndexError, TypeError, ValueError):
        return False


def ranked_trial(sources, request, diagnostic, check, attempted, rank):
    if rank is None:
        return None
    options = [rank(f"{request}\nFocus on {path}.", diagnostic, source)[:3] for path, source in sources]
    pairs = product(*(enumerate(choices) for choices in options))
    ranking = sorted(pairs, key=lambda pair: (sum(index for index, _ in pair), max(index for index, _ in pair)))
    for pair in ranking:
        argv = group_trial_argv(sources, (choice for _, choice in pair), check)
        if argv not in attempted:
            return argv
    return None


def focused_request(request, path, paths):
    spans = []
    for name in paths:
        escaped = re.escape(name)
        match = re.search(r"\b(?:in|for)\s+(?:`" + escaped + r"`|" + escaped + r")\s*[,：:]", request, re.I)
        if match is None:
            return f"{request}\nFocus on {path}."
        spans.append((match.start(), match.end(), name))
    spans.sort()
    index = next(index for index, (_, _, name) in enumerate(spans) if name == path)
    end = spans[index + 1][0] if index + 1 < len(spans) else len(request)
    specific = request[spans[index][1]:end].strip()
    return specific or f"{request}\nFocus on {path}."


def component_diagnostic(source, diagnostic):
    names = re.findall(r"(?m)^(?:async\s+)?def\s+(\w+)\s*\(", source)
    traces = re.split(r"(?m)(?=^Traceback \(most recent call last\):)", diagnostic)
    if not names or len(traces) < 3:
        return diagnostic
    reference = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
    matching = [trace for trace in traces if reference.search(trace)]
    return "".join(matching) or diagnostic


def repair_step(history, request, propose, rank=None, *, retry_proposals=False, scope_proposals=False):
    from literal_read_head import candidates
    from local_responses_gateway import (EXACT_CHECK_MARKER, EXCLUDES_RECHECK, EXEC_ARGV_PREFIX, REQUESTS_RECHECK,
                                         requests_repair)
    from repair_read_curriculum import allowed_paths

    if not history or not requests_repair(request) or not MULTIFILE_REQUEST.search(request):
        return False, None, None
    (command, directory), status, diagnostic = history[0]
    if status != "1" or directory is not None or not command.startswith(EXEC_ARGV_PREFIX):
        return False, None, None
    try:
        check = shlex.split(command[len(EXEC_ARGV_PREFIX):])
    except ValueError:
        return False, None, None
    rerun_together = re.search(r"\b(?:run|execute)\s+" + re.escape(" ".join(check))
                               + r"\s+(?:once|after)\s+(?:both|all)\b", request, re.I)
    if (len(check) != 3 or check[:2] != ["python3", "-B"]
            or not any(path == check[2] and path.endswith(".py") for path, _, _ in candidates(request))
            or EXCLUDES_RECHECK.search(request)
            or not (REQUESTS_RECHECK.search(request) or rerun_together)):
        return False, None, None
    paths = sorted(path for path in allowed_paths(request, check) if path.endswith(".py"))
    if len(paths) != 2:
        return False, None, None
    def proposal_request(path):
        return focused_request(request, path, paths) if scope_proposals else f"{request}\nFocus on {path}."

    sources = []
    for index, path in enumerate(paths, 1):
        read = ["cat", "--", path]
        if len(history) == index:
            return True, read, None
        key, code, source = history[index]
        if key != (EXEC_ARGV_PREFIX + shlex.join(read), None) or code != "0" or not source.strip():
            return True, None, None
        sources.append((path, source))
    if len(history) == 3:
        choices = [propose(proposal_request(path),
                           component_diagnostic(source, diagnostic) if scope_proposals else diagnostic,
                           source, ()) for path, source in sources]
        if rank is not None and any(choice is None for choice in choices):
            choices = [choice or next(iter(rank(f"{request}\nFocus on {path}.", diagnostic, source)), None)
                       for choice, (path, source) in zip(choices, sources, strict=True)]
        action = group_trial_argv(sources, choices, check) if all(choice is not None for choice in choices) else None
        return True, action, None
    attempted = []
    failure = ""
    for index, ((trial, workdir), code, stdout) in enumerate(history[3:], 3):
        if workdir is not None or not trial.startswith(EXEC_ARGV_PREFIX):
            return True, None, None
        try:
            argv = shlex.split(trial[len(EXEC_ARGV_PREFIX):])
        except ValueError:
            return True, None, None
        if not tracked_group_trial(argv, sources, check):
            return True, None, None
        receipt = stdout.partition("\n")[0]
        if (code, receipt) == ("1", TRIAL_REJECTED):
            attempted.append(argv)
            failure = stdout.partition("\n")[2]
        elif (code, receipt) == ("0", TRIAL_ACCEPTED):
            if len(history) == index + 1:
                return True, check, None
            key, exit_code, output = history[-1]
            marker = output.strip().splitlines()[-1] if output.strip() else ""
            if (len(history) == index + 2 and key == (command, None) and exit_code == "0"
                    and EXACT_CHECK_MARKER.search(request) and re.fullmatch(r"[\w][\w.-]{0,127}", marker)):
                return True, None, marker
            return True, None, None
        else:
            return True, None, None
    if retry_proposals and len(attempted) == 1:
        edits = group_trial_choices(attempted[0])
        def rejected(choice, source):
            feedback = component_diagnostic(source, failure) if scope_proposals else failure
            lines = (choice,) if isinstance(choice[0], int) else choice
            return tuple((number, line, feedback) for number, line in lines)

        choices = [propose(proposal_request(path),
                           component_diagnostic(source, diagnostic) if scope_proposals else diagnostic,
                           source, rejected(choice, source))
                   for (path, source), choice in zip(sources, edits, strict=True)]
        choices = [choice if choice is not None else previous for choice, previous in zip(choices, edits, strict=True)]
        action = group_trial_argv(sources, choices, check)
        if action not in attempted:
            return True, action, None
    action = ranked_trial(sources, request, diagnostic, check, attempted, rank) if len(attempted) < 8 else None
    if action is not None:
        return True, action, None
    answer = ("联合检查未通过，已回滚两处候选改动。" if re.search(r"[\u3400-\u9fff]", request)
              else "The combined check failed. Both trial edits were rolled back.")
    return True, None, answer
