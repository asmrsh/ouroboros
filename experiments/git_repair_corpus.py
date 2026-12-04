"""Collect Python repairs proven by a regression test from the same Git commit."""

import argparse
import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def git(repo, *args, **kwargs):
    return subprocess.check_output(["git", "-C", repo, *args], **kwargs)


def blob(repo, revision, path):
    return git(repo, "show", f"{revision}:{path}").decode()


def changed_python(repo, commit):
    diff = git(repo, "diff-tree", "--no-commit-id", "-r", "-z", "--name-status",
               "--no-renames", commit + "^", commit).decode()
    rows = diff.split("\0")[:-1]
    for action, path in zip(rows[::2], rows[1::2], strict=True):
        if action in ("A", "M") and path.endswith(".py"):
            yield action, path


def test_functions(source):
    def collect(body, prefix=""):
        for node in body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                yield from collect(node.body, prefix + node.name + "::")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                yield prefix + node.name, ast.dump(node)

    return dict(collect(ast.parse(source).body))


def changed_span(old, new):
    before, after = old.splitlines(keepends=True), new.splitlines(keepends=True)
    start = 0
    while start < min(len(before), len(after)) and before[start] == after[start]:
        start += 1
    before_end, after_end = len(before), len(after)
    while before_end > start and after_end > start and before[before_end - 1] == after[after_end - 1]:
        before_end -= 1
        after_end -= 1
    if not 0 < max(before_end - start, after_end - start) <= 24:
        return None
    return {"start_line": start + 1, "prefix": "".join(before[max(0, start - 20):start]),
            "removed": "".join(before[start:before_end]), "replacement": "".join(after[start:after_end]),
            "suffix": "".join(before[before_end:before_end + 20])}


def snapshot(repo, revision, root, production):
    paths = (production, "tests/", "pyproject.toml", "pytest.ini", "runtime_bootstrap.py", "main.py")
    tree = git(repo, "ls-tree", "-rlz", revision, "--", *paths)
    objects = []
    for entry in tree.split(b"\0"):
        if entry:
            header, name = entry.split(b"\t", 1)
            mode, kind, oid, size = header.split()
            if mode in (b"100644", b"100755") and kind == b"blob":
                objects.append((oid, int(size), Path(name.decode())))
    if sum(size for _, size, _ in objects) > 32 * 1024 * 1024:
        raise ValueError("Tracked test and source files exceed the snapshot size limit.")
    contents = BytesIO(git(repo, "cat-file", "--batch", input=b"".join(oid + b"\n" for oid, _, _ in objects)))
    for oid, size, path in objects:
        if contents.readline().strip().split() != [oid, b"blob", str(size).encode()]:
            raise ValueError(f"Git blob contents do not match {path}.")
        destination = root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(contents.read(size))
        if contents.read(1) != b"\n":
            raise ValueError(f"Unexpected Git batch separator after {path}.")


def pytest_run(root, packages, python, tests):
    command = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib", "/lib64", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--ro-bind", str(root), "/workspace", "--tmpfs", "/workspace/data", "--ro-bind", str(packages), "/deps",
               "--chdir", "/workspace", "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp",
               "--setenv", "ASTRBOT_ROOT", "/tmp",
               "--setenv", "PYTHONPATH", "/workspace:/deps", "--setenv", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1",
               "--", python, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-p", "pytest_asyncio.plugin",
               "--color=no", "-q", "-rf", "--tb=short", *tests]
    try:
        run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", timeout=25)
    except subprocess.TimeoutExpired:
        return {"exit": None, "output": "Test exceeded time limit."}
    failed = re.findall(r"^FAILED ([^\n]+?::[^\n]+?)(?: - .*)?$", run.stdout, re.M)
    asserted = bool(re.search(r"^E\s+(?:assert\s|AssertionError\b)", run.stdout, re.M))
    skipped = bool(re.search(r"\b\d+ (?:skipped|xfailed|xpassed|deselected)\b", run.stdout))
    return {"exit": run.returncode, "failed": failed, "assertion_failed": asserted,
            "skipped": skipped, "output": run.stdout[-2800:]}


def verified_commit(repo, commit, packages, python, production):
    paths, tests = [], []
    for action, path in changed_python(repo, commit):
        if path.startswith(production + "/") and action == "M":
            old, new = blob(repo, commit + "^", path), blob(repo, commit, path)
            span = changed_span(old, new)
            if span:
                paths.append((path, old, new, span))
        elif path.startswith("tests/") and Path(path).name.startswith("test_"):
            old = test_functions(blob(repo, commit + "^", path)) if action == "M" else {}
            new = test_functions(blob(repo, commit, path))
            tests.extend(f"{path}::{name}" for name, signature in new.items() if old.get(name) != signature)
    if not paths or not 1 <= len(tests) <= 8:
        return
    with TemporaryDirectory(prefix="ouroboros-git-repair-") as directory:
        root = Path(directory)
        snapshot(repo, commit, root, production)
        (root / "data").mkdir(exist_ok=True)
        fixed = pytest_run(root, packages, python, tests)
        if fixed["exit"] != 0 or fixed["skipped"] or not re.search(r"\b[1-9]\d* passed\b", fixed["output"]):
            print(json.dumps({"commit": commit, "fixed_checks_rejected": fixed}), flush=True)
            return
        for path, old, new, span in paths:
            candidate = root / path
            try:
                candidate.write_bytes(old.encode())
                broken = pytest_run(root, packages, python, tests)
            finally:
                candidate.write_bytes(new.encode())
            matched = [test for test in tests if any(name == test or name.startswith(test + "[")
                                                    for name in broken.get("failed", ()))]
            if broken["exit"] != 1 or not matched or not broken["assertion_failed"] or broken["skipped"]:
                print(json.dumps({"commit": commit, "path": path, "old_checks_rejected": broken}), flush=True)
                continue
            yield {"commit": commit, "parent": git(repo, "rev-parse", commit + "^").decode().strip(),
                   "path": path, "tests": tests, "failed_tests": matched, "before": broken, "after": fixed,
                   "old_source_sha256": sha256(old.encode()).hexdigest(),
                   "fixed_source_sha256": sha256(new.encode()).hexdigest(), **span}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("commits", nargs="+")
    parser.add_argument("--production", default="astrbot")
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--python", default="/usr/bin/python3.12")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total, seen = 0, set()
    with args.output.open("x", encoding="utf-8") as output:
        for ref in args.commits:
            commit = git(args.repo, "rev-parse", "--verify", ref + "^{commit}").decode().strip()
            if commit in seen:
                continue
            seen.add(commit)
            for row in verified_commit(args.repo, commit, args.packages.resolve(), args.python, args.production):
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(f"Verified {commit[:12]} {row['path']}", flush=True)
                total += 1
    print(f"Verified {total} repairs from {len(seen)} commits", flush=True)
    if not total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
