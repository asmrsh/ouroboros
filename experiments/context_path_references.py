"""Expose exact relative paths from terminal output as references for reads."""

import json
from pathlib import PurePosixPath
import re


JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
READ_TOOLS = {"cat", "head", "tail", "wc"}


class PathReferenceError(ValueError):
    """A generated path reference is missing or used outside a file operand."""


def reference_paths(output):
    paths = {}
    for match in JSON_STRING.finditer(output):
        try:
            value = json.loads(match[0])
        except ValueError:
            continue
        if "/" not in value or not 1 <= len(value) <= 240 or not value.isprintable():
            continue
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.suffix or value in paths.values():
            continue
        paths[f"@ref:{len(paths) + 1}"] = value
        if len(paths) == 12:
            break
    return paths


def annotate(output, paths):
    if not paths:
        return output
    legend = "\n".join(f"{key} {json.dumps(path, ensure_ascii=False)}" for key, path in paths.items())
    return output.rstrip("\n") + "\n\nPaths for read commands after --:\n" + legend + "\n"


def literal_path_hint(argv, request, output):
    if (not isinstance(argv, list) or len(argv) != 3 or argv[:2] != ["cat", "--"]
            or not isinstance(argv[2], str) or not argv[2].startswith("@")
            or not output.startswith("[exit code 1]\n") or "No such file or directory" not in output
            or argv[2] not in output):
        return None
    candidate = argv[2][1:]
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]{1,239}", candidate):
        return None
    path = PurePosixPath(candidate)
    if path.is_absolute() or ".." in path.parts or not path.suffix:
        return None
    if not re.search(rf"(?<![a-zA-Z0-9_./@-]){re.escape(candidate)}(?![a-zA-Z0-9_/@-]|\.[a-zA-Z0-9_.-])", request):
        return None
    literal = json.dumps(candidate)
    return (f"\n[运行层提示] 读取失败的参数包含 @。当前请求中的路径是 {literal}。"
            "如果仍需读取该文件，请在 argv 中原样使用这个路径。")


def resolve(argv, paths):
    slots = [index for index, arg in enumerate(argv) if arg.startswith("@ref:")]
    if not slots:
        return argv
    if argv[0] not in READ_TOOLS or "--" not in argv or any(index <= argv.index("--") for index in slots):
        raise PathReferenceError("Path references are available only as literal paths after -- in read commands.")
    result = argv.copy()
    for index in slots:
        if argv[index] not in paths:
            raise PathReferenceError(f"Unknown path reference {argv[index]}.")
        result[index] = paths[argv[index]]
    return result
