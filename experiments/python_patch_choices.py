"""Rank small Python edits against the task and source observed in the terminal."""

import ast
from hashlib import sha256
import io
import tokenize

import torch
from torch import nn


OPERATORS = (("<", "<=", "==", "!=", ">=", ">"), ("+", "-", "*", "//", "%"), ("and", "or"))
APPLY_LINE = """\
from hashlib import sha256
from pathlib import Path
import sys

path, digest, line, replacement = sys.argv[1:]
with Path(path).open('r+b') as handle:
    source = handle.read()
    if sha256(source).hexdigest() != digest:
        raise SystemExit('Source changed since it was read. Read it again before editing.')
    lines = source.splitlines(keepends=True)
    index = int(line) - 1
    line_end = lines[index][len(lines[index].rstrip(b'\\r\\n')):]
    lines[index] = replacement.encode() + line_end
    handle.seek(0)
    handle.write(b''.join(lines))
    handle.truncate()
print('Applied one source edit.')
"""

TRIAL_ACCEPTED = "Repair check passed after the trial."
TRIAL_REJECTED = "Repair check failed; the source was restored."
TRIAL_LINE = f"""\
from hashlib import sha256
from os import fstat
from os.path import samestat
from pathlib import Path
from tempfile import TemporaryFile
import subprocess
import sys

filename, digest, line, replacement, *check = sys.argv[1:]
path = Path(filename)
if path.is_symlink():
    raise SystemExit(2)

with path.open('r+b') as handle:
    original = handle.read()
    if sha256(original).hexdigest() != digest:
        print('Source changed since it was read.')
        raise SystemExit(2)
    lines = original.splitlines(keepends=True)
    index = int(line) - 1
    ending = lines[index][len(lines[index].rstrip(b'\\r\\n')):]
    lines[index] = replacement.encode() + ending
    candidate = b''.join(lines)

    def write(data):
        handle.seek(0)
        handle.write(data)
        handle.truncate()
        handle.flush()

    accepted = False
    unchanged = False
    output = b''
    write(candidate)
    try:
        with TemporaryFile() as log:
            try:
                result = subprocess.run(check, stdout=log, stderr=subprocess.STDOUT, timeout=8)
                accepted = result.returncode == 0
            except subprocess.TimeoutExpired:
                log.write(b'\\nRepair check timed out.\\n')
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 1600))
            output = log.read(1600)
    finally:
        unchanged = samestat(path.stat(), fstat(handle.fileno())) and path.read_bytes() == candidate
        if unchanged and not accepted:
            write(original)

if not unchanged:
    print('The check changed the source during the trial.')
    raise SystemExit(2)
print({TRIAL_ACCEPTED!r} if accepted else {TRIAL_REJECTED!r})
if output:
    print(output.decode(errors='replace'), end='')
raise SystemExit(0 if accepted else 1)
"""


def edit_argv(path, source, choice):
    number, replacement = choice
    return ["python3", "-c", APPLY_LINE, path, sha256(source.encode()).hexdigest(), str(number), replacement]


def trial_argv(path, source, choice, check):
    number, replacement = choice
    return ["python3", "-c", TRIAL_LINE, path, sha256(source.encode()).hexdigest(), str(number), replacement, *check]


def candidates(source):
    if len(source) > 8192 or len(source.splitlines()) > 100:
        return []
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (SyntaxError, tokenize.TokenError, ValueError):
        return []
    changes = set()

    def record(number, text):
        original = lines[number - 1]
        if original.startswith((" ", "\t")) and text != original and len(text) <= 240 and text.strip().isprintable():
            changes.add((number, text))

    alternatives = {operator: group for group in OPERATORS for operator in group}
    for tok in tokens:
        number, start = tok.start
        if tok.string in alternatives:
            for replacement in alternatives[tok.string]:
                record(number, tok.line[:start] + replacement + tok.line[tok.end[1]:].rstrip("\r\n"))
        elif tok.string == "not":
            record(number, tok.line[:start] + tok.line[tok.end[1]:].lstrip(" \t").rstrip("\r\n"))
        elif tok.type == tokenize.NUMBER and tok.string.isdecimal():
            value = int(tok.string)
            changes_to_value = {0, 1, value - 1, value + 1}
            if value in (0, 1):
                changes_to_value.add(-1)
            for replacement in changes_to_value:
                record(number, tok.line[:start] + str(replacement) + tok.line[tok.end[1]:].rstrip("\r\n"))

    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not call.args or call.keywords:
            continue
        last = call.args[-1]
        if last.lineno != call.end_lineno or (len(call.args) > 1 and call.args[-2].end_lineno != last.lineno):
            continue
        if not (isinstance(last, ast.Constant) or isinstance(last, ast.UnaryOp) and isinstance(last.operand, ast.Constant)):
            continue
        start = call.args[-2].end_col_offset if len(call.args) > 1 else last.col_offset
        original = lines[last.lineno - 1].encode()
        changed = original[:start] + original[call.end_col_offset - 1:]
        record(last.lineno, changed.decode())

    valid = []
    for number, text in sorted(changes):
        new = "\n".join([*lines[:number - 1], text, *lines[number:]]) + "\n"
        try:
            compile(new, "<candidate>", "exec")
        except (SyntaxError, ValueError):
            continue
        valid.append((number, text))
    return valid if len(valid) <= 140 else []


def inputs(request, diagnostic, source, changes):
    lines = source.splitlines()
    header = f"Task: {request}\nFailed check:\n{diagnostic[-420:]}\nOriginal source near the proposed edit:\n"
    return [header + "\n".join(lines[max(0, number - 8):number + 5])
            + f"\nReplace {lines[number - 1].strip()}\nwith {proposal.strip()}\nIs this the repair?"
            for number, proposal in changes]


def retry_inputs(request, diagnostic, source, changes, rejected):
    number, proposal, feedback = rejected
    context = (f"{request}\nA previous edit to line {number} was rejected after running the check.\n"
               f"Rejected source: {proposal.strip()}\nObserved result:\n{feedback[-320:]}")
    return inputs(context, diagnostic, source, changes)


class PatchRanker(nn.Sequential):
    def __init__(self, width, rank):
        super().__init__(nn.Linear(width, rank), nn.GELU(), nn.Linear(rank, 1))


@torch.no_grad()
def encode(model, tokenizer, texts):
    rows = []
    for offset in range(0, len(texts), 12):
        encoded = tokenizer(texts[offset:offset + 12], add_special_tokens=False, padding=True, return_tensors="pt")
        if encoded.input_ids.shape[1] > model.config.max_position_embeddings:
            return None
        hidden = model.model(**encoded, use_cache=False).last_hidden_state
        columns = (encoded.attention_mask * torch.arange(hidden.shape[1])).max(dim=1).values
        rows.append(hidden[torch.arange(hidden.shape[0]), columns].float())
    return torch.cat(rows) if rows else None
