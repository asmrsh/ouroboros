"""Locate a Python edit from the request, its failing check, and read source."""

import re

import torch
from torch import nn

from literal_read_head import features
from python_patch_generation import source_view


TRACE_PATH = re.compile(r'File "[^"\n]+[/\\]([^"/\\\n]+)"')


def line_inputs(request, failure, source):
    content, offset = source_view(source)
    failure = TRACE_PATH.sub(r'File "\1"', failure[-560:])
    prefix = f"Python repair\nTask: {request}\nTest failure:\n{failure}\nSource without line numbers:\n"
    spans, position = [], len(prefix)
    for number, line in enumerate(content.splitlines(keepends=True), 1 + offset):
        visible = line.strip()
        if visible and visible.isprintable() and line.startswith((" ", "\t")) and not visible.startswith("#"):
            left = len(line) - len(line.lstrip(" \t"))
            spans.append((number, position + left, position + left + len(visible)))
        position += len(line)
    return prefix + content + "\nFind the faulty source line.", spans


class LineHead(nn.Sequential):
    def __init__(self, width, rank):
        super().__init__(nn.Linear(width * 3, rank), nn.GELU(), nn.Linear(rank, 1))


def encode_locations(backend, examples):
    prepared = [line_inputs(*example) for example in examples]
    texts = [row[0] for row in prepared]
    spans = [row[1] for row in prepared]
    selected = features(backend.model, backend.tokenizer, texts, limit=backend.context_limit(1200), span_rows=spans)
    cases = []
    for row in selected:
        if row is None:
            cases.append(None)
            continue
        summary, states, lines = row
        cases.append((torch.cat((summary.expand(len(lines), -1), states), dim=-1), lines))
    return cases


@torch.no_grad()
def ranked_lines(head, encoded):
    if encoded is None:
        return []
    states, lines = encoded
    order = head(states).flatten().argsort(descending=True).tolist()
    return [lines[index] for index in order]
