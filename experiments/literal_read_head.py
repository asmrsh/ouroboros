"""Learn which explicitly mentioned path to pass to the read-only terminal action."""

from pathlib import PurePosixPath
import re

import torch
from torch import nn


PATH = re.compile(
    r"`([^`\r\n]+)`|\"([^\"\r\n]+)\"|(?<![\w./@:\-])([\w./\-]+\.[A-Za-z0-9]{1,12})(?![\w/\-])"
)
READ = re.compile(r"\b(?:read|cat|open|contents|lookup|look up|inspect|show)\b|读取|读出|(?:用|从)终端读|"
                  r"(?:请|只)读(?=\s|[`\"])|查阅|打开|查看|查出|看一下|编号在", re.I)
TERMINAL = re.compile(r"\b(?:terminal|shell|command line)\b|终端|命令行", re.I)
RETRIEVE = re.compile(r"\b(?:retrieve|get|fetch|verify|check)\b|查一下|核对|核实|核查", re.I)
ADVICE = re.compile(r"\b(?:example command|how to|just explain|only explain|just tell|mention|myself)\b|只说明|解释|请问用户|只提到", re.I)
DENIAL = re.compile(r"\b(?:no terminal|do not|don't|never)\b|不要|不必|别(?:读|看|用)", re.I)
SELF_READ = re.compile(r"\bi(?:'ll| will) (?:read|open|inspect)\b.*\bmyself\b|我(?:会)?自己(?:读|查看|打开)", re.I)
NO_ACTION = re.compile(r"\b(?:example command|how to read|without opening|no terminal|"
                       r"(?:do not|don't) use (?:the )?terminal|without running it|"
                       r"(?:do not|don't) (?:run|execute) (?:it|the command))\b|"
                       r"只说明如何|给出.*示例|不要(?:使用|用)?终端|无需读取|只展示命令|(?:别|不实际)执行|"
                       r"(?:不要|先别|不用)(?:打开|读取)(?:这个|该|任何)?文件", re.I)
EXCLUDED = re.compile(r"(?:\b(?:ignore|leave|instead of|rather than)\s+|\b(?:do not|don't|never)\s+(?:read|open|inspect)\s+|"
                      r"而不是\s*|(?:不要|不必|别)\s*(?:再)?(?:读(?:取)?|看|查看|打开)\s*)[`\" ]*$", re.I)
ROUTE_THRESHOLD = 0.90
PATH_THRESHOLD = 0.85


def candidates(request):
    unique = {}
    for match in PATH.finditer(request):
        field = next(i for i in (1, 2, 3) if match[i] is not None)
        value = match[field]
        path = PurePosixPath(value)
        if (len(value) <= 240 and value.isprintable() and ":" not in value and "\\" not in value
                and path.suffix and not path.is_absolute() and ".." not in path.parts):
            unique.setdefault(value, match.span(field))
    return [(value, *span) for value, span in unique.items()]


def eligible_paths(request):
    items = candidates(request)
    prose = PATH.sub(" path ", request)
    read_requested = READ.search(prose) or (TERMINAL.search(prose) and RETRIEVE.search(prose))
    if (not read_requested or SELF_READ.search(prose) or NO_ACTION.search(prose)
            or (ADVICE.search(prose) and DENIAL.search(prose))):
        return set()
    return {value for value, start, _ in items if not EXCLUDED.search(request[:start])}


def declines_file_read(request):
    return bool(NO_ACTION.search(PATH.sub(" path ", request)) and candidates(request))


class LiteralReadHead(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.route = nn.Sequential(nn.Linear(width, rank), nn.GELU(), nn.Linear(rank, 1))
        self.path = nn.Sequential(nn.Linear(width * 3, rank), nn.GELU(), nn.Linear(rank, 1))

    def forward(self, summary, spans):
        route = self.route(summary).squeeze(-1)
        paths = self.path(torch.cat((summary.unsqueeze(-2).expand(*spans.shape[:-1], -1), spans), dim=-1)).squeeze(-1)
        return route, paths


@torch.no_grad()
def features(model, tokenizer, requests, limit=352, span_rows=None):
    encoded = tokenizer(requests, add_special_tokens=False, padding=True, return_tensors="pt",
                        return_offsets_mapping=True, truncation=True, max_length=limit)
    offsets = encoded.pop("offset_mapping")
    hidden = model.model(**encoded, use_cache=False).last_hidden_state.float()
    result = []
    if span_rows is None:
        span_rows = [candidates(request) for request in requests]
    for items, points, states, mask in zip(span_rows, offsets, hidden, encoded.attention_mask, strict=True):
        indices = torch.where(mask.bool())[0]
        spans = []
        positions = points.tolist()
        for _, start, end in items:
            found = [i for i, (left, right) in enumerate(positions) if left < end and start < right and right > left]
            if not found:
                break
            low = max(int(indices[0]), found[0] - 3)
            high = min(int(indices[-1]), found[-1] + 6)
            spans.append(torch.cat((states[found[-1]], states[low:high + 1].mean(dim=0))))
        if len(spans) != len(items) or not spans:
            result.append(None)
        else:
            result.append((states[indices[-1]].clone(), torch.stack(spans), [value for value, _, _ in items]))
    return result


@torch.inference_mode()
def select(head, features_row, route_threshold, path_threshold, allowed=None):
    if features_row is None:
        return None
    summary, spans, names = features_row
    route, paths = head(summary, spans)
    if allowed is not None:
        if not allowed.intersection(names):
            return None
        paths = paths.masked_fill(torch.tensor([name not in allowed for name in names]), float("-inf"))
    probability, index = paths.softmax(dim=-1).max(dim=-1)
    if route.sigmoid() >= route_threshold and probability >= path_threshold:
        return names[int(index)]
    return None
