"""Extract up-to-date dialogue facts from user turns and successful terminal reads."""

import re

import torch
from torch import nn


FIELDS = ("event", "time", "room")
TIME = re.compile(r"(?<!\d)(?:[01]\d|2[0-3]):[0-5]\d(?!\d)")
PLAN = re.compile(r"\b(?:plan|schedule|venue|room|meeting|briefing|arrangement|orientation|location)\b|安排|地点|时间|会议|碰头|改期", re.I)
DATE = re.compile(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|date|which day)\b|星期[一二三四五六日天]|周[一二三四五六日天]|日期|哪天", re.I)
OTHER_RESPONSE = re.compile(r"\b(?:write (?:a |an )?(?:short )?(?:note|email|message)|ask if|send|translate)\b|给.+写|发(?:送)?(?:消息|邮件)|翻译", re.I)
ONE_SENTENCE = re.compile(r"\b(?:in |with )?one sentence\b|一句(?:话|中文|英文)", re.I)
SENTENCE_END = re.compile(r"[。？！]|[.!?](?=\s|$)")
SLOTS = {field: f"<|state_{field}|>" for field in FIELDS}


def sources(messages):
    history = []
    for message in messages:
        content = message.get("content", "").strip()
        if not content or len(content) > 640:
            continue
        if message["role"] == "user" and not content.startswith(("# AGENTS.md", "<environment_context>")):
            history.append(("User", content))
        if message["role"] == "tool" and message.get("observed_file"):
            if not content.startswith("[exit code") and len(content) <= 100 and "\n" not in content:
                history.append(("Terminal", content))
    return history[-8:]


def source_text(history):
    return "\n".join(f"{role}: {content}" for role, content in history)


def render_request(request, language):
    facts = "\n".join(f"{field}: {SLOTS[field]}" for field in FIELDS)
    return (f"Write a natural {language} reply to the request using the current facts. "
            f"Use each fact marker exactly once. Do not expand the markers.\n{facts}\nRequest: {request}")


def substitute(reply, request, facts):
    if ONE_SENTENCE.search(request):
        boundary = SENTENCE_END.search(reply)
        if boundary:
            reply = reply[:boundary.end()]
    if any(reply.count(slot) != 1 for slot in SLOTS.values()):
        return None
    for field, slot in SLOTS.items():
        reply = reply.replace(slot, facts[field])
    return reply if "<|" not in reply and "<tool_call>" not in reply else None


class DialogueState(nn.Module):
    def __init__(self, width, rank):
        super().__init__()
        self.position = nn.Linear(width * 2, rank)
        self.query = nn.Linear(width, rank * 6)
        self.scale = rank ** -0.5

    def forward(self, features, summary, mask):
        keys = self.position(features)
        queries = self.query(summary).reshape(summary.shape[0], 6, -1)
        scores = (queries @ keys.transpose(-2, -1)) * self.scale
        return scores.masked_fill(~mask[:, None], -1e9)


@torch.no_grad()
def encode(model, tokenizer, texts):
    tokens = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt",
                       return_offsets_mapping=True, truncation=True, max_length=384)
    offsets = tokens.pop("offset_mapping")
    hidden = model.model(**tokens, use_cache=False).last_hidden_state.float()
    mask = tokens.attention_mask.bool()
    shifted = [torch.roll(hidden, -index, dims=1) for index in (1, 2, 3)]
    valid = [torch.roll(mask, -index, dims=1) & (torch.arange(mask.shape[1]) < mask.shape[1] - index)
             for index in (1, 2, 3)]
    ahead = sum(value * keep[..., None] for value, keep in zip(shifted, valid, strict=True))
    count = sum(valid).clamp_min(1)
    features = torch.cat((hidden, ahead / count[..., None]), dim=-1)
    last = (mask.long() * torch.arange(mask.shape[1])).max(dim=-1).values
    return features, hidden[torch.arange(len(texts)), last], mask, offsets


def labels(text, offsets, values):
    result = []
    for field in FIELDS:
        value = values[field]
        start = text.rfind(value)
        end = start + len(value)
        positions = [i for i, (left, right) in enumerate(offsets.tolist()) if left < end and start < right and right > left]
        if start < 0 or not positions:
            raise ValueError(f"Missing dialogue evidence: {field}={value}")
        result.extend((positions[0], positions[-1]))
    return result


def decode(text, offsets, scores, threshold):
    offsets = offsets.tolist()
    probabilities = scores.softmax(dim=-1)
    chosen = {}
    for index, field in enumerate(FIELDS):
        start_dist, end_dist = probabilities[index * 2:index * 2 + 2]
        pairs = []
        for start in start_dist.topk(min(8, len(offsets))).indices.tolist():
            for end in end_dist.topk(min(8, len(offsets))).indices.tolist():
                left, right = offsets[start][0], offsets[end][1]
                if not start <= end <= start + 16 or not 0 <= left < right <= len(text):
                    continue
                raw = text[left:right].strip()
                if not raw or len(raw) > 64 or "\n" in raw or ": " in raw:
                    continue
                raw = re.split(r"[。！？；，;]|[.!?](?=\s|$)", raw, maxsplit=1)[0].strip()
                if not raw:
                    continue
                if field == "time" and not TIME.fullmatch(raw):
                    continue
                pairs.append((float(start_dist[start] * end_dist[end]), raw))
        if not pairs:
            return None
        confidence, value = max(pairs)
        if confidence < threshold:
            return None
        chosen[field] = value
    if len(set(chosen.values())) != len(FIELDS):
        return None
    return chosen
