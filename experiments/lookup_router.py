"""Select a registered single-string lookup and copy its argument from the request."""

from dataclasses import dataclass
import json
from math import exp
from pathlib import Path
import re


ARGUMENT = re.compile(r"(?<![A-Za-z0-9_.@/\-])[A-Za-z][A-Za-z0-9_\-]{1,63}(?!\.[A-Za-z0-9_]|[A-Za-z0-9_@/\-])")
TERM = re.compile(r"[a-z]{3,}|[\u3400-\u9fff]{2,}")
LOOKUP = re.compile(r"\b(?:lookup|look up|retrieve|catalog(?:ue)?|registry|glossary|dictionary|directory)\b|查(?:询|找)|检索|登记册", re.I)
DECLINE = re.compile(r"\b(?:don't|do not|never)\s+(?:call|query|look up|search|retrieve)\b|(?:不要|别|不用)(?:再)?(?:调用|查询|查找|检索)", re.I)
DENY_ACTION = re.compile(r"\b(?:including |from )?(?:a |an )?(?:file|terminal)\b|文件|终端", re.I)
PREVIOUS_THEN_FILE = re.compile(
    r"\b(?:join|combine)\s+(?:the\s+)?previous\s+registry\s+(?:id|code)\s+and\s+(?:the\s+)?file\s+(?:id|code)\s+with\s*/|"
    r"上(?:一)?轮查到的编号和文件里的编号\s*用\s*/\s*(?:连接|拼接)", re.I,
)
RECORD_CODE = re.compile(r"(?=[\w-]*[0-9])[A-Za-z0-9][A-Za-z0-9_-]{2,95}")
EXACT_RESULT = re.compile(
    r"\b(?:only|just)\s+(?:(?:its|the)\s+)?(?:record\s+)?(?:id|code|value)\b|只(?:回答|回复|给|返回|说)\s*(?:查到的|对应的|实际的)?编号",
    re.I,
)
EXACT_LOOKUP_REPLY = re.compile(
    r"^(?:please\s+)?(?:look up|retrieve)\s+[\w-]+\s+(?:in|from)\s+(?:the\s+)?[\w -]+?\s+and\s+"
    r"(?:reply|respond|answer)\s+with\s+(?:the|its)\s+exact\s+(?:record\s+)?(?:id|code|value)[.!]?\s*$|"
    r"^查一下[^，。！？\n]+[，,]\s*原样(?:回复|返回)(?:查到的|对应的)?编号[。！!]?\s*$",
    re.I,
)
GENERIC = {"the", "for", "and", "key", "one", "name", "only", "exact", "that", "which", "value",
           "given", "use", "get", "with", "entry", "lookup", "look", "search", "retrieve", "record",
           "from", "please", "what", "give", "return", "show"}
SCHEMA_FIELDS = {"type", "description", "enum", "minLength", "maxLength", "title"}
RETRIEVE_WORD = re.compile(r"\b(?:look up|retrieve|fetch|find|check|search)\b", re.I)
ARGUMENT_WORD = re.compile(r"\b(?:the key|keyed by|linked to|associated with|for the key)\b", re.I)


@dataclass(frozen=True)
class Candidate:
    name: str
    field: str
    value: str
    features: frozenset[str]


def schema_field(tool):
    schema = tool.get("function", {}).get("parameters", {})
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return None
    if set(schema) - {"type", "properties", "required", "additionalProperties", "title", "description"}:
        return None
    fields, required = schema.get("properties"), schema.get("required")
    if not isinstance(fields, dict) or not isinstance(required, list) or len(required) != 1 or list(fields) != required:
        return None
    name = required[0]
    prop = fields[name]
    if not isinstance(prop, dict) or prop.get("type") != "string" or set(prop) - SCHEMA_FIELDS:
        return None
    if "enum" in prop and (not isinstance(prop["enum"], list) or not all(isinstance(x, str) for x in prop["enum"])):
        return None
    if any(key in prop and (type(prop[key]) is not int or prop[key] < 0) for key in ("minLength", "maxLength")):
        return None
    return name, prop


def ngrams(text, label):
    text = " ".join(text.casefold().split())
    words = re.findall(r"[a-z_#\-]+|[\u3400-\u9fff]|[^\w\s]", text)
    return {f"{label}:" + " ".join(words[i:i + n])
            for n in (1, 2, 3) for i in range(len(words) - n + 1)}


def candidate_features(request, match, description):
    before, after = request[:match.start()], request[match.end():]
    content = before + " # " + after
    hints = {"bias"}
    hints |= ngrams(content, "request")
    hints |= ngrams(before[-27:] + "#", "left")
    hints |= ngrams("#" + after[:27], "right")
    normalized = ARGUMENT_WORD.sub("key", RETRIEVE_WORD.sub("lookup", content))
    hints |= ngrams(normalized, "normalized")
    if before.endswith(("'", '"', "`")) and after.startswith(("'", '"', "`")):
        hints.add("quoted")
    if match.group().casefold() in GENERIC:
        hints.add("generic")
    terms = set(TERM.findall(content.casefold())) - GENERIC
    doc = set(TERM.findall(description.casefold())) - GENERIC
    for word in terms & doc:
        hints.add("overlap:" + word)
    if terms & doc:
        hints.add("overlap")
    return frozenset(hints)


def candidates(request, tools):
    if not request or len(request) > 700:
        return []
    matches = list(ARGUMENT.finditer(request))
    if len(matches) > 32:
        return []
    unique = {}
    for name, tool in tools.items():
        description = tool["function"].get("description", "")
        prop = schema_field(tool)
        if not prop or not LOOKUP.search(f"{name.replace('_', ' ')} {description}"):
            continue
        field, options = prop
        for match in matches:
            value = match.group()
            if not options.get("minLength", 0) <= len(value) <= options.get("maxLength", 64):
                continue
            if "enum" in options and value not in options["enum"]:
                continue
            features = candidate_features(request, match, description)
            unique.setdefault((name, field, value), []).append(Candidate(name, field, value, features))
    return [item for matches in unique.values() for item in matches]


def probability(weights, features):
    score = max(-35.0, min(35.0, sum(weights.get(key, 0.0) for key in sorted(features))))
    return 1 / (1 + exp(-score))


class LookupRouter:
    def __init__(self, path):
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        self.weights = state["weights"]
        self.threshold = state["threshold"]
        self.margin = state["margin"]

    def select(self, request, tools):
        if DECLINE.search(request) or DENY_ACTION.search(request):
            return None
        scores = {}
        for row in candidates(request, tools):
            key = (row.name, row.field, row.value)
            scores[key] = max(scores.get(key, 0.0), probability(self.weights, row.features))
        if not scores:
            return None
        ranked = sorted(scores.items(), key=lambda pair: -pair[1])
        (name, field, value), score = ranked[0]
        if score < self.threshold or (len(ranked) > 1 and score - ranked[1][1] < self.margin):
            return None
        return {"name": name, "arguments": {field: value}}

    def observed_code(self, request, trail, tools):
        results = [(i, item) for i, item in enumerate(trail) if item["role"] == "tool"]
        if len(results) != 1 or results[0][0] == 0:
            return None
        index, result = results[0]
        calls = trail[index - 1].get("tool_calls", [])
        expected = self.select(request, tools)
        if (len(calls) != 1 or expected is None or calls[0]["function"] != expected
                or result.get("tool_name") != expected["name"]):
            return None
        code = result["content"].strip()
        return code if RECORD_CODE.fullmatch(code) else None

    def exact_result(self, messages, tools):
        if not messages or messages[-1]["role"] != "tool":
            return None
        user = next((i for i in range(len(messages) - 1, -1, -1) if messages[i]["role"] == "user"), None)
        if user is None:
            return None
        request = messages[user]["content"]
        if not (EXACT_RESULT.search(request) or EXACT_LOOKUP_REPLY.fullmatch(request.strip())):
            return None
        return self.observed_code(request, messages[user + 1:], tools)

    def join_previous_read(self, messages, tools, terminal_evidence):
        from literal_read_head import PATH

        request, stdout = terminal_evidence
        if not PREVIOUS_THEN_FILE.search(PATH.sub(" file ", request)):
            return None
        file_code = stdout.strip()
        if not RECORD_CODE.fullmatch(file_code):
            return None
        user_turns = [i for i, item in enumerate(messages) if item["role"] == "user"
                      and not item["content"].startswith(("<environment_context>", "# AGENTS.md"))]
        if len(user_turns) < 2 or messages[user_turns[-1]]["content"] != request:
            return None
        older, latest = user_turns[-2:]
        registry_code = self.observed_code(messages[older]["content"], messages[older + 1:latest], tools)
        return f"{registry_code}/{file_code}" if registry_code else None
