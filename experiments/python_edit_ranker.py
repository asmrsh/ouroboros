"""Rank small Python edits using a model fit on executed regression checks."""

from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from python_patch_choices import candidates


TOKEN = re.compile(r'\w+|==|!=|<=|>=|//|\S')
WORD = re.compile(r"[a-z]+|[0-9]+")
INTENTS = {
    "last": re.compile(r"\b(?:last|tail|end|back)\b", re.I),
    "first": re.compile(r"\b(?:first|front|beginning)\b", re.I),
    "all": re.compile(r"\b(?:every|each|all|unlimited)\b", re.I),
    "once": re.compile(r"\b(?:once|first occurrence|one occurrence)\b", re.I),
    "exact": re.compile(r"\b(?:exactly|equal|match|same)\b", re.I),
    "limit": re.compile(r"\b(?:at most|no more than|maximum|limit)\b", re.I),
    "floor": re.compile(r"\b(?:at least|minimum|greater than|more than)\b", re.I),
    "reject": re.compile(r"\b(?:reject|invalid|raise|refuse)\b", re.I),
    "sum": re.compile(r"\b(?:total|sum|add|increment|accumulate)\b", re.I),
    "difference": re.compile(r"\b(?:subtract|decrease|difference|left over|remaining)\b", re.I),
}


def signature(tokens):
    return " ".join(t if not t.isdigit() or t in {"0", "1", "2"} else "<number>" for t in tokens)


def features(request, diagnostic, lines, number, replacement):
    original = lines[number - 1]
    old, new = TOKEN.findall(original), TOKEN.findall(replacement)
    delta = [(tag, signature(old[i:j]), signature(new[k:l]))
             for tag, i, j, k, l in SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
             if tag != "equal"]
    starts = re.findall(r"([A-Za-z_]\w*)\s*\(", original)
    call = starts[-1] if starts else ""
    parts = ("replace", "pop", "append", "range", "len", "ValueError", "RuntimeError")
    call = call if call in parts else ("other" if call else "none")
    line_head = next((token for token in old if token.isidentifier()), "")
    category = line_head if line_head in {"if", "elif", "return", "yield", "raise", "while", "for"} else "statement"
    flags = [name for name, pattern in INTENTS.items() if pattern.search(request)]
    terms = set(WORD.findall(request.casefold()))
    source_terms = set(WORD.findall(original.casefold()))
    check_terms = set(WORD.findall(diagnostic.casefold()))
    related = min(4, len((source_terms & terms) - {"the", "return", "if", "with", "one", "a", "in", "to"}))
    checked = min(4, len((source_terms & check_terms) - {"the", "return", "if", "with", "one", "a", "in", "to"}))
    result = {f"category:{category}", f"relation:{related}", f"diagnostic-relation:{checked}"}
    for kind, left, right in delta:
        transition = f"{left}>{right}"
        shape = f"{kind}:{len(left.split())}>{len(right.split())}"
        result.update((f"transition:{transition}", f"operation:{shape}", f"call:{call}:{transition}",
                       f"call:{call}:{shape}", f"category:{category}:{transition}", f"category:{category}:to:{right}"))
        if not right and kind == "delete":
            result.add("deletion")
        for flag in flags:
            result.update((f"intent:{flag}:{transition}", f"intent:{flag}:{shape}",
                           f"intent:{flag}:{call}:{transition}", f"intent:{flag}:{category}:to:{right}"))
    return tuple(sorted(result))


class PythonEditRanker:
    def __init__(self, path):
        self.weights = json.loads(Path(path).read_text(encoding="utf-8"))["weights"]

    def ordered(self, request, diagnostic, source, choices):
        lines = source.splitlines()
        return sorted(choices, key=lambda choice: -sum(self.weights.get(key, 0.0)
                      for key in features(request, diagnostic, lines, *choice)))

    def select(self, request, diagnostic, source, attempts=()):
        done = {(number, replacement) for number, replacement, _ in attempts}
        options = [choice for choice in candidates(source) if choice not in done]
        return next(iter(self.ordered(request, diagnostic, source, options)), None)
