"""Choose a verbatim answer span from an observed terminal result."""

import re

from literal_read_head import features, select


COPY_INTENT = re.compile(r"\b(?:verbatim|exact(?:ly)?|only|just|as[- ]is)\b|原样|逐字|原文|原值|只(?:回|返回|给|输出|说|写)", re.I)
TRANSFORM = re.compile(r"\b(?:summari[sz]e|translat\w*|calculat\w*|combin\w*|compar\w*|rewrit\w*|paraphras\w*|"
                       r"explain|compose|previous|earlier|into (?:a|one) sentence)\b|摘要|总结|翻译|计算|比较|改写|拼接|结合|整合|"
                       r"上(?:一)?轮|前文|解释|用一句", re.I)
FIELD = re.compile(r"^\s*[A-Za-z\u3400-\u9fff][\w /-]{0,36}\s*[:=：]\s*(\S.*)$")
WHOLE = re.compile(r"\b(?:all lines|complete (?:text|contents)|entire (?:file|output|text)|whole (?:file|output))\b|全文|所有内容|不要漏行", re.I)
ORDINALS = {"first": 1, "one": 1, "second": 2, "two": 2, "third": 3, "three": 3,
            "fourth": 4, "four": 4, "fifth": 5, "five": 5, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5}
ORDINAL = re.compile(r"\b(first|second|third|fourth|fifth|[1-9](?:st|nd|rd|th))\s+line\b|"
                     r"\bline\s+(?:number\s+)?(one|two|three|four|five|[1-9])\b|第([一二三四五1-9])行", re.I)
QUOTED_FIELD = re.compile(r"['\"「]([^'\"」\r\n]{1,36})['\"」]")
ROUTE_THRESHOLD = 0.90
SPAN_THRESHOLD = 0.82


def answer_input(request, stdout):
    if (len(request) > 1600 or len(stdout) > 1800 or not stdout.strip() or stdout.count("\n") > 10
            or any(ord(char) < 32 and char not in "\n\r\t" for char in stdout)):
        return None
    stdout = stdout.rstrip("\r\n")
    prefix = f"Request:\n{request}\nObserved terminal data:\n"
    rendered = prefix + stdout + f"\nRequested answer:\n{request}"
    spans = {stdout: (len(prefix), len(prefix) + len(stdout))}
    start = len(prefix)
    for line in stdout.splitlines(keepends=True):
        value = line.rstrip("\r\n")
        if value.strip():
            spans.setdefault(value, (start, start + len(value)))
        field = FIELD.fullmatch(value)
        if field:
            spans.setdefault(field[1], (start + field.start(1), start + field.end(1)))
        start += len(line)
    return rendered, [(value, *extent) for value, extent in spans.items()]


def eligible(request):
    from literal_read_head import PATH

    wording = PATH.sub(" file ", request)
    return bool(COPY_INTENT.search(wording) and not TRANSFORM.search(wording))


def allowed_answers(request, stdout):
    whole = stdout.rstrip("\r\n")
    lines = whole.splitlines()
    if not lines:
        return set()
    ordinal = ORDINAL.search(request)
    if ordinal:
        word = next(part for part in ordinal.groups() if part is not None).lower()
        index = int(word[0]) if word[0].isdigit() else ORDINALS[word]
        return {lines[index - 1]} if index <= len(lines) and lines[index - 1].strip() else set()
    if WHOLE.search(request):
        return {whole}
    requested_fields = {match[1].casefold() for match in QUOTED_FIELD.finditer(request)}
    if requested_fields:
        matching = []
        for line in lines:
            field = FIELD.fullmatch(line)
            if field and line[:field.start(1)].strip().rstrip(":=： ").casefold() in requested_fields:
                matching.append(field[1])
        if matching:
            return set(matching) if len(matching) == 1 else set()
    return {whole} if len(lines) == 1 else set()


def answer_features(model, tokenizer, rows):
    prepared = [answer_input(request, stdout) for request, stdout in rows]
    result = [None] * len(prepared)
    keep = [(index, item) for index, item in enumerate(prepared) if item is not None
            and len(tokenizer.encode(item[0], add_special_tokens=False)) <= 512]
    if keep:
        encoded = features(model, tokenizer, [item[0] for _, item in keep], limit=512,
                           span_rows=[item[1] for _, item in keep])
        for (index, _), value in zip(keep, encoded, strict=True):
            result[index] = value
    return result


def select_answer(head, features_row, request, stdout, route_threshold=ROUTE_THRESHOLD, span_threshold=SPAN_THRESHOLD):
    if not eligible(request):
        return None
    return select(head, features_row, route_threshold, span_threshold, allowed=allowed_answers(request, stdout))
