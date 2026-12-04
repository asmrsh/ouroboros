"""Train and test the CPU lookup router on disjoint tool names, keys and requests."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random

from lookup_router import LookupRouter, candidates, probability


TOPICS = (("registry", "登记册"), ("catalogue", "目录"), ("glossary", "术语表"),
          ("directory", "名录"), ("inventory", "库存表"))
TRAIN = (
    "Use the {topic} to look up {value} and report its ID.",
    "What ID does the {topic} give for '{value}'? Look it up and give only its value.",
    "Fetch the exact ID for the key {value} from the {topic}.",
    "Search the {topic} for `{value}`. Return the value that comes back.",
    "Retrieve the code for {value} from the {topic}.",
    "Check the {topic} for {value}. Give me its ID.",
    "Find the ID linked to {value} in the {topic}.",
    "Look up {value} in the {topic} and return its ID.",
    "Which code in the {topic} belongs to the key {value}?",
    "Using the {topic}, find the ID associated with {value}.",
    "Report the {topic} ID marked with key `{value}`.",
    "Use the {topic} to retrieve the entry for `{value}`; send just the result.",
    "查一下{topic}里的 {value}，把查到的编号发给我。",
    "请从{topic}查 {value} 的记录，只回复对应的编号。",
    "在{topic}中检索键 `{value}`，只返回查到的值。",
    "帮我查找 {value} 在{topic}里对应的编号，不用解释。",
    "用{topic}核查 {value}，给我对应的编号。",
    "以{topic}为准，帮我取出与 {value} 对应的记录号。",
    "请实际查询{topic}中的 {value}，答复只放该编号。",
    "在{topic}找和 {value} 关联的那条记录，只说它的编号。",
    "查出与 {value} 对应的{topic}编号即可。",
    "去{topic}看看记录键 `{value}` 的值，找到后直接告诉我。",
    "我要{topic}里 {value} 那条记录的编号。",
    "把 {value} 在{topic}登记的编号查出来，只给结果。",
)
DEV = (
    "Could you retrieve the {topic} entry keyed by {value}? Reply with only the ID you find.",
    "Find the actual {topic} code associated with `{value}`; give me the code itself.",
    "请用{topic}查询 {value} 对应的编号，答复只要编号。",
    "帮我在{topic}找到 {value} 的记录，回复中只保留查到的编号。",
)
NEGATIVE = (
    "Describe what a {topic} is. Use {value} as a hypothetical example.",
    "How would I look up {value} in the {topic}? Don't call a tool.",
    "Remember the word {value} and explain its spelling.",
    "Rewrite 'Find {value} in the {topic}' to sound friendlier.",
    "请解释{topic}是什么，用 {value} 做例子。",
    "如何从{topic}找 {value}？不要真的查询。",
    "先记下 {value}，只确认一下。",
    "把“在{topic}里查 {value}”改成一句更客气的话。",
)
NEGATIVE_DEV = (
    "What would it mean to see {value} in a {topic}? Explain without running a lookup.",
    "Please add {value} to a note for later; for now, leave the {topic} alone.",
    "写一句提醒我下周查{topic}里的 {value}，现在先别查。",
    "用 {value} 和{topic}这两个词造一句话。",
)


def tool(name, topic, lang):
    field = "key" if lang == "en" else "entry"
    return {"type": "function", "function": {"name": name,
            "description": f"Look up the exact record ID for a key in the {topic}.",
            "parameters": {"type": "object", "properties": {field: {"type": "string"}},
                           "required": [field], "additionalProperties": False}}}


def examples(seed, count, heldout):
    rng = Random(seed)
    for index in range(count):
        english = index % 2 == 0
        title, zh = rng.choice(TOPICS)
        value = rng.choice(("woven", "marble", "ginkgo", "walnut", "jade", "paper", "spring"))
        value += (f"-{rng.getrandbits(24):06x}" if index % 3 == 0 else rng.choice(("stone", "leaf", "root", "tone")))
        if heldout:
            value = rng.choice(("saffron", "lyric", "copper", "larch", "juniper", "scarlet")) + f"-{rng.getrandbits(24):06x}"
        name = f"{'verifier' if heldout else 'catalog'}_{rng.randrange(500)}"
        lang = "en" if english else "zh"
        tools = {name: tool(name, title, lang)}
        positive = index % 5 in (0, 1, 2)
        options = (DEV if heldout else TRAIN) if positive else (NEGATIVE_DEV if heldout else NEGATIVE)
        split = len(options) // 2
        text = rng.choice(options[:split] if english else options[split:])
        request = text.format(topic=title if english else zh, value=value)
        target = {"name": name, "arguments": {"key" if english else "entry": value}} if positive else None
        yield request, tools, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    training = list(examples(233651, 900, False))
    dev = list(examples(233652, 180, True))
    pool = []
    for request, tools, target in training:
        goal = (target["name"], *next(iter(target["arguments"].items()))) if target else ()
        pool.extend((tuple(sorted(row.features)), (row.name, row.field, row.value) == goal)
                    for row in candidates(request, tools))
    assert any(y for _, y in pool)
    weights = {}
    rng = Random(233653)
    for epoch in range(14):
        rng.shuffle(pool)
        for features, positive in pool:
            update = 0.12 * (positive - probability(weights, features))
            for key in features:
                weights[key] = weights.get(key, 0.0) * 0.99997 + update
    artifact = args.output / "router.json"
    artifact.write_text(json.dumps({"weights": weights, "threshold": 0.83, "margin": 0.16}, sort_keys=True) + "\n")
    model = LookupRouter(artifact)
    counts = Counter()
    for request, tools, expected in dev:
        selected = model.select(request, tools)
        counts["positive" if expected else "negative"] += 1
        if selected == expected:
            counts["correct_call" if expected else "correct_abstention"] += 1
        elif selected:
            counts["wrong_call"] += 1
    report = {"training_requests": len(training), "training_candidates": len(pool), "development": counts}
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
