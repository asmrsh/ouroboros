"""Generate evaluation-only Python repairs from previously unused code families."""

from random import Random

from python_repair_examples import verified_mutation


def transfer_cases(seed):
    rng = Random(seed)
    items = [
        (
            "first_seen_value",
            "    first = {}\n"
            "    for label, amount in value:\n"
            "        first.setdefault(label, amount)\n"
            "    return tuple(first.items())\n",
            "first.setdefault(label, amount)", "first[label] = amount",
            "Return each label's first amount, in the order labels first appeared.",
            [tuple((rng.choice(("red", "green", "blue")), rng.randrange(-9, 15))
                   for _ in range(length)) for length in range(15)]
            + [(("red", 1), ("red", 2), ("green", 3)), (("green", 3), ("red", 2), ("green", 1))],
        ),
        (
            "weighted_fold",
            "    balance = 7\n"
            "    for amount in value:\n"
            "        balance = balance * 2 - amount\n"
            "    return balance\n",
            "balance * 2", "balance * 4",
            "Start at seven. For each amount, double the current balance and then subtract the amount.",
            [tuple(rng.randrange(-8, 12) for _ in range(length)) for length in range(16)],
        ),
        (
            "stable_threshold",
            "    retained = [number for number in value if number >= 4]\n"
            "    return retained\n",
            "return retained", "return sorted(retained)",
            "Return a list of items at least four, in their incoming order, retaining duplicate items.",
            [tuple(rng.randrange(1, 13) for _ in range(length)) for length in range(15)]
            + [(10, 4, 2, 8, 4), (8, 8, 5, 1, 10)],
        ),
    ]
    for family, body, correct, faulty, contract, examples in items:
        name = f"process_{rng.getrandbits(40):010x}"
        source = f"def {name}(value):\n{body}"
        yield verified_mutation(family, name, source, correct, faulty, contract, dict.fromkeys(examples), rng)
