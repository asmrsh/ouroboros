"""Generate executable Python repair examples from the code curriculum."""

from random import Random

from benchmark_trainer_repair import Repair, run_checks
from code_execution_curriculum import DEV_KINDS, TRAIN_KINDS, program


MUTATIONS = {
    "affine": (("* 3", "* 2", "Multiply the shifted input by three before the final subtraction."),
               ("- 2", "+ 2", "Subtract two from the scaled result.")),
    "branch": (("if x >", "if x <", "Use the subtraction branch when x strictly exceeds the threshold."),
               ("if x >", "if x >=", "At the threshold, use the addition branch.")),
    "slice": (("x:x + 3", "x:x + 2", "Sum the next three available entries starting at index x."),
              ("x:x + 3", "x + 1:x + 4", "Include the entry at x as the first of the three positions.")),
    "mask_and_add": ((">> 1", ">> 2", "Shift the input right by exactly one before masking and XOR."),
                     ("& 7", "& 3", "Retain three low bits of the shifted input before XOR.")),
    "filter": (("n >= x", "n > x", "Include numbers that are equal to the threshold as well as larger numbers."),
               ("n >= x", "n <= x", "Sum the numbers at or above the threshold.")),
}

UNSEEN_MUTATIONS = {
    "reverse_index": (("[::-1]", "[::1]", "Reverse the list before indexing it."),
                      ("[::-1][x]", "[::-1][x - 1]", "Index the reversed list at the supplied position x.")),
    "stateful_sum": (("total * 2", "total * 3", "Double the accumulator before subtracting the index at each step."),
                     ("- index", "+ index", "Subtract the current loop index after doubling the accumulator.")),
    "nested_branch": (("if x % 2:", "if not x % 2:", "Only odd inputs enter the two inner branches."),
                      ("return x + 5", "return x + 4", "When the odd input is at or below the threshold, add five.")),
}


def verified_mutation(kind, function, correct, original, mutant, contract, inputs, rng):
    if correct.count(original) != 1:
        raise ValueError(f"The generated mutation is ambiguous: {kind}")
    broken = correct.replace(original, mutant, 1)
    expected, faulty = {}, {}
    exec(compile(correct, "reference.py", "exec"), expected)
    exec(compile(broken, "mutated.py", "exec"), faulty)
    results = {value: expected[function](value) for value in inputs}
    differences = [value for value, result in results.items() if faulty[function](value) != result]
    if not differences:
        raise ValueError(f"The generated mutation is behaviorally equivalent: {kind}")
    witness = rng.choice(differences)
    regression = rng.sample([value for value in inputs if value != witness], 6)
    asserts = {value: f"assert {function}({value!r}) == {results[value]!r}\n" for value in [witness, *regression]}
    case = Repair("generated.py", function, original, mutant, contract, "",
                  asserts[witness], "".join(asserts[value] for value in regression))
    failure = run_checks(case, broken)
    if failure["exit"] != 1 or "AssertionError" not in failure["diagnostic"] or not run_checks(case, correct, True)["passed"]:
        raise ValueError(f"The generated repair did not verify: {kind}")
    ((line, replacement),) = ((line, after) for line, (before, after) in enumerate(
        zip(broken.splitlines(), correct.splitlines(), strict=True), 1) if before != after)
    return kind, case, broken, line, replacement


def generated_patch_examples(count, seed, *, unseen_families=False):
    rng = Random(seed)
    kinds = DEV_KINDS if unseen_families else TRAIN_KINDS
    mutations = UNSEEN_MUTATIONS if unseen_families else MUTATIONS
    for index in range(count):
        kind = kinds[index % len(kinds)]
        correct_fragment, mutant, contract = mutations[kind][(index // len(kinds)) % 2]
        function = f"compute_{rng.getrandbits(40):010x}"
        body, observed_inputs = program(kind, rng)
        header = "# Local computation\n" if index % 3 else ""
        correct = f"{header}def {function}(x):\n{body}\n"
        domain = range(0, 8) if kind == "reverse_index" else range(-4, 45)
        inputs = dict.fromkeys((*observed_inputs, *domain))
        yield verified_mutation(kind, function, correct, correct_fragment, mutant, contract, inputs, rng)


def grouped_indices(rng):
    groups = rng.choice(("buckets", "groups", "batches"))
    count = rng.choice((2, 3))
    comparison = rng.choice(("==", "!="))
    alternate = ">=" if comparison == "==" else "=="
    correct = f"len(indices) {comparison} {count}"
    faulty = f"len(indices) {alternate} {count}"
    contract = f"Return groups with {'exactly' if comparison == '==' else 'anything other than'} {count} entries, in insertion order."
    body = (f"    {groups} = {{}}\n"
            f"    for index, key in enumerate(values):\n"
            f"        {groups}.setdefault(key, []).append(index)\n"
            f"    return [indices for indices in {groups}.values() if {correct}]\n")
    inputs = [tuple('a' * a + 'b' * b) for a in range(5) for b in range(4)]
    inputs += [tuple(rng.choice('abc') for _ in range(length)) for length in range(5, 14)]
    return body, correct, faulty, contract, inputs


def batch_order(rng):
    queue = rng.choice(("pending", "working", "queue"))
    last = rng.choice((False, True))
    correct = f"{queue}.pop({'-1' if last else '0'})"
    faulty = f"{queue}.pop({'0' if last else '-1'})"
    contract = f"Copy the batch and collect up to three values from the {'end' if last else 'front'} of that order."
    body = (f"    {queue} = list(values)\n"
            "    selected = []\n"
            f"    for _ in range(min(3, len({queue}))):\n"
            f"        selected.append({correct})\n"
            "    return selected\n")
    inputs = [tuple(rng.sample(range(30), length)) for length in range(12)]
    return body, correct, faulty, contract, inputs


def replacement_count(rng):
    token, rewritten = rng.choice((("--", "_"), ("(x)", "<x>"), ("#:", "@"), ("+ +", "-")))
    all_matches = rng.choice((False, True))
    limit = rng.choice((1, 2))
    unlimited = f"replace(target, {rewritten!r})"
    limited = f"replace(target, {rewritten!r}, {limit})"
    correct, faulty = (unlimited, limited) if all_matches else (limited, unlimited)
    contract = f"Replace {'all occurrences' if all_matches else f'up to {limit} occurrences'} of {token!r} with {rewritten!r}."
    body = f"    target = {token!r}\n    transformed = values.{correct}\n    return transformed\n"
    inputs = ["before" + (token + rng.choice(('a', 'z'))) * count + "after" for count in range(10)]
    return body, correct, faulty, contract, inputs


def segment_starts(rng):
    values = rng.choice(("source", "stream", "entries"))
    starts = rng.choice(("starts", "indices", "selected"))
    floor = rng.choice((0, 1, 2))
    correct = f"{values}[index - 1] < {floor}"
    faulty = f"{values}[index - 1] >= {floor}"
    contract = f"List the indices where a span of values at least {floor} starts. Exclude index zero."
    body = (f"    {values} = values\n    {starts} = []\n"
            f"    for index in range(1, len({values})):\n"
            f"        if {values}[index] >= {floor} and {correct}:\n"
            f"            {starts}.append(index)\n"
            f"    return {starts}\n")
    inputs = [(floor - 1, floor), (), (floor,), (floor, floor), (floor, floor - 1)]
    inputs += [tuple(rng.randrange(-2, 6) for _ in range(length)) for length in range(3, 12)]
    return body, correct, faulty, contract, inputs


def pipeline_patch_examples(count, seed):
    rng = Random(seed)
    families = (grouped_indices, batch_order, replacement_count, segment_starts)
    for index in range(count):
        family = families[index % len(families)]
        function = f"process_{rng.getrandbits(40):010x}"
        body, fixed, faulty, contract, inputs = family(rng)
        if index % 3 == 0:
            body = "    # Apply the selection rule.\n" + body
        source = f"def {function}(values):\n{body}"
        yield verified_mutation(f"pipeline_{family.__name__}", function, source, fixed, faulty, contract,
                                dict.fromkeys(inputs), rng)
