"""Two-line repair fixtures with a shared producer-consumer contract."""

from random import Random

from benchmark_trainer_repair import Repair, run_checks


def pipeline_case(seed):
    rng = Random(seed)
    threshold, initial, multiplier = rng.randrange(3, 7), rng.randrange(5, 9), rng.randrange(2, 4)
    first, second = f"select_{rng.getrandbits(32):08x}", f"total_{rng.getrandbits(32):08x}"
    select = (f"def {first}(values):\n"
              f"    retained = [value for value in values if value >= {threshold}]\n"
              "    return retained\n")
    fold = (f"def {second}(values):\n"
            f"    balance = {initial}\n"
            "    for value in values:\n"
            f"        balance = balance * {multiplier} - value\n"
            "    return balance\n")
    select_mutations = ((f">= {threshold}", f"> {threshold}"), ("return retained", "return sorted(retained)"))
    fold_mutations = ((f"balance = {initial}", f"balance = {initial - 2}"),
                      (f"balance * {multiplier} - value", f"balance * {multiplier + 2} + value"))
    fixed = {}
    exec(compile(select + fold, "verified_reference.py", "exec"), fixed)
    witness = (threshold + 5, threshold, threshold - 1, threshold + 2, threshold)
    inputs = [(), (threshold,), (threshold - 2, threshold + 6, threshold, threshold + 3)]
    inputs.extend(tuple(rng.randrange(-4, 16) for _ in range(length)) for length in range(4, 12))
    def tests(function, helper):
        def assertion(values):
            return f"assert {function}({values!r}) == {helper(values)!r}\n"

        return assertion(witness), "".join(map(assertion, inputs))

    specs = (
        ("eligible.py", first, select, select_mutations,
         f"Return all input values at least {threshold}, preserving order and duplicate values."),
        ("balance.py", second, fold, fold_mutations,
         f"Start at {initial}. For every input value, multiply the balance by {multiplier} and subtract that value."),
    )
    cases, sources = [], {}
    for file, name, reference, mutations, contract in specs:
        visible, regression = tests(name, fixed[name])
        case = Repair(file, name, *mutations[0], contract, "", visible, regression)
        broken = reference
        for original, mutation in mutations:
            if reference.count(original) != 1:
                raise ValueError(f"Ambiguous fixture mutation in {name}")
            broken = broken.replace(original, mutation, 1)
            if run_checks(case, reference.replace(original, mutation, 1), regression=True)["passed"]:
                raise ValueError(f"Fixture does not detect the independent defect in {name}")
        cases.append(case)
        sources[name] = (reference, broken)
    joint_visible, joint_regression = tests("run_pipeline", lambda values: fixed[second](fixed[first](values)))
    joint = Repair("pipeline.py", "run_pipeline", "", "", "Filter then fold.", "", joint_visible, joint_regression)
    implementation = f"def run_pipeline(values):\n    return {second}({first}(values))\n"
    return cases, sources, joint, implementation
