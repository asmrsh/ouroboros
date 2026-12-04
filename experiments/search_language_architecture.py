"""Search the native Ouroboros RNN genomes and training rates on a single CPU thread."""

import argparse
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pretrain_language import ROOT, Mind, complete, save_weights, straight_through
from train_language_stages import language_metrics, language_windows, read_books, supervised, trigram_accuracy


ACTIVATIONS = ("relu", "clamp-tanh")
TOPOLOGIES = ("vanilla", "residual", "gated", "bilinear")
SHIFTS = (5, 6, 7)
RATES = (0.003, 0.006, 0.012)
BASELINE = (0, 0, 6, 0.006)
BATCH = 192
TIME_WEIGHT = 0.035


@dataclass(frozen=True)
class Candidate:
    activation: int
    topology: int
    shift: int
    learning_rate: float

    @property
    def genome(self):
        return (self.activation, self.topology, self.shift, 1, 0, 0, 0, 0)

    @property
    def label(self):
        return (f"{ACTIVATIONS[self.activation]}/{TOPOLOGIES[self.topology]} "
                f"shift={self.shift} lr={self.learning_rate:g}")

    @property
    def structure(self):
        return self.activation, self.topology


def floor(value):
    return straight_through(value, value.floor())


class SearchMind(Mind):
    def __init__(self, candidate):
        super().__init__()
        self.candidate = candidate

    def step(self, hidden, embedded, rec):
        shift = self.candidate.shift
        topology = self.candidate.topology
        accumulator = hidden @ rec
        if topology == 0:
            # For an integer embedding, floor(floor(x / a) / b) = floor(x / (a * b)).
            state = 4 * embedded + floor(accumulator / (1 << (shift + 2)))
        else:
            recurrence = floor(accumulator / (1 << shift))
            embedding = 16 * embedded
            if topology == 1:
                preactivation = embedding + recurrence + floor(hidden / 2)
            elif topology == 2:
                gate = (hidden + 64).clamp(0, 128)
                preactivation = floor(((128 - gate) * embedding + gate * (recurrence + hidden)) / 128)
            else:
                preactivation = embedding + recurrence + floor(embedding * hidden / 512)
            state = floor(preactivation / 4)

        if self.candidate.activation == 0:
            return state.clamp(0, 255)
        return state.clamp(-128, 128)


class Trial:
    def __init__(self, candidate, seed):
        self.candidate = candidate
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = SearchMind(candidate)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=candidate.learning_rate)
        self.steps = 0
        self.seconds = 0.0
        self.loss = math.inf
        self.accuracy = 0.0

    def advance(self, train, dev, schedule, budget):
        started = time.process_time()
        for rows in schedule[self.steps:budget]:
            supervised(self.model, self.optimizer, train[0][rows], train[1][rows])
        self.seconds += time.process_time() - started
        self.steps = budget
        self.loss, self.accuracy = language_metrics(self.model, dev)

    def score(self, baseline):
        return self.loss + TIME_WEIGHT * math.log(self.seconds / baseline.seconds)


def batches(size, budget, seed):
    generator = torch.Generator().manual_seed(seed)
    schedule = []
    batch_size = min(size, BATCH)
    while len(schedule) < budget:
        order = torch.randperm(size, generator=generator)
        schedule.extend(rows for rows in order.split(batch_size) if len(rows) == batch_size)
    return schedule[:budget]


def initial_population(randomizer, baseline):
    population = {baseline}
    for activation, topology in product(range(len(ACTIVATIONS)), range(len(TOPOLOGIES))):
        if activation == baseline.activation and topology == baseline.topology:
            continue
        shift, rate = randomizer.choice(SHIFTS), randomizer.choice(RATES)
        population.add(Candidate(activation, topology, shift, rate))
    space = list(product(range(len(ACTIVATIONS)), range(len(TOPOLOGIES)), SHIFTS, RATES))
    randomizer.shuffle(space)
    for config in space:
        if len(population) == 12:
            break
        population.add(Candidate(*config))
    return sorted(population, key=lambda value: (value.activation, value.topology, value.shift, value.learning_rate))


def mutate(parent, known, randomizer):
    dimensions = (range(len(ACTIVATIONS)), range(len(TOPOLOGIES)), SHIFTS, RATES)
    values = tuple(asdict(parent).values())
    neighbors = []
    for index, options in enumerate(dimensions):
        for value in options:
            candidate = Candidate(*values[:index], value, *values[index + 1:])
            if candidate not in known:
                neighbors.append(candidate)
    return randomizer.choice(neighbors) if neighbors else None


def search(train, dev, budgets, seed):
    randomizer = random.Random(seed)
    baseline_candidate = Candidate(*BASELINE)
    baseline = Trial(baseline_candidate, seed)
    known = set(initial_population(randomizer, baseline_candidate))
    trials = [baseline]
    others = sorted(known - {baseline_candidate}, key=lambda candidate: candidate.label)
    trials.extend(Trial(candidate, seed) for candidate in others)
    schedule = batches(len(train[0]), budgets[-1], seed)
    history = []

    for stage, budget in enumerate(budgets):
        for trial in trials:
            trial.advance(train, dev, schedule, budget)
        if stage == 0:
            parents = sorted(trials, key=lambda trial: trial.score(baseline))[:4]
            for parent in parents:
                candidate = mutate(parent.candidate, known, randomizer)
                if candidate is None:
                    continue
                known.add(candidate)
                trial = Trial(candidate, seed)
                trial.advance(train, dev, schedule, budget)
                trials.append(trial)

        trials.sort(key=lambda trial: trial.score(baseline))
        print(f"Budget {budget} updates, {len(trials)} candidates", flush=True)
        for trial in trials:
            history.append({"candidate": asdict(trial.candidate), "updates": budget,
                            "loss": trial.loss, "accuracy": trial.accuracy, "cpu_seconds": trial.seconds,
                            "score": trial.score(baseline)})
            print(f"  {trial.candidate.label:39s} loss={trial.loss:.3f} top-1={trial.accuracy:.2%} "
                  f"cpu={trial.seconds:.2f}s score={trial.score(baseline):.3f}", flush=True)
        if stage < len(budgets) - 1:
            quota = (8, 4, 3)[stage]
            challengers = [trial for trial in trials if trial.candidate.structure != baseline.candidate.structure]
            keep = [baseline, trials[0], *challengers[:1]]
            trials = list(dict.fromkeys(keep + trials))[:quota]
    return trials, baseline, history


def verify_native(binary, model, weights, prompts):
    actual = subprocess.run([binary, "--language-weights", weights, *prompts],
                            check=True, capture_output=True, text=True).stdout.splitlines()
    expected = [complete(model, prompt) for prompt in prompts]
    if actual != expected:
        raise RuntimeError(f"Native and Python decoder disagree for {weights}")
    return actual


def test_genomes(binary, seed):
    prompts = ("once upon a ", "what did she ", "alice went to ", "0123 4567")
    with TemporaryDirectory(prefix="ouroboros-genomes-") as directory:
        for activation, topology, shift in product(range(len(ACTIVATIONS)), range(len(TOPOLOGIES)), SHIFTS):
            candidate = Candidate(activation, topology, shift, 0.006)
            trial = Trial(candidate, seed)
            weights = Path(directory) / "probe.oulm"
            save_weights(trial.model, weights, candidate.genome)
            verify_native(binary, trial.model, weights, prompts)
            weights.unlink()
    print("Native checks passed for all 24 genomes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, help="Local NLTK Gutenberg zip")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "language-architecture")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=int, nargs=4, default=(36, 108, 324, 840))
    args = parser.parse_args()
    if sorted(set(args.budgets)) != list(args.budgets) or args.budgets[0] < 1:
        parser.error("Budgets must be four strictly increasing positive step counts")
    if args.output.exists():
        parser.error("Choose an output directory that does not exist.")
    binary = ROOT / "build" / "ouroboros"
    if not binary.is_file():
        parser.error("Run asmr build to build the native decoder first.")

    torch.set_num_threads(1)
    test_genomes(binary, args.seed)
    *books, test_book = read_books(args.corpus)
    cutoffs = [int(len(book) * 0.95) for book in books]
    train = language_windows([book[:cutoff] for book, cutoff in zip(books, cutoffs)])
    all_dev = language_windows([book[cutoff:] for book, cutoff in zip(books, cutoffs)])
    rng = torch.Generator().manual_seed(args.seed)
    dev_rows = torch.randperm(len(all_dev[0]), generator=rng)[:384]
    dev = tuple(rows[dev_rows] for rows in all_dev)
    test = language_windows([test_book])
    print(f"Training characters per sweep {train[1].numel()}, dev {dev[1].numel()}, test {test[1].numel()}.",
          flush=True)

    finalists, baseline, history = search(train, dev, args.budgets, args.seed)
    winner = finalists[0]
    print(f"Selected on dev: {winner.candidate.label}", flush=True)
    print(f"Held-out book trigram top-1={trigram_accuracy(train, test):.2%}", flush=True)
    args.output.mkdir(parents=True)
    prompts = tuple(test_book[index:index + 14] for index in range(0, 6_000, 200))
    summaries = []
    labeled_trials = [("baseline", baseline), ("winner", winner)]
    labeled_trials.extend(
        (f"challenger-{index}", trial) for index, trial in enumerate(finalists, 1)
        if trial not in (baseline, winner)
    )
    for label, trial in labeled_trials:
        path = args.output / f"{label}.oulm"
        save_weights(trial.model, path, trial.candidate.genome)
        verify_native(binary, trial.model, path, prompts)
        loss, accuracy = language_metrics(trial.model, test)
        print(f"{label}: held-out loss={loss:.3f} top-1={accuracy:.2%} "
              f"cpu={trial.seconds:.2f}s, {len(prompts)} native replies matched", flush=True)
        summaries.append({"label": label, "candidate": asdict(trial.candidate), "seed": args.seed,
                          "held_out_loss": loss, "held_out_accuracy": accuracy, "cpu_seconds": trial.seconds})

    if len(finalists) > 1:
        seed = args.seed + 1
        schedule = batches(len(train[0]), args.budgets[-1], seed)
        for label, original in labeled_trials:
            if label == "winner" and original is baseline:
                continue
            trial = Trial(original.candidate, seed)
            trial.advance(train, dev, schedule, args.budgets[-1])
            loss, accuracy = language_metrics(trial.model, test)
            print(f"Fresh seed {seed} {label}: held-out loss={loss:.3f} top-1={accuracy:.2%} "
                  f"cpu={trial.seconds:.2f}s", flush=True)
            summaries.append({"label": label, "candidate": asdict(original.candidate), "seed": seed,
                              "held_out_loss": loss, "held_out_accuracy": accuracy, "cpu_seconds": trial.seconds})

    with (args.output / "search.json").open("x") as report:
        json.dump({"seed": args.seed, "budgets": list(args.budgets), "time_weight": TIME_WEIGHT,
                   "history": history, "results": summaries}, report, indent=2)
        report.write("\n")
    print(f"Artifacts: {args.output}", flush=True)


if __name__ == "__main__":
    main()
