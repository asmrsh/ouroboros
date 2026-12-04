"""Bounded recursive improvement of a character model and its mutation policy."""

import argparse
import dataclasses as dc
import hashlib
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pretrain_language import ROOT, TEXT, encode
from train_language_stages import language_metrics, language_windows, read_books, trigram_accuracy


INPUT = -1
WIDTHS = (16, 24, 32, 48, 64)
ACTIVATIONS = ("relu", "tanh", "gelu", "silu", "linear")
EDITORS = (
    "encoder", "embedding_width", "add_block", "remove_block", "block_width",
    "activation", "add_edge", "remove_edge", "delay", "readout", "optimizer",
    "learning_rate", "schedule", "sampling", "batch_size",
)


@dc.dataclass(frozen=True)
class Edge:
    source: int
    delay: int = 0

    @property
    def key(self):
        return f"{self.source}_{self.delay}"


@dc.dataclass(frozen=True)
class Block:
    id: int
    width: int
    activation: str
    inputs: tuple[Edge, ...]


@dc.dataclass(frozen=True)
class Genome:
    embedding_width: int = 24
    encoder: str = "char"
    blocks: tuple[Block, ...] = (Block(0, 24, "relu", (Edge(INPUT), Edge(0, 1))),)
    readout: tuple[int, ...] = (0,)
    optimizer: str = "adam"
    learning_rate: float = 0.006
    schedule: str = "constant"
    sampling: str = "uniform"
    batch_size: int = 96

    @property
    def widths(self):
        return {INPUT: self.embedding_width, **{block.id: block.width for block in self.blocks}}

    @property
    def work(self):
        widths = self.widths
        return (
            sum(widths[edge.source] * block.width for block in self.blocks for edge in block.inputs)
            + sum(widths[source] * len(TEXT) for source in self.readout)
            + self.embedding_width * (self.encoder == "bigram")
        )


def decode_genome(data):
    fields = dict(data)
    fields["blocks"] = tuple(Block(block["id"], block["width"], block["activation"],
                                   tuple(Edge(**edge) for edge in block["inputs"]))
                             for block in fields["blocks"])
    fields["readout"] = tuple(fields["readout"])
    return Genome(**fields)


class GraphModel(nn.Module):
    def __init__(self, genome):
        super().__init__()
        self.genome = genome
        widths = genome.widths
        self.embedding = nn.Embedding(len(TEXT), genome.embedding_width)
        self.context = nn.Embedding(257, genome.embedding_width) if genome.encoder == "bigram" else None
        if self.context is not None:
            nn.init.zeros_(self.context.weight)
        self.blocks = nn.ModuleDict({
            str(block.id): nn.ModuleDict({
                edge.key: nn.Linear(widths[edge.source], block.width, bias=False) for edge in block.inputs
            }) for block in genome.blocks
        })
        self.biases = nn.ParameterDict({
            str(block.id): nn.Parameter(torch.zeros(block.width)) for block in genome.blocks
        })
        self.heads = nn.ModuleDict({
            str(source): nn.Linear(widths[source], len(TEXT), bias=False) for source in genome.readout
        })
        self.bias = nn.Parameter(torch.zeros(len(TEXT)))
        self.parallel = all(edge.source < block.id for block in genome.blocks for edge in block.inputs)

    @staticmethod
    def activate(state, activation):
        return {
            "relu": torch.relu, "tanh": torch.tanh, "gelu": F.gelu,
            "silu": F.silu, "linear": lambda state: state,
        }[activation](state)

    def predict(self, values):
        return self.bias + sum(self.heads[str(source)](values[source]) for source in self.genome.readout)

    def forward(self, inputs):
        embedding = self.embedding(inputs)
        if self.context is not None:
            previous = F.pad(inputs[:, :-1], (1, 0))
            embedding = embedding + self.context((previous * len(TEXT) + inputs) % 257)
        if self.parallel:
            values = {INPUT: embedding}
            for block in self.genome.blocks:
                paths = self.blocks[str(block.id)]
                result = self.biases[str(block.id)]
                for edge in block.inputs:
                    source = values[edge.source]
                    if edge.delay:
                        source = F.pad(source[:, :-edge.delay], (0, 0, edge.delay, 0))[:, :inputs.shape[1]]
                    result = result + paths[edge.key](source)
                values[block.id] = self.activate(result, block.activation)
            return self.predict(values)

        # Precompute all input projections, then execute graph edges by timestamp.
        widths = self.genome.widths
        zeros = {source: embedding.new_zeros((len(inputs), width)) for source, width in widths.items()}
        source_inputs = {
            (block.id, edge.delay): self.blocks[str(block.id)][edge.key](embedding)
            for block in self.genome.blocks for edge in block.inputs if edge.source == INPUT
        }
        history = []
        for t, embedded in enumerate(embedding.unbind(dim=1)):
            values = {INPUT: embedded}
            for block in self.genome.blocks:
                paths = self.blocks[str(block.id)]
                result = self.biases[str(block.id)]
                for edge in block.inputs:
                    moment = t - edge.delay
                    if edge.source == INPUT:
                        if moment >= 0:
                            result = result + source_inputs[block.id, edge.delay][:, moment]
                    else:
                        if moment == t:
                            source = values[edge.source]
                        elif moment >= 0:
                            source = history[moment][edge.source]
                        else:
                            source = zeros[edge.source]
                        result = result + paths[edge.key](source)
                values[block.id] = self.activate(result, block.activation)
            history.append(values)
        return self.predict({source: torch.stack([values[source] for values in history], dim=1)
                             for source in self.genome.readout})

    @torch.no_grad()
    def inherit(self, parent):
        previous = dict(parent.named_parameters())
        for name, weight in self.named_parameters():
            old = previous.get(name)
            if old is not None:
                overlap = tuple(slice(min(a, b)) for a, b in zip(weight.shape, old.shape))
                weight[overlap].copy_(old[overlap])
                if weight.ndim == 2 and weight.shape[1] > old.shape[1] and not name.startswith("embedding."):
                    weight[:old.shape[0], old.shape[1]:].zero_()
            elif name.startswith("heads."):
                # A new readout starts neutral while retaining its gradient.
                weight.zero_()
            elif name.startswith("blocks.") and name.split(".")[1] in parent.blocks:
                # New edges between existing blocks start as no-ops.
                weight.zero_()


def different(rng, current, choices):
    return rng.choice([value for value in choices if value != current])


def possible_edges(genome, target):
    return [Edge(source, delay) for source in genome.widths for delay in range(4)
            if delay or source < target]


def apply_edit(genome, edit, rng):
    choose = rng.choice
    blocks = list(genome.blocks)
    if edit == "encoder":
        return dc.replace(genome, encoder=different(rng, genome.encoder, ("char", "bigram")))
    if edit == "embedding_width":
        return dc.replace(genome, embedding_width=different(rng, genome.embedding_width, WIDTHS))
    if edit == "optimizer":
        return dc.replace(genome, optimizer=different(rng, genome.optimizer, ("adam", "adamw", "sgd")))
    if edit == "learning_rate":
        rate = min(0.048, max(0.0015, genome.learning_rate * choose((0.5, 0.75, 1.5, 2))))
        return dc.replace(genome, learning_rate=rate)
    if edit == "schedule":
        return dc.replace(genome, schedule=different(rng, genome.schedule, ("constant", "cosine")))
    if edit == "sampling":
        return dc.replace(genome, sampling=different(rng, genome.sampling, ("uniform", "hard", "easy")))
    if edit == "batch_size":
        return dc.replace(genome, batch_size=different(rng, genome.batch_size, (48, 96, 144)))
    if edit == "add_block" and len(blocks) < 5:
        identity = max(block.id for block in blocks) + 1
        sources = [Edge(choose(list(genome.widths)))]
        if rng.random() < 0.5:
            sources.append(Edge(identity, choose((1, 2))))
        new = Block(identity, choose(WIDTHS), choose(ACTIVATIONS), tuple(sources))
        return dc.replace(genome, blocks=(*blocks, new), readout=(*genome.readout, identity))
    if edit == "remove_block" and len(blocks) > 1:
        removed = choose(blocks)
        blocks = [dc.replace(block, inputs=tuple(edge for edge in block.inputs if edge.source != removed.id)
                             or (Edge(INPUT),)) for block in blocks if block != removed]
        readout = tuple(source for source in genome.readout if source != removed.id) or (blocks[-1].id,)
        return dc.replace(genome, blocks=tuple(blocks), readout=readout)
    if edit == "readout":
        source = choose(list(genome.widths))
        if source not in genome.readout:
            return dc.replace(genome, readout=(*genome.readout, source))
        if len(genome.readout) > 1:
            return dc.replace(genome, readout=tuple(value for value in genome.readout if value != source))
        return genome

    index = rng.randrange(len(blocks))
    block = blocks[index]
    if edit == "activation":
        block = dc.replace(block, activation=different(rng, block.activation, ACTIVATIONS))
    elif edit == "block_width":
        block = dc.replace(block, width=different(rng, block.width, WIDTHS))
    elif edit == "add_edge" and len(block.inputs) < 5:
        available = [edge for edge in possible_edges(genome, block.id) if edge not in block.inputs]
        if available:
            block = dc.replace(block, inputs=(*block.inputs, choose(available)))
    elif edit == "remove_edge" and len(block.inputs) > 1:
        delete = choose(block.inputs)
        block = dc.replace(block, inputs=tuple(edge for edge in block.inputs if edge != delete))
    elif edit == "delay":
        old = choose(block.inputs)
        available = [edge for edge in possible_edges(genome, block.id)
                     if edge.source == old.source and edge not in block.inputs]
        if available:
            replacement = choose(available)
            inputs = (*block.inputs, replacement) if len(block.inputs) < 5 else tuple(
                replacement if edge == old else edge for edge in block.inputs
            )
            block = dc.replace(block, inputs=inputs)
    else:
        return genome
    blocks[index] = block
    return dc.replace(genome, blocks=tuple(blocks))


@dc.dataclass(frozen=True)
class Strategy:
    width: int = 16
    rate: float = 0.025
    exploration: float = 0.25
    edits: int = 1


class SearchPolicy(nn.Module):
    def __init__(self, strategy, parent=None):
        super().__init__()
        self.strategy = strategy
        self.network = nn.Sequential(nn.Linear(8, strategy.width), nn.Tanh(), nn.Linear(strategy.width, len(EDITORS)))
        if parent is None:
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)
        else:
            with torch.no_grad():
                for current, previous in zip(self.parameters(), parent.parameters()):
                    overlap = tuple(slice(min(a, b)) for a, b in zip(current.shape, previous.shape))
                    current[overlap].copy_(previous[overlap])
        self.optimizer = torch.optim.Adam(self.parameters(), lr=strategy.rate)

    def distribution(self, genome, loss, generation):
        features = torch.tensor([
            min(loss, 6) / 3, len(genome.blocks) / 5, genome.work / 12_000,
            genome.embedding_width / 64, len(genome.readout) / 6,
            sum(edge.delay > 0 for block in genome.blocks for edge in block.inputs) / 8,
            genome.learning_rate / 0.048, min(generation, 30) / 30,
        ])
        scores = self.network(features).softmax(dim=-1)
        epsilon = self.strategy.exploration
        return (1 - epsilon) * scores + epsilon / len(EDITORS)

    def propose(self, genome, loss, generation, rng, uniform=False):
        logs, names = [], []
        for _ in range(self.strategy.edits):
            probabilities = self.distribution(genome, loss, generation)
            weights = None if uniform else probabilities.detach().tolist()
            order = list(range(len(EDITORS)))
            while order:
                remaining = None if weights is None else [weights[index] for index in order]
                index = rng.choices(order, weights=remaining, k=1)[0]
                proposed = apply_edit(genome, EDITORS[index], rng)
                if proposed != genome and proposed.work <= 24_000:
                    denominator = probabilities[order].sum()
                    logs.append((probabilities[index] / denominator).log())
                    names.append(EDITORS[index])
                    genome = proposed
                    break
                order.remove(index)
        return genome, logs, names

    def update(self, outcomes):
        policy_terms = [-reward * torch.stack(logs).mean() for reward, logs in outcomes if logs]
        if policy_terms:
            self.optimizer.zero_grad(set_to_none=True)
            torch.stack(policy_terms).mean().backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()


def mutate_strategy(strategy, rng):
    options = {"width": (8, 16, 24, 32), "rate": (0.01, 0.025, 0.05),
               "exploration": (0.10, 0.25, 0.50), "edits": (1, 2, 3)}
    field = rng.choice(list(options))
    return dc.replace(strategy, **{field: different(rng, getattr(strategy, field), options[field])})


@dc.dataclass
class Result:
    model: GraphModel
    loss: float
    accuracy: float
    cpu: float = 0.0

    @property
    def score(self):
        return self.loss + 0.035 * math.log(self.model.genome.work / Genome().work)


def fork(parent, genome, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GraphModel(genome)
    if parent is not None:
        model.inherit(parent)
    return model


def fit(model, train, dev, seed, updates):
    genome = model.genome
    rate = genome.learning_rate
    factory = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[genome.optimizer]
    optimizer = factory(model.parameters(), lr=rate)
    schedule = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, eta_min=rate / 5)
                if genome.schedule == "cosine" else None)
    rng = torch.Generator().manual_seed(seed)
    inputs, targets = train
    started = time.process_time()
    for _ in range(updates):
        pool = genome.batch_size * (1 if genome.sampling == "uniform" else 2)
        rows = torch.randint(len(inputs), (pool,), generator=rng)
        logits = model(inputs[rows])
        losses = F.cross_entropy(logits.transpose(1, 2), targets[rows], reduction="none").mean(dim=-1)
        if genome.sampling != "uniform":
            hard = genome.sampling == "hard"
            chosen = losses.detach().topk(genome.batch_size, largest=hard).indices
            losses = losses[chosen]
        optimizer.zero_grad(set_to_none=True)
        losses.mean().backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if schedule is not None:
            schedule.step()
    loss, accuracy = language_metrics(model, dev)
    if not math.isfinite(loss):
        loss, accuracy = 1000.0, 0.0
    return Result(model, loss, accuracy, time.process_time() - started)


class Engine:
    def __init__(self, train, dev, policy, seed, updates, uniform=False):
        self.train = train
        self.dev = dev
        self.policy = policy
        self.rng = random.Random(seed)
        self.evaluation_seed = seed
        self.updates = updates
        self.uniform = uniform
        self.cpu = 0.0
        self.total_updates = 0
        self.events = []

    def generation_seed(self, generation):
        return random.Random(f"{self.evaluation_seed}:{generation}").randrange(1 << 30)

    def evaluate(self, parent, genome, seed):
        child = fork(parent.model, genome, seed)
        result = fit(child, self.train, self.dev, seed, self.updates)
        self.cpu += result.cpu
        self.total_updates += self.updates
        return result

    def offspring(self, parent, weight_only, policy, seed, generation, count, rng):
        results = []
        outcomes = []
        for _ in range(count):
            genome, logs, edits = policy.propose(parent.model.genome, parent.loss, generation, rng, self.uniform)
            child = self.evaluate(parent, genome, seed)
            reward = max(-1.0, min(1.0, (weight_only.score - child.score) * 8))
            self.events.append({"generation": generation, "edits": edits, "loss": child.loss,
                                "score": child.score, "reward": reward})
            results.append(child)
            outcomes.append((reward, logs))
        if not self.uniform:
            policy.update(outcomes)
        return results

    def step(self, parent, generation, children, meta):
        seed = self.generation_seed(generation)
        control = self.evaluate(parent, parent.model.genome, seed)
        family = self.offspring(parent, control, self.policy, seed, generation, children, self.rng)
        strategy_changed = False
        if meta:
            strategy = mutate_strategy(self.policy.strategy, self.rng)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                challenger = SearchPolicy(strategy, self.policy)
            paired_seed = self.rng.randrange(1 << 30)
            if self.uniform:
                # Match the adaptive run's evaluation budget with more random offspring.
                family.extend(self.offspring(parent, control, self.policy, seed, generation, 6, self.rng))
            else:
                original_rng = random.Random(paired_seed)
                revised_rng = random.Random(paired_seed)
                original_warmup = self.offspring(parent, control, self.policy, seed, generation, 1, original_rng)
                revised_warmup = self.offspring(parent, control, challenger, seed, generation, 1, revised_rng)
                original = self.offspring(parent, control, self.policy, seed, generation, 2, original_rng)
                revised = self.offspring(parent, control, challenger, seed, generation, 2, revised_rng)
                original_score = min(candidate.score for candidate in original)
                revised_score = min(candidate.score for candidate in revised)
                strategy_changed = revised_score + 0.001 < original_score
                if strategy_changed:
                    self.policy = challenger
                self.events.append({"generation": generation, "strategy": dc.asdict(strategy),
                                    "accepted": strategy_changed, "incumbent_score": original_score,
                                    "challenger_score": revised_score})
                family.extend(original_warmup + revised_warmup + original + revised)
        champion = min([parent, control, *family], key=lambda result: result.score)
        self.events.append({"generation": generation, "evaluation_seed": seed, "selected": dc.asdict(champion.model.genome),
                            "loss": champion.loss, "score": champion.score,
                            "structural_change": architecture(champion.model.genome) != architecture(parent.model.genome)})
        print(f"{'random' if self.uniform else 'adaptive'} gen {generation}: "
              f"loss={champion.loss:.3f} score={champion.score:.3f} "
              f"blocks={len(champion.model.genome.blocks)} work={champion.model.genome.work} "
              f"meta={'accepted' if strategy_changed else 'unchanged'}", flush=True)
        return champion


def architecture(genome):
    return genome.encoder, genome.embedding_width, genome.blocks, genome.readout


def audit_policy(policy, start, train, dev, seed, count, updates):
    """Compare proposal quality on unused validation windows and fresh sampling seeds."""
    rng = random.Random(seed)
    default = SearchPolicy(Strategy())
    improvements = {"adaptive": [], "random": []}
    for index in range(count):
        run_seed = rng.randrange(1 << 30)
        parent = start
        baseline = fit(fork(parent.model, parent.model.genome, run_seed), train, dev, run_seed, updates)
        for name, proposer in (("adaptive", policy), ("random", default)):
            genome, _, edits = proposer.propose(parent.model.genome, parent.loss, index, random.Random(run_seed),
                                                uniform=name == "random")
            child = fit(fork(parent.model, genome, run_seed), train, dev, run_seed, updates)
            improvements[name].append({"gain": baseline.score - child.score, "edits": edits})
    for name, rows in improvements.items():
        mean = sum(row["gain"] for row in rows) / count
        wins = sum(row["gain"] > 0 for row in rows)
        print(f"Proposal audit {name}: mean gain {mean:+.4f}, improvements {wins}/{count}", flush=True)
    return improvements


def checkpoint(path, champion, engine, generation, data_signature):
    torch.save({
        "schema": 1, "genome": dc.asdict(champion.model.genome), "weights": champion.model.state_dict(),
        "strategy": dc.asdict(engine.policy.strategy), "policy": engine.policy.state_dict(),
        "policy_optimizer": engine.policy.optimizer.state_dict(), "rng": engine.rng.getstate(),
        "evaluation_seed": engine.evaluation_seed,
        "generation": generation, "data_signature": data_signature,
    }, path)


def read_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["schema"] != 1:
        raise ValueError("Unknown checkpoint schema")
    model = GraphModel(decode_genome(data["genome"]))
    model.load_state_dict(data["weights"])
    policy = SearchPolicy(Strategy(**data["strategy"]))
    policy.load_state_dict(data["policy"])
    policy.optimizer.load_state_dict(data["policy_optimizer"])
    return model, policy, data


@torch.no_grad()
def complete(model, text, budget=32):
    tokens = [0, *encode(text)]
    result = []
    for _ in range(budget):
        token = model(torch.tensor([tokens]))[0, -1].argmax().item()
        if token == 0:
            break
        tokens.append(token)
        result.append(TEXT[token])
    return "".join(result)


def summarize(label, model, test, cpu, updates):
    loss, accuracy = language_metrics(model, test)
    stats = {"loss": loss, "accuracy": accuracy, "work": model.genome.work,
             "cpu_seconds": cpu, "updates": updates, "genome": dc.asdict(model.genome)}
    print(f"{label}: book loss={loss:.3f} top-1={accuracy:.2%} "
          f"work={model.genome.work} cpu={cpu:.1f}s updates={updates}", flush=True)
    return stats


def evaluate_saved(paths, test, digest):
    for path in paths:
        model, _, data = read_checkpoint(path)
        if data["data_signature"] != digest:
            raise ValueError(f"The checkpoint belongs to a different corpus: {path}")
        started = time.process_time()
        loss, accuracy = language_metrics(model, test)
        seconds = time.process_time() - started
        print(json.dumps({
            "checkpoint": str(path), "corpus": digest, "generation": data["generation"],
            "genome": dc.asdict(model.genome), "parameters": sum(weight.numel() for weight in model.parameters()),
            "heldout_loss": loss, "heldout_top1": accuracy, "heldout_targets": test[1].numel(),
            "inference_cpu_seconds": seconds,
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "recursive-language")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--complete", nargs=2, metavar=("CHECKPOINT", "PREFIX"))
    mode.add_argument("--evaluate", type=Path, action="append", metavar="CHECKPOINT",
                      help="Compare saved weights on the held-out book without training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--children", type=int, default=3)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--audit-candidates", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.complete:
        model, _, _ = read_checkpoint(args.complete[0])
        print(complete(model, args.complete[1]))
        return
    if not args.evaluate and (min(args.generations, args.children, args.updates, args.audit_candidates) < 1
                              or args.output.exists()):
        parser.error("Use positive budgets and an unused output directory.")

    *books, test_book = read_books(args.corpus)
    digest = hashlib.sha256("\n\n".join([*books, test_book]).encode()).hexdigest()
    test = language_windows([test_book])
    if args.evaluate:
        evaluate_saved(args.evaluate, test, digest)
        return
    cutoffs = [int(len(book) * 0.95) for book in books]
    train = language_windows([book[:cut] for book, cut in zip(books, cutoffs)])
    dev_data = language_windows([book[cut:] for book, cut in zip(books, cutoffs)])
    sample = torch.randperm(len(dev_data[0]), generator=torch.Generator().manual_seed(args.seed))
    split = min(len(sample) // 2, 256)
    dev = tuple(tensor[sample[:split]] for tensor in dev_data)
    audit = tuple(tensor[sample[split:split + 128]] for tensor in dev_data)
    print(f"Corpus {digest}: {train[1].numel()} train targets, {dev[1].numel()} dev, "
          f"{test[1].numel()} test.", flush=True)

    generation_offset = 0
    if args.resume:
        model, policy, loaded = read_checkpoint(args.resume)
        if loaded["data_signature"] != digest:
            parser.error("The checkpoint belongs to a different corpus.")
        if loaded.get("evaluation_seed", args.seed) != args.seed:
            parser.error("Resume with the evaluation seed recorded in the checkpoint.")
        start = Result(model, *language_metrics(model, dev))
        generation_offset = loaded["generation"]
    else:
        policy = SearchPolicy(Strategy())
        initial = fork(None, Genome(), args.seed)
        start = fit(initial, train, dev, args.seed, 48)

    adaptive = Engine(train, dev, policy, args.seed, args.updates)
    random_search = Engine(train, dev, SearchPolicy(Strategy()), args.seed, args.updates, uniform=True)
    if args.resume:
        adaptive.rng.setstate(loaded["rng"])
        random_search.rng.setstate(loaded["rng"])
    adaptive_result = random_result = start
    for generation in range(generation_offset + 1, generation_offset + args.generations + 1):
        adaptive_result = adaptive.step(adaptive_result, generation, args.children, meta=generation % 3 == 0)

    for generation in range(generation_offset + 1, generation_offset + args.generations + 1):
        random_result = random_search.step(random_result, generation, args.children, meta=generation % 3 == 0)

    # Equalize optimization updates with the search, including unsuccessful trials.
    weights_only = start
    weight_cpu = 0.0
    weight_rng = random.Random(args.seed)
    for _ in range(adaptive.total_updates // args.updates):
        continued = fork(weights_only.model, weights_only.model.genome, weight_rng.randrange(1 << 30))
        trained = fit(continued, train, dev, weight_rng.randrange(1 << 30), args.updates)
        weights_only = min(weights_only, trained, key=lambda result: result.score)
        weight_cpu += trained.cpu

    policy_audit = audit_policy(adaptive.policy, start, train, audit, args.seed + 1000,
                                args.audit_candidates, args.updates)
    print(f"Trigram baseline: {trigram_accuracy(train, test):.2%}", flush=True)
    summaries = {
        "start": summarize("start", start.model, test, start.cpu, 0),
        "adaptive": summarize("adaptive", adaptive_result.model, test, adaptive.cpu, adaptive.total_updates),
        "random": summarize("random", random_result.model, test, random_search.cpu, random_search.total_updates),
        "weights_only": summarize("weights only", weights_only.model, test, weight_cpu, adaptive.total_updates),
    }
    args.output.mkdir(parents=True)
    target = args.output / "champion.pt"
    checkpoint(target, adaptive_result, adaptive, generation, digest)
    restored, restored_policy, _ = read_checkpoint(target)
    prompts = ("she went to the ", "i do not know ", "once upon a ")
    assert [complete(restored, prompt) for prompt in prompts] == [
        complete(adaptive_result.model, prompt) for prompt in prompts
    ]
    for prompt in prompts:
        print(f"{prompt!r} -> {complete(restored, prompt)!r}")
    report = {"corpus": digest, "generation": generation, "summaries": summaries,
              "adaptive_events": adaptive.events, "random_events": random_search.events,
              "strategy": dc.asdict(restored_policy.strategy), "policy_audit": policy_audit}
    with (args.output / "evolution.json").open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Artifacts: {args.output}", flush=True)


if __name__ == "__main__":
    main()
