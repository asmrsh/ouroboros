"""CPU character prediction for the native 48-token, 24-unit Ouroboros RNN."""

import argparse
import random
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
TEXT = "\0abcdefghijklmnopqrstuvwxyz0123456789 =:."
VOCAB = 48
HIDDEN = 24
GENERATION_LIMIT = 28

# Original miniature English corpus. Each template yields complete sentences.
PEOPLE = ("alice", "anna", "ben", "emma", "leo", "lily", "mia", "tom")
PLACES = ("the park", "the library", "the market", "the garden", "the school")
THINGS = ("a red apple", "a small book", "a blue cup", "a new coat", "a ripe pear")
TIMES = ("at noon", "every day", "before lunch", "this morning", "after dinner")
TEMPLATES = (
    ("{} walks to {}.", PEOPLE, PLACES),
    ("{} likes to visit {}.", PEOPLE, PLACES),
    ("{} meets a friend near {}.", PEOPLE, PLACES),
    ("{} waits for the bus by {}.", PEOPLE, PLACES),
    ("{} brings {} to class.", PEOPLE, THINGS),
    ("{} looks for {} at home.", PEOPLE, THINGS),
    ("{} finds {} on the table.", PEOPLE, THINGS),
    ("{} has {} in the bag.", PEOPLE, THINGS),
    ("{} shows {} to a friend.", PEOPLE, THINGS),
    ("{} reads a book {}.", PEOPLE, TIMES),
    ("{} makes some tea {}.", PEOPLE, TIMES),
    ("{} goes for a walk {}.", PEOPLE, TIMES),
    ("{} sits by the window {}.", PEOPLE, TIMES),
    ("{} takes a short break {}.", PEOPLE, TIMES),
    ("{} writes a letter {}.", PEOPLE, TIMES),
    ("the children play near {} {}.", PLACES, TIMES),
    ("we meet at {} {}.", PLACES, TIMES),
    ("there is {} near {}.", THINGS, PLACES),
    ("can you take {} to {}.", THINGS, PLACES),
    ("i left {} beside {}.", THINGS, PLACES),
    ("please bring {} {}.", THINGS, TIMES),
    ("we can look for {} {}.", THINGS, TIMES),
    ("there was {} here {}.", THINGS, TIMES),
    ("a friend of {} waits at {}.", PEOPLE, PLACES),
)
UNSEEN_PATTERNS = (
    "tom and mia went home after the rain.",
    "anna left her coat on a chair.",
    "i washed the cup and put it away.",
    "emma opened the window to let in some air.",
    "ben found a pear under the tree.",
    "the bus was late again this morning.",
    "we can have lunch in the garden.",
    "the shop is closed for the day.",
    "lily gave her friend a book.",
    "a letter came in the mail for alice.",
    "can you close the door before dinner.",
    "leo carried the bag all the way to school.",
    "the children waited quietly in the library.",
    "the apple was sweet and the tea was hot.",
    "we read until it was time to leave.",
    "there is a bird by the window.",
)


def corpus(seed):
    split = random.Random(seed)
    train, valid = [], []
    for template, first, second in TEMPLATES:
        sentences = [template.format(a, b) for a in first for b in second]
        split.shuffle(sentences)
        boundary = len(sentences) // 5
        valid.extend(sentences[:boundary])
        train.extend(sentences[boundary:])
    assert len(set(train + valid)) == len(train) + len(valid)
    assert not set(UNSEEN_PATTERNS).intersection(train + valid)
    return train, valid


def encode(sentence):
    return [TEXT.index(character) for character in sentence]


def batch(sentences):
    sequences = [encode(sentence) for sentence in sentences]
    width = max(map(len, sequences))
    inputs = [[0, *seq] + [0] * (width - len(seq)) for seq in sequences]
    targets = [[*seq, 0] + [-100] * (width - len(seq)) for seq in sequences]
    return torch.tensor(inputs), torch.tensor(targets)


def straight_through(values, rounded):
    return rounded.detach() + (values - values.detach())


def integer_weight(values, scale, limit):
    scaled = (values * scale).clamp(-limit, limit)
    return straight_through(scaled, scaled.round())


class Mind(nn.Module):
    # Scales bind the differentiable parameters to the native int32 arrays.
    def __init__(self):
        super().__init__()
        self.embedding = nn.Parameter(torch.randint(-63, 65, (VOCAB, HIDDEN)).float() / 16)
        self.recurrent = nn.Parameter(torch.randint(-15, 17, (HIDDEN, HIDDEN)).float() / 256)
        self.output = nn.Parameter(torch.randint(-15, 17, (HIDDEN, VOCAB)).float() / 16)
        self.bias = nn.Parameter(torch.zeros(VOCAB))

    def integer_weights(self):
        return (
            integer_weight(self.embedding, 16, 128),
            integer_weight(self.recurrent, 256, 512),
            integer_weight(self.output, 16, 512),
            integer_weight(self.bias, 64, 1024),
        )

    @torch.no_grad()
    def load_integer_weights(self, path):
        parameters = (self.embedding, self.recurrent, self.output, self.bias)
        scales = (16, 256, 16, 64)
        count = sum(parameter.numel() for parameter in parameters)
        header, version, *values = struct.unpack(f"<4sI{count}i", path.read_bytes())
        if header != b"OULM" or version != 1 or max(map(abs, values)) > 1024:
            raise ValueError(f"Invalid Ouroboros language weights: {path}")
        offset = 0
        for parameter, scale in zip(parameters, scales):
            end = offset + parameter.numel()
            parameter.copy_(torch.tensor(values[offset:end]).reshape(parameter.shape) / scale)
            offset = end

    def forward(self, inputs):
        emb, rec, out, bias = self.integer_weights()
        hidden = emb.new_zeros((inputs.shape[0], HIDDEN))
        states = []
        for embedded in emb[inputs].unbind(dim=1):
            hidden = self.step(hidden, embedded, rec)
            states.append(hidden)
        return self.readout(torch.stack(states, dim=1), out, bias)

    @staticmethod
    def step(hidden, embedded, rec):
        # Native ReLU/Vanilla with norm_shift=6. This also preserves the floor
        # for negative products from its two arithmetic right shifts.
        recurrence = (hidden @ rec) / 256
        return (4 * embedded + straight_through(recurrence, recurrence.floor())).clamp(0, 255)

    @staticmethod
    def readout(hidden, out, bias):
        accumulator = hidden @ out[:, :len(TEXT)] + 16 * bias[:len(TEXT)]
        logits = accumulator / 32
        return straight_through(logits, logits.floor()) / 32


@torch.no_grad()
def evaluate(model, rows):
    inputs, targets = rows
    logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    hits = (logits.argmax(dim=-1) == targets).sum().item()
    return loss.item(), hits / (targets != -100).sum().item()


def bigram_accuracy(training, sentences):
    counts = defaultdict(Counter)
    for line in training:
        for previous, token in zip("\0" + line, line + "\0"):
            counts[previous][token] += 1
    predictions = {previous: tokens.most_common(1)[0][0] for previous, tokens in counts.items()}
    pairs = [(previous, token) for line in sentences for previous, token in zip("\0" + line, line + "\0")]
    return sum(predictions.get(previous, " ") == token for previous, token in pairs) / len(pairs)


@torch.no_grad()
def complete(model, prefix):
    tokens = [0, *encode(prefix)]
    new = []
    for _ in range(GENERATION_LIMIT):
        token = model(torch.tensor([tokens]))[0, -1].argmax().item()
        if token == 0:
            break
        tokens.append(token)
        new.append(TEXT[token])
    return "".join(new)


@torch.no_grad()
def save_weights(model, path, genome=None):
    values = [value for weights in model.integer_weights() for value in weights.int().flatten().tolist()]
    version = 1 if genome is None else 2
    with path.open("xb") as handle:
        handle.write(struct.pack(f"<4sI{len(values)}i", b"OULM", version, *values))
        if genome is not None:
            handle.write(bytes(genome))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "language.oulm")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose a new --output path.")
    native = ROOT / "build" / "ouroboros"
    if not native.is_file():
        parser.error("Run asmr build to build the native decoder first.")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    train, valid = corpus(args.seed)
    train_rows = batch(train)
    valid_rows = batch(valid)
    unseen_rows = batch(UNSEEN_PATTERNS)
    print(f"Sentences: {len(train)} train / {len(valid)} held out / {len(UNSEEN_PATTERNS)} unseen patterns")
    print(f"Training targets: {sum(len(line) + 1 for line in train)} characters including EOS")
    print(f"Bigram top-1: held out={bigram_accuracy(train, valid):.2%} "
          f"unseen={bigram_accuracy(train, UNSEEN_PATTERNS):.2%}")

    model = Mind()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    indices = list(range(len(train)))
    for epoch in range(args.epochs + 1):
        if epoch:
            order.shuffle(indices)
            for start in range(0, len(indices), 64):
                rows = indices[start:start + 64]
                inputs, targets = (item[rows] for item in train_rows)
                logits = model(inputs)
                loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        valid_loss, valid_accuracy = evaluate(model, valid_rows)
        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            best_epoch = epoch
        if epoch == 0 or epoch % 30 == 0 or epoch == args.epochs:
            train_loss, train_accuracy = evaluate(model, train_rows)
            print(f"epoch {epoch:3d} train loss={train_loss:.3f} top-1={train_accuracy:.2%} "
                  f"held-out loss={valid_loss:.3f} top-1={valid_accuracy:.2%}", flush=True)

    model.load_state_dict(best_state)
    held_loss, held_accuracy = evaluate(model, valid_rows)
    unseen_loss, unseen_accuracy = evaluate(model, unseen_rows)
    print(f"Best epoch {best_epoch}: held-out loss={held_loss:.3f} top-1={held_accuracy:.2%}; "
          f"unseen loss={unseen_loss:.3f} top-1={unseen_accuracy:.2%}")
    save_weights(model, args.output)

    examples = ("emma walks to ", "ben reads a book ", "there is a red ", "we can have lunch ")
    checks = [*examples, ""]
    checks.extend(line[:offset] for line in (*valid[:8], *UNSEEN_PATTERNS)
                  for offset in range(1, len(line), 5))
    result = subprocess.run([native, "--language-weights", args.output, *checks],
                            check=True, text=True, capture_output=True)
    actual = result.stdout.splitlines()
    expected = [complete(model, prompt) for prompt in checks]
    if actual != expected:
        raise RuntimeError("Native and training-model completions differ.")
    print(f"Native decoder matched {len(checks)} completions.")
    for prompt, suffix in zip(examples, actual):
        print(f"{prompt!r} -> {suffix!r}")
    print(f"Weights: {args.output}")


if __name__ == "__main__":
    main()
