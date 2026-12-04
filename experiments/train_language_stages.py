"""Pretrain Ouroboros on books, fine-tune on comparisons, and optimize a verifiable reward."""

import argparse
import hashlib
import io
import random
import re
import subprocess
import time
import unicodedata
import zipfile
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import torch
from torch.nn import functional as F

from pretrain_language import HIDDEN, ROOT, TEXT, Mind, encode, save_weights


CORPUS_URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
BOOKS = ("austen-emma.txt", "carroll-alice.txt", "chesterton-brown.txt")
TEST_BOOK = "burgess-busterbrown.txt"
CONTEXT = 64
BOOK_BATCH = 192
FORMATS = (
    ("max of {} and {}: ", "min of {} and {}: "),
    ("larger of {} and {}: ", "smaller of {} and {}: "),
    ("which is bigger: {} or {}: ", "which is lower: {} or {}: "),
)
NEW_FORMATS = (("pick the larger number: {} or {}: ", "pick the smaller number: {} or {}: "),)
COMPACT_FORMATS = (
    ("max {} {}:", "min {} {}:"),
    ("larger {} {}:", "smaller {} {}:"),
    ("{} {} max:", "{} {} min:"),
)
COMPACT_NEW_FORMATS = (("give max {} {}:", "give min {} {}:"),)


def read_books(path):
    if path:
        raw = path.read_bytes()
    else:
        with build_opener(ProxyHandler({})).open(CORPUS_URL, timeout=30) as response:
            raw = response.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("Corpus download exceeded 16 MiB")
    print(f"Corpus SHA-256 {hashlib.sha256(raw).hexdigest()}", flush=True)
    with zipfile.ZipFile(io.BytesIO(raw)) as corpus:
        texts = []
        for title in (*BOOKS, TEST_BOOK):
            raw_text = corpus.read(f"gutenberg/{title}").decode("utf-8-sig")
            header, separator, body = raw_text.partition("\n")
            if not separator or not header.startswith("["):
                body = raw_text
            ascii_text = unicodedata.normalize("NFKD", body).encode("ascii", "ignore").decode()
            text = re.sub(r"[^a-z0-9.]+", " ", ascii_text.lower()).strip()
            if len(text) < 10_000:
                raise ValueError(f"Unexpectedly short Gutenberg text: {title}")
            texts.append(text)
    return texts


def language_windows(texts):
    windows = []
    for text in texts:
        tokens = encode(text)
        for offset in range(0, len(tokens) - CONTEXT, CONTEXT):
            windows.append(tokens[offset:offset + CONTEXT + 1])
    if not windows:
        raise ValueError("No complete window found in the corpus.")
    windows = torch.tensor(windows)
    return windows[:, :-1], windows[:, 1:]


@torch.no_grad()
def language_metrics(model, dataset):
    inputs, targets = dataset
    loss, hits = 0.0, 0
    for start in range(0, len(inputs), BOOK_BATCH):
        logits = model(inputs[start:start + BOOK_BATCH])
        expected = targets[start:start + BOOK_BATCH]
        loss += F.cross_entropy(logits.flatten(0, 1), expected.flatten(), reduction="sum").item()
        hits += (logits.argmax(-1) == expected).sum().item()
    return loss / targets.numel(), hits / targets.numel()


def report_language(label, model, dataset):
    loss, accuracy = language_metrics(model, dataset)
    print(f"{label}: book loss={loss:.3f} top-1={accuracy:.2%}", flush=True)


def trigram_accuracy(train, test):
    def context(inputs):
        previous = F.pad(inputs[:, :-1], (1, 0), value=len(TEXT))
        return previous * len(TEXT) + inputs

    contexts = (len(TEXT) + 1) * len(TEXT)
    keys = (context(train[0]) * len(TEXT) + train[1]).flatten()
    counts = torch.bincount(keys, minlength=contexts * len(TEXT)).reshape(contexts, len(TEXT))
    most_common = counts.argmax(dim=-1)
    most_common[counts.sum(dim=-1) == 0] = TEXT.index(" ")
    return (most_common[context(test[0])] == test[1]).float().mean().item()


def optimize(loss, model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()


def supervised(model, optimizer, inputs, targets):
    logits = model(inputs)
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    optimize(loss, model, optimizer)


def pretrain(model, train, dev, epochs, seed):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.006)
    best_loss, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        for rows in torch.randperm(len(train[0]), generator=generator).split(BOOK_BATCH):
            supervised(model, optimizer, train[0][rows], train[1][rows])
        dev_loss, accuracy = language_metrics(model, dev)
        if dev_loss < best_loss:
            best_loss, best_state = dev_loss, deepcopy(model.state_dict())
        print(f"Pretrain {epoch}/{epochs}: dev loss={dev_loss:.3f} top-1={accuracy:.2%}", flush=True)
    model.load_state_dict(best_state)


def comparisons(pairs, formats):
    examples = []
    for (a, b), (larger, smaller) in product(pairs, formats):
        for first, second in ((a, b), (b, a)):
            examples.append((larger.format(first, second), str(b)))
            examples.append((smaller.format(first, second), str(a)))
    return examples


def comparison_datasets(seed, formats, new_formats):
    pairs = list(combinations(range(10), 2))
    random.Random(seed).shuffle(pairs)
    return (
        comparisons(pairs[:31], formats),
        comparisons(pairs[31:38], formats),
        comparisons(pairs[38:], formats),
        comparisons(pairs[38:], new_formats),
        comparisons([(11, 19), (10, 29), (12, 21), (50, 51), (80, 90)], formats[:1]),
    )


def comparison_batch(examples):
    sequences = [[0, *encode(prompt)] for prompt, _ in examples]
    answers = [encode(answer)[0] for _, answer in examples]
    width = max(map(len, sequences))
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    prompts = [sequence + [0] * (width - len(sequence)) for sequence in sequences]
    return torch.tensor(prompts), lengths, torch.tensor(answers)


def instruction_batch(examples):
    sequences = []
    for prompt, answer in examples:
        prefix, suffix = encode(prompt), encode(answer)
        sequences.append(([0, *prefix, *suffix], [-100] * len(prefix) + suffix + [0]))
    width = max(len(inputs) for inputs, _ in sequences)
    inputs = [inputs + [0] * (width - len(inputs)) for inputs, _ in sequences]
    targets = [targets + [-100] * (width - len(targets)) for _, targets in sequences]
    return torch.tensor(inputs), torch.tensor(targets)


def prompt_states(model, dataset):
    inputs, lengths, _ = dataset
    emb, rec, out, bias = model.integer_weights()
    hidden = emb.new_zeros((len(inputs), HIDDEN))
    for index, embedded in enumerate(emb[inputs].unbind(dim=1)):
        updated = model.step(hidden, embedded, rec)
        hidden = torch.where((index < lengths).unsqueeze(1), updated, hidden)
    return hidden, (emb, rec, out, bias)


@torch.no_grad()
def comparison_hits(model, dataset):
    hidden, (emb, rec, out, bias) = prompt_states(model, dataset)
    first = model.readout(hidden, out, bias).argmax(dim=-1)
    second = model.readout(model.step(hidden, emb[first], rec), out, bias).argmax(dim=-1)
    return ((first == dataset[2]) & (second == 0)).sum().item()


def exact_count(model, dataset):
    return f"{comparison_hits(model, dataset)}/{len(dataset[2])}"


def fine_tune(model, train, dev, epochs, seed, label):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    best_hits, best_state, best_epoch = -1, None, 0
    for epoch in range(1, epochs + 1):
        for rows in torch.randperm(len(train[0]), generator=generator).split(48):
            supervised(model, optimizer, train[0][rows], train[1][rows])
        hits = comparison_hits(model, dev)
        if hits > best_hits:
            best_hits, best_state = hits, deepcopy(model.state_dict())
            best_epoch = epoch
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"{label} {epoch}/{epochs}: dev exact {hits}/{len(dev[2])}", flush=True)
    model.load_state_dict(best_state)
    print(f"{label} selected epoch {best_epoch}: dev exact {best_hits}/{len(dev[2])}", flush=True)


def reward_step(model, reference, dataset, generator, samples=8):
    state, (emb, rec, out, bias) = prompt_states(model, dataset)
    first_log_probs = model.readout(state, out, bias).log_softmax(dim=-1)
    first = torch.multinomial(first_log_probs.detach().exp(), samples, replacement=True, generator=generator)
    repeated_state = state.repeat_interleave(samples, dim=0)
    second_state = model.step(repeated_state, emb[first.flatten()], rec)
    second_log_probs = model.readout(second_state, out, bias).log_softmax(dim=-1)
    second = torch.multinomial(second_log_probs.detach().exp(), 1, generator=generator)

    correct = first == dataset[2].unsqueeze(1)
    exact = correct & (second.reshape_as(first) == 0)
    reward = 0.25 * correct.float() + 0.75 * exact.float()
    advantage = reward - reward.mean(dim=1, keepdim=True)
    second_active = (first != 0).float()
    log_prob = first_log_probs.gather(1, first)
    log_prob = log_prob + second_active * second_log_probs.gather(1, second).reshape_as(first)

    with torch.no_grad():
        ref_state, (ref_emb, ref_rec, ref_out, ref_bias) = prompt_states(reference, dataset)
        ref_first = reference.readout(ref_state, ref_out, ref_bias).log_softmax(dim=-1)
        ref_second_state = reference.step(ref_state.repeat_interleave(samples, dim=0),
                                          ref_emb[first.flatten()], ref_rec)
        ref_second = reference.readout(ref_second_state, ref_out, ref_bias).log_softmax(dim=-1)
    first_kl = F.kl_div(ref_first, first_log_probs, reduction="batchmean", log_target=True)
    second_kl = F.kl_div(ref_second, second_log_probs, reduction="none", log_target=True).sum(dim=-1)
    loss = -(advantage * log_prob).mean() + 0.03 * (first_kl + (second_active.flatten() * second_kl).mean())
    return loss, exact.float().mean().item()


def reinforce(model, train, dev, steps, seed):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    reference = deepcopy(model)
    best_hits, best_state, best_step = -1, None, 0
    for step in range(1, steps + 1):
        indices = torch.randint(len(train[0]), (48,), generator=generator)
        loss, rate = reward_step(model, reference, tuple(item[indices] for item in train), generator)
        optimize(loss, model, optimizer)
        if step == 1 or step % 100 == 0 or step == steps:
            hits = comparison_hits(model, dev)
            if hits > best_hits:
                best_hits, best_state = hits, deepcopy(model.state_dict())
                best_step = step
            print(f"RL {step}/{steps}: dev exact {hits}/{len(dev[2])}, sampled exact {rate:.2%}", flush=True)
    final = deepcopy(model)
    model.load_state_dict(best_state)
    print(f"RL selected step {best_step}: dev exact {best_hits}/{len(dev[2])}", flush=True)
    return final


def native_score(binary, weights, examples):
    outputs = subprocess.run([binary, "--language-weights", weights, *(prompt for prompt, _ in examples)],
                             check=True, text=True, capture_output=True).stdout.splitlines()
    if len(outputs) != len(examples):
        raise RuntimeError("Unexpected number of native replies")
    return sum(output == expected for output, (_, expected) in zip(outputs, examples)), outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, help="Local NLTK Gutenberg zip, downloaded directly if omitted")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "language-stages")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compact", action="store_true", help="Use shorter comparison prompts")
    parser.add_argument("--pretrained", type=Path, help="Continue from existing Ouroboros language weights")
    parser.add_argument("--pretrain-epochs", type=int, default=12)
    parser.add_argument("--sft-epochs", type=int, default=120)
    parser.add_argument("--rl-steps", type=int, default=600)
    args = parser.parse_args()
    if min(args.pretrain_epochs, args.sft_epochs, args.rl_steps) < 1:
        parser.error("Training stages must all have positive lengths")
    binary = ROOT / "build" / "ouroboros"
    if not binary.is_file():
        parser.error("Run asmr build to build the native decoder first.")
    if args.output.exists():
        parser.error("Choose an output directory that does not exist.")

    started = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    *books, held_out_book = read_books(args.corpus)
    boundaries = [int(len(book) * 0.95) for book in books]
    train = language_windows([book[:end] for book, end in zip(books, boundaries)])
    dev = language_windows([book[end:] for book, end in zip(books, boundaries)])
    book_test = language_windows([held_out_book])
    print(f"Book targets: train={train[1].numel()} dev={dev[1].numel()} test={book_test[1].numel()}", flush=True)
    print(f"Trigram baseline: held-out book top-1={trigram_accuracy(train, book_test):.2%}", flush=True)

    formats, new_formats = (COMPACT_FORMATS, COMPACT_NEW_FORMATS) if args.compact else (FORMATS, NEW_FORMATS)
    datasets = comparison_datasets(args.seed, formats, new_formats)
    train_examples, dev_examples, test_examples, new_examples, two_digit_examples = datasets
    instruction_train = instruction_batch(train_examples)
    reward_train, comparison_dev = map(comparison_batch, (train_examples, dev_examples))
    test_data = comparison_batch(test_examples)
    new_data = comparison_batch(new_examples)
    print(f"Comparisons: {len(train_examples)} train / {len(dev_examples)} dev / "
          f"{len(test_examples)} held-out pairs / {len(new_examples)} new wording", flush=True)

    model = Mind()
    scratch = deepcopy(model)
    report_language("Random initialization", model, book_test)
    if args.pretrained:
        model.load_integer_weights(args.pretrained)
    else:
        pretrain(model, train, dev, args.pretrain_epochs, args.seed)
    report_language("Pretrained", model, book_test)
    args.output.mkdir(parents=True)
    pretrained = args.pretrained
    if pretrained is None:
        pretrained = args.output / "pretrained.oulm"
        save_weights(model, pretrained)
    fine_tune(model, instruction_train, comparison_dev, args.sft_epochs, args.seed, "Pretrained SFT")
    sft = args.output / "sft.oulm"
    save_weights(model, sft)
    report_language("SFT", model, book_test)
    fine_tune(scratch, instruction_train, comparison_dev, args.sft_epochs, args.seed, "Scratch SFT")
    print(f"Scratch SFT: held-out pairs {exact_count(scratch, test_data)}; "
          f"new wording {exact_count(scratch, new_data)}", flush=True)
    final = reinforce(model, reward_train, comparison_dev, args.rl_steps, args.seed)
    print(f"RL final: held-out pairs {exact_count(final, test_data)}; "
          f"new wording {exact_count(final, new_data)}", flush=True)
    rl = args.output / "rl.oulm"
    save_weights(model, rl)
    report_language("RL", model, book_test)

    all_examples = test_examples + new_examples + two_digit_examples
    for name, weights in (("Pretrained", pretrained), ("SFT", sft), ("RL", rl)):
        results = [f"{native_score(binary, weights, examples)[0]}/{len(examples)}"
                   for examples in (test_examples, new_examples, two_digit_examples)]
        print(f"{name} native exact: held-out pairs {results[0]}; new wording {results[1]}; two digits {results[2]}")
    hits, responses = native_score(binary, rl, all_examples)
    for (prompt, target), response in zip(all_examples[:12], responses[:12]):
        print(f"{prompt}{response!r} (target {target})")
    print(f"RL native total {hits}/{len(all_examples)}; elapsed {time.monotonic() - started:.1f}s")
    print(f"Weights: {args.output}")


if __name__ == "__main__":
    main()
