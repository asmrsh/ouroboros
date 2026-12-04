"""Pretrain a small, randomly initialized code model on CPU."""

import argparse
from array import array
import ast
from collections import Counter
from copy import deepcopy
from hashlib import file_digest, sha256
from itertools import chain
import json
import math
from pathlib import Path
import random
import subprocess
import time

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
from torch.nn import functional as F


SUFFIXES = {".s", ".S", ".asm", ".inc", ".nasm", ".masm", ".rs", ".py", ".ts", ".tsx",
            ".c", ".h", ".cs", ".sh", ".go", ".md"}
EOS = "<|endoftext|>"
INFILL_MARKERS = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
MAX_BYTES = 128 * 1024
MIN_INFILL_TOKENS = 17
MIN_AUDIT_FUNCTION_NODES = 24


def git_documents(root):
    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args])

    revision = git("rev-parse", "HEAD").decode().strip()
    tree = git("ls-tree", "-rlz", revision)
    for item in tree.split(b"\0"):
        if not item:
            continue
        metadata, raw_name = item.split(b"\t", 1)
        mode, kind, object_id, size = metadata.split()
        name = Path(raw_name.decode("utf-8", errors="surrogateescape"))
        if (mode in (b"100644", b"100755") and kind == b"blob"
                and name.suffix in SUFFIXES and 0 < int(size) <= MAX_BYTES):
            yield name, git("cat-file", "blob", object_id.decode())


def library_documents(root):
    paths = root.rglob("*") if root.is_dir() else [root]
    for path in sorted(paths):
        if (path.suffix in SUFFIXES and "site-packages" not in path.parts
                and not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= MAX_BYTES):
            yield path, path.read_bytes()


def text_documents(path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            document = json.loads(line).get("text")
            if not isinstance(document, str) or len(document.encode()) > MAX_BYTES:
                raise ValueError(f"Invalid or oversized text document in {path}:{line_number}")
            yield path, document.encode()


def corpus(git_roots, library_roots, excluded, seen, text_files=()):
    texts, counts = [], Counter()
    digest = sha256()
    for reader, roots in ((git_documents, git_roots), (library_documents, library_roots), (text_documents, text_files)):
        for root in roots:
            for path, data in reader(root):
                absolute = path if path.is_absolute() else root / path
                if any(absolute == entry or entry in absolute.parents for entry in excluded):
                    continue
                identity = sha256(data).digest()
                if identity in seen or b"\0" in data:
                    continue
                try:
                    text = data.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if not text.strip():
                    continue
                seen.add(identity)
                texts.append(text)
                counts[path.suffix] += len(data)
                digest.update(identity)
    return texts, {"documents": len(texts), "bytes_by_suffix": dict(sorted(counts.items())),
                   "sha256": digest.hexdigest()}


def renamed_python_function(node):
    # Keep globals, attribute names and literals. Decline scopes that need a symbol table.
    unsupported = (ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.ClassDef, ast.Lambda,
                   ast.comprehension, ast.ExceptHandler, ast.Match)
    if getattr(node, "type_params", ()) or any(
            isinstance(child, (*unsupported, ast.FunctionDef, ast.AsyncFunctionDef))
            for statement in node.body for child in ast.walk(statement)):
        return None
    copied = deepcopy(node)
    copied.name = "_function"
    if ast.get_docstring(copied, clean=False) is not None:
        del copied.body[0]
    arguments = [*copied.args.posonlyargs, *copied.args.args, copied.args.vararg,
                 *copied.args.kwonlyargs, copied.args.kwarg]
    arguments = [argument for argument in arguments if argument is not None]
    nodes = [child for statement in copied.body for child in ast.walk(statement)]
    local_order = [argument.arg for argument in arguments]
    local_order.extend(child.id for child in nodes if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store))
    unique = dict.fromkeys(local_order)
    names = {name: f"@{index}" for index, name in enumerate(unique)}
    for argument in arguments:
        argument.arg = names[argument.arg]
    for child in nodes:
        if isinstance(child, ast.Name) and child.id in names:
            child.id = names[child.id]
    return copied


def python_corpus_index(git_roots, library_roots, excluded=()):
    fingerprints = {"syntax": {}, "renamed": {}}
    totals = Counter({"files": 0, "parse_failures": 0, "functions": 0, "rename_eligible_functions": 0})
    for reader, roots in ((git_documents, git_roots), (library_documents, library_roots)):
        for root in roots:
            for path, data in reader(root):
                absolute = root / path if reader is git_documents else path
                if path.suffix != ".py" or any(absolute == entry or entry in absolute.parents for entry in excluded):
                    continue
                totals["files"] += 1
                try:
                    tree = ast.parse(data)
                except (SyntaxError, ValueError):
                    totals["parse_failures"] += 1
                    continue
                for node in ast.walk(tree):
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if sum(1 for _ in ast.walk(node)) < MIN_AUDIT_FUNCTION_NODES:
                        continue
                    totals["functions"] += 1
                    signatures = python_function_signatures(node)
                    totals["rename_eligible_functions"] += "renamed" in signatures
                    reference = f"{absolute}:{node.lineno}:{node.name}"
                    for mode, signature in signatures.items():
                        fingerprints[mode].setdefault(signature, reference)
    return fingerprints, dict(totals)


def python_function_signatures(node):
    signatures = {"syntax": sha256(ast.dump(node).encode()).hexdigest()}
    normalized = renamed_python_function(node)
    if normalized is not None:
        signatures["renamed"] = sha256(ast.dump(normalized).encode()).hexdigest()
    return signatures


def python_overlap_report(train_git, train_lib, dev_lib, test_git, train_exclusions=(), *, test_lib=()):
    sets = {"train": python_corpus_index(train_git, train_lib, (*dev_lib, *test_lib, *train_exclusions)),
            "dev": python_corpus_index((), dev_lib), "test": python_corpus_index(test_git, test_lib)}
    comparisons = {}
    for first, second in (("train", "dev"), ("train", "test"), ("dev", "test")):
        modes = {}
        for mode in ("syntax", "renamed"):
            left, right = sets[first][0][mode], sets[second][0][mode]
            shared = sorted(left.keys() & right.keys())
            modes[mode] = {"shared_signatures": len(shared),
                           "examples": [{first: left[key], second: right[key]} for key in shared[:8]]}
        comparisons[f"{first}/{second}"] = modes
    return {"minimum_function_ast_nodes": MIN_AUDIT_FUNCTION_NODES,
            "splits": {name: value[1] for name, value in sets.items()}, "comparisons": comparisons}


def tokenize(tokenizer, documents, eos):
    samples = array("H")
    for offset in range(0, len(documents), 64):
        for encoding in tokenizer.encode_batch(documents[offset:offset + 64], add_special_tokens=False):
            samples.extend(encoding.ids)
            samples.append(eos)
    return torch.frombuffer(samples, dtype=torch.uint16).long()


def infill_coverage(tokens, width, eos, *, short_infill=False):
    source_width = MIN_INFILL_TOKENS if short_infill else width - 3
    boundaries = (tokens == eos).nonzero().flatten().tolist()
    available = len(tokens) - width
    eligible = 0
    start = 0
    for boundary in chain(boundaries, (len(tokens),)):
        stop = min(available, boundary - source_width + 1)
        eligible += max(0, stop - start)
        start = boundary + 1
    return {"eligible_windows": eligible, "total_windows": available,
            "eligible_fraction": eligible / available}


def batches(tokens, size, width, generator, infill=None, *, infill_target_only=False, short_infill=False):
    starts = torch.randint(len(tokens) - width, (size,), generator=generator)
    window = tokens[starts[:, None] + torch.arange(width + 1)]
    target_starts = None
    target_stops = None
    if infill and infill[0] > 0:
        rate, markers, eos, infill_rng = infill
        if infill_target_only:
            target_starts = torch.zeros(size, dtype=torch.long)
        if short_infill:
            target_stops = torch.full((size,), width, dtype=torch.long)
        for row in torch.where(torch.rand(size, generator=infill_rng) < rate)[0].tolist():
            source = window[row, :-4]
            boundaries = (source == eos).nonzero().flatten()
            if len(boundaries):
                if not short_infill or int(boundaries[0]) < MIN_INFILL_TOKENS:
                    continue
                source = source[:int(boundaries[0])]
            count = len(source)
            start = int(torch.randint(8, count - 8, (), generator=infill_rng))
            end = int(torch.randint(start + 1, min(start + 32, count - 7), (), generator=infill_rng))
            prefix_tag, suffix_tag, middle_tag = markers
            sequence = torch.cat((prefix_tag, source[:start], suffix_tag, source[end:],
                                  middle_tag, source[start:end], window.new_tensor([eos])))
            window[row, :len(sequence)] = sequence
            if target_starts is not None:
                # The labels are shifted one token left of the input sequence.
                target_starts[row] = count - (end - start) + 2
            if target_stops is not None:
                window[row, len(sequence):] = eos
                target_stops[row] = len(sequence) - 1
    labels = window[:, 1:]
    if target_starts is not None:
        labels = labels.masked_fill(torch.arange(width)[None, :] < target_starts[:, None], -100)
    if target_stops is not None:
        labels = labels.masked_fill(torch.arange(width)[None, :] >= target_stops[:, None], -100)
    return window[:, :-1], labels


def loss_on(model, batch):
    device = next(model.parameters()).device
    inputs, labels = (tensor.to(device) for tensor in batch)
    logits = model(inputs, use_cache=False).logits
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten())


@torch.inference_mode()
def evaluate(model, tokens, size, width, count, seed, infill=None, *, short_infill=False):
    was_training = model.training
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    if infill is None:
        score = sum(loss_on(model, batches(tokens, size, width, rng)).item() for _ in range(count)) / count
        model.train(was_training)
        return score

    _, markers, eos, _ = infill
    device = next(model.parameters()).device
    validation_infill = (1.0, markers, eos, torch.Generator().manual_seed(seed + 1))
    loss_sum, label_count = 0.0, 0
    for _ in range(count):
        inputs, labels = batches(tokens, size, width, rng, validation_infill, infill_target_only=True,
                                 short_infill=short_infill)
        selected = labels[:, 0] == -100
        if selected.any():
            logits = model(inputs[selected].to(device), use_cache=False).logits
            targets = labels[selected].flatten().to(device)
            loss_sum += F.cross_entropy(logits.flatten(0, 1), targets, reduction="sum").item()
            label_count += int((targets != -100).sum())
    model.train(was_training)
    if not label_count:
        raise ValueError("The evaluation sample contains no eligible infill windows.")
    return loss_sum / label_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="Training run directory")
    parser.add_argument("--train-repo", type=Path, action="append", default=[])
    parser.add_argument("--train-library", type=Path, action="append", default=[])
    parser.add_argument("--train-text", type=Path, action="append", default=[], help="JSONL documents with a text field")
    parser.add_argument("--exclude-train-path", type=Path, action="append", default=[],
                        help="Reserve a file or directory from training, even if absent in the current revision")
    parser.add_argument("--focus-text", type=Path, action="append", default=[], help="JSONL training documents sampled separately")
    parser.add_argument("--focus-rate", type=float, default=0.0, help="Fraction of updates reserved for focus documents")
    parser.add_argument("--dev-library", type=Path, action="append", required=True)
    parser.add_argument("--dev-text", type=Path, action="append", default=[], help="Held-out JSONL text documents")
    parser.add_argument("--test-repo", type=Path, action="append", default=[])
    parser.add_argument("--test-library", type=Path, action="append", default=[],
                        help="Test a prepared source directory or file")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Run model updates and evaluation on CPU or the default CUDA device")
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=511)
    parser.add_argument("--learning-rate", type=float, default=0.00045)
    parser.add_argument("--initialize", type=Path, help="Start a new data phase from a local exported model")
    parser.add_argument("--architecture", type=int, nargs=5,
                        metavar=("LAYERS", "HIDDEN", "FFN", "HEADS", "KV_HEADS"),
                        help="Set the architecture for a new model with random weights")
    parser.add_argument("--tokenizer-from", type=Path, help="Reuse a tokenizer without loading model weights")
    parser.add_argument("--infill-rate", type=float, help="Fraction of training windows eligible for code infill")
    parser.add_argument("--infill-target-only", action="store_true",
                        help="Train infill rows on the missing span and report held-out infill loss")
    parser.add_argument("--short-infill", action="store_true",
                        help="Allow shorter single-document infill contexts and mask padding from loss")
    parser.add_argument("--resume", action="store_true")
    inspection = parser.add_mutually_exclusive_group()
    inspection.add_argument("--audit-corpus", action="store_true",
                            help="Report split and infill coverage using an existing tokenizer, without loading model weights")
    inspection.add_argument("--evaluate-only", action="store_true",
                            help="Evaluate a local --initialize model without training or writing a checkpoint")
    inspection.add_argument("--audit-python-overlap", action="store_true",
                            help="Check Python functions across source splits for syntax and local-name overlap")
    args = parser.parse_args()
    read_only = args.audit_corpus or args.evaluate_only or args.audit_python_overlap
    if not read_only and args.output is None:
        parser.error("Training requires an output directory.")
    if not (args.test_repo or args.test_library):
        parser.error("Supply a test repository or prepared test library.")
    if min(args.steps, args.width, args.batch, args.threads, args.eval_every) < 1 or not 512 <= args.vocab < 65536:
        parser.error("Use positive training parameters and a vocabulary size between 512 and 65535.")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("The learning rate must be finite and positive.")
    if not 0 <= args.focus_rate < 1 or bool(args.focus_text) != (args.focus_rate > 0):
        parser.error("Supply focus documents with a focus rate between zero and one.")
    if args.infill_rate is not None and (not 0 <= args.infill_rate <= 1 or args.width < 32):
        parser.error("Use an infill rate between zero and one and at least 32 context tokens.")
    if args.infill_target_only and not args.infill_rate:
        parser.error("Target-only supervision requires a positive infill rate.")
    if args.short_infill and not args.infill_target_only:
        parser.error("--short-infill requires --infill-target-only.")
    if args.initialize and (args.architecture or args.tokenizer_from):
        parser.error("An initialized model already defines its architecture and tokenizer.")
    if args.audit_corpus and (args.resume or not (args.initialize or args.tokenizer_from)):
        parser.error("Corpus audit requires --tokenizer-from or --initialize and cannot resume training.")
    if args.evaluate_only and (args.resume or not args.initialize):
        parser.error("Evaluation requires --initialize and cannot resume training.")
    if args.device == "cuda" and not (args.audit_corpus or args.audit_python_overlap) and not torch.cuda.is_available():
        parser.error("CUDA was requested, but this PyTorch runtime cannot access a CUDA GPU.")
    layers, hidden, ffn, heads, kv_heads = args.architecture or (6, 256, 768, 4, 2)
    if min(layers, hidden, ffn, heads, kv_heads) < 1 or hidden % (2 * heads) or heads % kv_heads:
        parser.error("Use a positive architecture with even attention head sizes and compatible head counts.")
    if any(not path.exists() for path in (*args.train_repo, *args.train_library, *args.dev_library, *args.test_repo, *args.test_library,
                                          *args.train_text, *args.dev_text, *args.focus_text)):
        parser.error("Every source path must exist.")
    train_git, train_lib, dev_lib, test_git = (tuple(path.resolve() for path in group) for group in
                                               (args.train_repo, args.train_library, args.dev_library, args.test_repo))
    test_lib = tuple(path.resolve() for path in args.test_library)
    if set(train_git) & set(test_git):
        parser.error("Training and test repositories must be distinct.")
    train_text, dev_text = (tuple(path.resolve() for path in group) for group in (args.train_text, args.dev_text))
    focus_text = tuple(path.resolve() for path in args.focus_text)
    train_exclusions = tuple(sorted({path.resolve() for path in args.exclude_train_path}))
    exclusion_report = {"excluded_train_paths": [str(path) for path in train_exclusions]} if train_exclusions else {}
    if (set(train_text) | set(focus_text)) & set(dev_text):
        parser.error("Training and development text files must be distinct.")
    if args.audit_python_overlap:
        if args.resume:
            parser.error("Python overlap inspection cannot resume training.")
        report = python_overlap_report(train_git, train_lib, dev_lib, test_git, train_exclusions, test_lib=test_lib)
        report.update(exclusion_report)
        report["unscanned_text_inputs"] = {"train": len(train_text), "focus": len(focus_text), "dev": len(dev_text)}
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return
    if not read_only:
        args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    seen = set()
    test, test_info = corpus(test_git, test_lib, (), seen)
    dev, dev_info = corpus((), dev_lib, (), seen)
    prose_dev, prose_dev_info = corpus((), (), (), seen, dev_text)
    focus, focus_info = corpus((), (), train_exclusions, seen, focus_text)
    train, train_info = corpus(train_git, train_lib, (*dev_lib, *test_lib, *train_exclusions), seen, train_text)
    if not all((train, dev, test)):
        raise ValueError("Train, development, and test must each contain code after filtering.")
    random.Random(args.seed).shuffle(train)
    random.Random(args.seed + 1).shuffle(focus)
    splits = {"train": train_info, "dev": dev_info, "test": test_info}
    tokenizer_path = None if read_only else args.output / "tokenizer.json"
    initializer = None
    if args.initialize and not args.audit_corpus:
        with (args.initialize / "model.safetensors").open("rb") as handle:
            initializer = file_digest(handle, "sha256").hexdigest()
    if args.resume:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    elif args.initialize or args.tokenizer_from:
        tokenizer = Tokenizer.from_file(str((args.initialize or args.tokenizer_from) / "tokenizer.json"))
    else:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(chain(train, focus), length=len(train) + len(focus), trainer=trainers.BpeTrainer(
            vocab_size=args.vocab, min_frequency=2, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[EOS]))
    eos = tokenizer.token_to_id(EOS)
    infill = None
    infill_rng = torch.Generator().manual_seed(args.seed + 1)
    if args.infill_rate is not None:
        tokenizer.add_special_tokens(list(INFILL_MARKERS))
        markers = tuple(torch.tensor([tokenizer.token_to_id(marker)]) for marker in INFILL_MARKERS)
        infill = (args.infill_rate, markers, eos, infill_rng)
    if eos is None or not 1 <= tokenizer.get_vocab_size() < 65536:
        raise ValueError("The tokenizer must have the code EOS token and fewer than 65,536 entries.")
    if not (args.resume or read_only):
        tokenizer.save(str(tokenizer_path))
    train_tokens, dev_tokens, test_tokens = (tokenize(tokenizer, split, eos) for split in (train, dev, test))
    for name, tokens in zip(splits, (train_tokens, dev_tokens, test_tokens)):
        splits[name]["tokens"] = len(tokens)
        if len(tokens) <= args.width:
            raise ValueError(f"The {name} corpus is smaller than the context window.")
    focus_tokens = None
    if focus_text:
        if not focus:
            raise ValueError("The focus corpus has no unique documents.")
        focus_tokens = tokenize(tokenizer, focus, eos)
        if len(focus_tokens) <= args.width:
            raise ValueError("The focus corpus is smaller than the context window.")
        splits["focus"] = {**focus_info, "tokens": len(focus_tokens)}
    prose_dev_tokens = None
    if dev_text:
        if not prose_dev:
            raise ValueError("The text development corpus has no unique documents.")
        prose_dev_tokens = tokenize(tokenizer, prose_dev, eos)
        if len(prose_dev_tokens) <= args.width:
            raise ValueError("The text development corpus is smaller than the context window.")
        splits["dev_text"] = {**prose_dev_info, "tokens": len(prose_dev_tokens)}

    if args.audit_corpus:
        report = {"width": args.width, "splits": splits, **exclusion_report}
        if infill:
            report["infill_rate"] = args.infill_rate
            report["focus_rate"] = args.focus_rate
            report["short_infill"] = args.short_infill
            for name, tokens in (("train", train_tokens), ("dev", dev_tokens),
                                 ("test", test_tokens), ("focus", focus_tokens)):
                if tokens is not None:
                    splits[name]["infill"] = infill_coverage(tokens, args.width, eos, short_infill=args.short_infill)
            fraction = splits["train"]["infill"]["eligible_fraction"] * (1 - args.focus_rate)
            if focus_tokens is not None:
                fraction += splits["focus"]["infill"]["eligible_fraction"] * args.focus_rate
            report["expected_training_infill_fraction"] = fraction * args.infill_rate
        print(json.dumps(report, indent=2))
        return

    from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    if args.initialize:
        config = Qwen3Config.from_pretrained(args.initialize, local_files_only=True, attn_implementation="sdpa")
        vocab_growth = tokenizer.get_vocab_size() - config.vocab_size
        added = {int(marker) for marker in infill[1] if int(marker) >= config.vocab_size} if infill else set()
        if (vocab_growth < 0 or added != set(range(config.vocab_size, tokenizer.get_vocab_size()))
                or config.eos_token_id != eos):
            raise ValueError("The initial model and vocabulary must match.")
        if args.evaluate_only and vocab_growth:
            parser.error("Evaluation requires the existing checkpoint to include all requested tokenizer tokens.")
        if args.width > config.max_position_embeddings:
            raise ValueError("The training window exceeds the initial model's context limit.")
    else:
        config = Qwen3Config(vocab_size=tokenizer.get_vocab_size(), hidden_size=hidden, intermediate_size=ffn,
                             num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
                             head_dim=hidden // heads,
                             max_position_embeddings=max(args.width, 2048), tie_word_embeddings=True,
                             bos_token_id=eos, eos_token_id=eos, use_cache=False)
        config._attn_implementation = "sdpa"
    if args.initialize and not args.resume:
        model = Qwen3ForCausalLM.from_pretrained(args.initialize, config=config, local_files_only=True)
        if vocab_growth:
            model.resize_token_embeddings(tokenizer.get_vocab_size(), mean_resizing=False)
    else:
        config.vocab_size = tokenizer.get_vocab_size()
        model = Qwen3ForCausalLM(config)
    model.to(args.device)
    if args.evaluate_only:
        model.eval()
        report = {"model": str(args.initialize.resolve()), "model_sha256": initializer,
                  "parameters": sum(parameter.numel() for parameter in model.parameters()),
                  "device": str(next(model.parameters()).device), "width": args.width, "batch": args.batch,
                  "splits": splits, "short_infill": args.short_infill, **exclusion_report}
        report["dev_loss"] = evaluate(model, dev_tokens, args.batch, args.width, 8, 741)
        report["test_loss"] = evaluate(model, test_tokens, args.batch, args.width, 16, 742)
        if args.infill_target_only:
            report["dev_infill_loss"] = evaluate(model, dev_tokens, args.batch, args.width, 12, 745, infill,
                                                 short_infill=args.short_infill)
            report["test_infill_loss"] = evaluate(model, test_tokens, args.batch, args.width, 16, 744, infill,
                                                  short_infill=args.short_infill)
        if prose_dev_tokens is not None:
            report["dev_text_loss"] = evaluate(model, prose_dev_tokens, args.batch, args.width, 8, 743)
        print(json.dumps(report, indent=2))
        return
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    rng = torch.Generator().manual_seed(args.seed)
    checkpoint = args.output / "checkpoint.pt"
    signature = {"splits": splits, **exclusion_report, "width": args.width, "batch": args.batch, "seed": args.seed,
                 "tokenizer_sha256": sha256(tokenizer_path.read_bytes()).hexdigest()}
    if args.device != "cpu":
        signature["device"] = args.device
    if initializer is not None:
        signature["initial_model_sha256"] = initializer
    if args.architecture:
        signature["architecture"] = {"layers": layers, "hidden": hidden, "intermediate": ffn,
                                      "attention_heads": heads, "key_value_heads": kv_heads}
    if args.learning_rate != 0.00045:
        signature["learning_rate"] = args.learning_rate
    if args.infill_rate is not None:
        signature["infill_rate"] = args.infill_rate
    if args.infill_target_only:
        signature["infill_target_only"] = True
    if args.short_infill:
        signature["short_infill"] = True
    if args.focus_rate:
        signature["focus_rate"] = args.focus_rate
    history = []
    finished = 0
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature or state["step"] > args.steps:
            raise ValueError("Resume requires unchanged training inputs and a total update budget that covers the saved step.")
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        if infill:
            infill_rng.set_state(state["infill_rng"])
        history, finished = state["history"], state["step"]

    hardware = {"device": str(next(model.parameters()).device)}
    if args.device == "cuda":
        hardware["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    print(json.dumps({"parameters": sum(p.numel() for p in model.parameters()), **signature, **hardware}), flush=True)
    def checkpoint_metrics(step):
        row = {"step": step, "dev_loss": evaluate(model, dev_tokens, args.batch, args.width, 8, 741)}
        if args.infill_target_only:
            row["dev_infill_loss"] = evaluate(model, dev_tokens, args.batch, args.width, 12, 745, infill,
                                             short_infill=args.short_infill)
        if prose_dev_tokens is not None:
            row["dev_text_loss"] = evaluate(model, prose_dev_tokens, args.batch, args.width, 8, 743)
        if args.focus_rate:
            row["focus_updates"] = int(step * args.focus_rate)
        return row

    if not history:
        history.append(checkpoint_metrics(0))
        print(json.dumps(history[-1]), flush=True)
    update_started = time.monotonic()
    for step in range(finished + 1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * min(step / 50, 1.0)
        optimizer.zero_grad(set_to_none=True)
        focus_update = int(step * args.focus_rate) > int((step - 1) * args.focus_rate)
        source = focus_tokens if focus_update else train_tokens
        loss = loss_on(model, batches(source, args.batch, args.width, rng, infill,
                                     infill_target_only=args.infill_target_only, short_infill=args.short_infill))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 20 == 0:
            print(f"Update {step}/{args.steps}: train loss {loss.item():.4f}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            history.append(checkpoint_metrics(step))
            print(json.dumps(history[-1]), flush=True)
            temporary = checkpoint.with_suffix(".pending")
            torch.save({"weights": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.get_state(),
                        "infill_rng": infill_rng.get_state(),
                        "step": step, "history": history, "signature": signature}, temporary)
            temporary.replace(checkpoint)

    report = {**signature, "updates": args.steps, "tokens_seen": args.steps * args.batch * args.width,
              "development": history, "updates_this_run": args.steps - finished,
              "update_phase_seconds": time.monotonic() - update_started,
              "test_loss": evaluate(model, test_tokens, args.batch, args.width, 16, 742), "hardware": hardware}
    if args.infill_target_only:
        report["test_infill_loss"] = evaluate(model, test_tokens, args.batch, args.width, 16, 744, infill,
                                              short_infill=args.short_infill)
    if args.focus_rate:
        report["focus_updates"] = int(args.steps * args.focus_rate)
        report["focus_tokens_seen"] = report["focus_updates"] * args.batch * args.width
    if args.device == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    export = args.output / "model"
    model.save_pretrained(export)
    tokenizer_source = args.initialize or args.tokenizer_from
    chat_template = (AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=True).chat_template
                     if tokenizer_source else None)
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token=EOS, bos_token=EOS,
                            model_max_length=config.max_position_embeddings,
                            chat_template=chat_template).save_pretrained(export)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
