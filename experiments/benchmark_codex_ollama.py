"""Run bounded Codex scenarios against an installed Ollama model on the GPU."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
from threading import Lock, Thread, local
from types import SimpleNamespace

from benchmark_codex_session import (DIALOGUE_SCENARIOS, LOOKUP_TOOL, MIXED_RECEIPT_SCENARIOS, NATIVE_REPAIR_SCENARIOS,
                                     native_repair_kind, run, single_file_read)
from local_codex_gpu import OLLAMA_INSTRUCTIONS, ollama_gpu_model
from local_responses_gateway import EXEC_ARGV_PREFIX, Gateway, codex_model_info, response_items


NATIVE_FILES = ("README.md", "check.py", "checks.s")
NATIVE_PATCH = re.compile(
    r"\*\*\* Begin Patch\n\*\*\* Update File: (?P<path>src/(?:agent_mind|ouroboros)\.s)\n@@[^\n]*\n"
    r"(?P<lines>(?:[ +\-][^\n]*\n)+)\*\*\* End Patch\n?"
)


def native_source(kind):
    return "src/ouroboros.s" if kind == "solver_argument" else "src/agent_mind.s"


def native_patch_in_scope(patch, kind="mdl_floor"):
    hunk = NATIVE_PATCH.fullmatch(patch)
    if not hunk or hunk["path"] != native_source(kind):
        return False
    lines = hunk["lines"].removesuffix("\n").split("\n")
    before = [line[1:] for line in lines if line[0] != "+"]
    after = [line[1:] for line in lines if line[0] != "-"]
    if len(before) != len(after):
        return False
    changes = [(old, new) for old, new in zip(before, after, strict=True) if old != new]
    if len(changes) != 1:
        return False
    old, new = changes[0]
    old, old_marker, old_comment = old.partition("#")
    new, new_marker, new_comment = new.partition("#")
    if (old_marker, old_comment) != (new_marker, new_comment):
        return False
    old, new = " ".join(old.split()), " ".join(new.split())
    # Each fixture executes the assembled code. Only permit its bounded arithmetic or branch edits.
    if kind == "mdl_quine_weight":
        return old == "shlq $0, %rcx" and bool(re.fullmatch(r"shlq \$[0-3], %rcx", new))
    if kind == "mdl_description_cost":
        return old == "subq %rsi, %rcx" and bool(re.fullmatch(r"(?:addq|subq) %rsi, %rcx", new))
    if kind == "solver_argument":
        return old == "xorq %rax, %rax" and bool(re.fullmatch(r"movq %(?:rdi|rax), %rax", new))
    if kind == "token_digit_offset":
        return old == "addq $26, %rax" and bool(re.fullmatch(r"addq \$2[5-9], %rax", new))
    if kind == "token_upper_bound":
        return old == "jae .Lct_lo" and bool(re.fullmatch(r"j(?:a|ae|b|be|e|ne|g|ge|l|le) \.Lct_lo", new))
    if kind == "token_digit_bound":
        return old == "jae .Lct_pun" and bool(re.fullmatch(r"j(?:a|ae|b|be|e|ne|g|ge|l|le) \.Lct_pun", new))
    if kind == "token_period":
        return old == "movq $39, %rax" and bool(re.fullmatch(r"movq \$(?:3[7-9]|40), %rax", new))
    if old == "cmpq %rcx, %rax":
        return bool(re.fullmatch(r"cmpq %(?:rcx|rax), %(?:rcx|rax)", new))
    return old == "jae .Loms_z" and bool(re.fullmatch(r"j(?:a|ae|b|be|e|ne|g|ge|l|le) \.Loms_z", new))


def native_tool_in_scope(item, kind="mdl_floor"):
    if item.get("type") == "function_call" and item.get("name") == "exec_command":
        args = json.loads(item["arguments"])
        if set(args) != {"cmd"} or not args["cmd"].startswith(EXEC_ARGV_PREFIX):
            return False
        command = args["cmd"]
        argv = shlex.split(command[len(EXEC_ARGV_PREFIX):])
        if command != EXEC_ARGV_PREFIX + shlex.join(argv):
            return False
        return (argv in (["python3", "-B", "check.py"], ["ls"], ["ls", "src"])
                or any(argv in (["cat", name], ["cat", "--", name]) for name in (*NATIVE_FILES, native_source(kind))))
    if item.get("type") == "custom_tool_call" and item.get("name") == "apply_patch":
        return native_patch_in_scope(item["input"], kind)
    return item.get("type") == "message"


class BenchmarkGateway(Gateway):
    def __init__(self, config, capture=None, omit_assistant_drafts=False, retry_rejected_native_patch=False):
        super().__init__(config)
        self.capture = capture
        self.omit_assistant_drafts = omit_assistant_drafts
        self.retry_rejected_native_patch = retry_rejected_native_patch
        self.active = local()
        self.capture_lock = Lock()
        self.receipt_scope = None

    def set_receipt_scope(self, root, turns):
        path, = (turn.tool_file for turn in turns if turn.tool_file)
        self.receipt_scope = root, path

    def generate_fixture(self, body):
        if self.omit_assistant_drafts and self.scenario in DIALOGUE_SCENARIOS and isinstance(body["input"], list):
            # Keep the actual user history and vary only the visible assistant drafts.
            body = {**body, "input": [item for item in body["input"]
                                     if item.get("type", "message") != "message" or item.get("role") != "assistant"]}
        response = super().generate(body)
        if self.scenario in NATIVE_REPAIR_SCENARIOS:
            kind = native_repair_kind(self.scenario, self.seed)
            if (self.retry_rejected_native_patch and isinstance(body["input"], list)
                    and any(item.get("type") == "custom_tool_call" and item.get("name") == "apply_patch"
                            and not native_tool_in_scope(item, kind) for item in response["output"])):
                feedback = {"type": "message", "role": "developer", "content": [
                    {"type": "input_text", "text": "The proposed patch was rejected before it ran. "
                     "Change exactly one existing instruction. Use one removed line and one replacement line, "
                     "including their original indentation. Leave other lines untouched and rerun the check "
                     "only after the patch is applied."},
                ]}
                response = super().generate({**body, "input": [*body["input"], feedback]})
            if any(not native_tool_in_scope(item, kind) for item in response["output"]):
                response["output"] = response_items(
                    {"content": "Fixture rejected an out-of-scope tool call."}, False)
            return response
        if self.scenario in (*DIALOGUE_SCENARIOS, "conversation"):
            if any(item.get("type") in ("function_call", "custom_tool_call") for item in response["output"]):
                response["output"] = response_items(
                    {"content": "Fixture rejected a tool call in a conversation-only turn."}, False)
            return response
        if self.receipt_scope is None:
            return response
        root, path = self.receipt_scope
        for item in response["output"]:
            if item.get("type") != "function_call" or item.get("name") != "exec_command":
                continue
            command = json.loads(item["arguments"]).get("cmd", "")
            if not single_file_read(command, path, root=root):
                response["output"] = response_items(
                    {"content": "Fixture rejected an out-of-scope command."}, False)
                break
            item["arguments"] = json.dumps({"cmd": EXEC_ARGV_PREFIX + shlex.join(["cat", "--", path])})
        return response

    def generate(self, body):
        if self.capture is None:
            return self.generate_fixture(body)
        trace = {"scenario": self.scenario, "seed": self.seed, "request": body, "calls": [],
                 "lookup_alias": self.lookup_alias, "lookup_parameter": self.lookup_parameter}
        self.active.trace = trace
        try:
            response = self.generate_fixture(body)
            trace["response"] = response
            return response
        finally:
            with self.capture_lock, self.capture.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
            del self.active.trace

    def request_generation(self, path, data, use_text_instructions=True):
        generated = super().request_generation(path, {**data, "keep_alive": "90s"}, use_text_instructions)
        if self.capture is not None:
            self.active.trace["calls"].append({"path": path, "input": deepcopy(data), "generated": deepcopy(generated)})
        return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tokenizer", default="build/qwen3-1.7b-train-base")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--instructions-file", type=Path, default=OLLAMA_INSTRUCTIONS,
                        help="Use the 8B launcher instructions unless an alternate file is supplied")
    parser.add_argument("--compact-codex", action="store_true",
                        help="Evaluate the gateway's compact system-message mode")
    parser.add_argument("--omit-assistant-drafts", action="store_true",
                        help="Evaluate dialogue using all user turns without earlier assistant drafts")
    parser.add_argument("--label-tool-results", action="store_true",
                        help="Include the name of the source tool inside each result in the raw prompt")
    parser.add_argument("--retry-rejected-native-patch", action="store_true",
                        help="Give the model one chance to revise a patch rejected by the native fixture")
    parser.add_argument("--lookup-alias", default=LOOKUP_TOOL)
    parser.add_argument("--lookup-parameter", default="key")
    parser.add_argument("--repair-split-read-argv", action="store_true",
                        help="Enable the local Codex gateway's split-path retry")
    parser.add_argument("--recover-model-missed-read", action="store_true",
                        help="Enable the gateway's retry for omitted explicit terminal reads")
    parser.add_argument("--receipt-references", action="store_true",
                        help="Use model-selected references to render exact values from tool receipts")
    parser.add_argument("--enforce-requested-repair-order", action="store_true",
                        help="Retry a skipped check or source read for explicitly ordered repair requests")
    parser.add_argument("--structured-assembly-edit", action="store_true",
                        help="Ask the model for a line and replacement instruction instead of a patch")
    parser.add_argument("--output-tokens", type=int, default=160)
    parser.add_argument("--turn-timeout", type=int, default=12)
    parser.add_argument("--reasoning-budget", type=int, default=0,
                        help="Enable bounded hidden reasoning for the evaluated model")
    reasoning_scope = parser.add_mutually_exclusive_group()
    reasoning_scope.add_argument("--reasoning-only-before-tools", action="store_true",
                                 help="Spend the reasoning budget before opening tool selection")
    reasoning_scope.add_argument("--reasoning-only-after-repair-read", action="store_true",
                                 help="Spend the reasoning budget after a failed check and successful source read")
    parser.add_argument("--capture", action="store_true",
                        help="Save benchmark fixture requests and model replies to wire.jsonl")
    parser.add_argument("--case", nargs=2, metavar=("SCENARIO", "SEED"), action="append", required=True)
    args = parser.parse_args()
    if not 0 <= args.reasoning_budget < args.output_tokens:
        parser.error("The reasoning budget must be nonnegative and below the output limit.")
    if (args.reasoning_only_before_tools or args.reasoning_only_after_repair_read) and not args.reasoning_budget:
        parser.error("A reasoning scope requires a positive reasoning budget.")
    cases = [(scenario, int(seed)) for scenario, seed in args.case]
    if args.turn_timeout < 1:
        parser.error("The turn timeout must be positive.")
    forward_tools = [args.lookup_alias]
    if any(scenario in NATIVE_REPAIR_SCENARIOS for scenario, _ in cases):
        forward_tools.append("apply_patch")
    args.output.mkdir(parents=True)
    context = 4096
    config = SimpleNamespace(
        port=0, ollama_url=args.ollama_url, context=context, threads=2,
        cpu_only=False, trace=False, compact_codex=args.compact_codex, stop_repeated_exec=True,
        stop_repeated_tool=True, repair_split_read_argv=args.repair_split_read_argv,
        recover_model_missed_read=args.recover_model_missed_read,
        ollama_receipt_references=args.receipt_references,
        enforce_requested_repair_order=args.enforce_requested_repair_order,
        structured_assembly_edit=args.structured_assembly_edit,
        forward_tool=forward_tools, exec_argv=True, exec_argv_only=True,
        raw_model=[args.model], multi_step_model=[args.model], nonthinking_tool_model=[args.model],
        reasoning_model=[args.model] if args.reasoning_budget else [], reasoning_budget=args.reasoning_budget,
        reasoning_only_before_tools=args.reasoning_only_before_tools,
        reasoning_only_after_repair_read=args.reasoning_only_after_repair_read,
        label_tool_results=args.label_tool_results,
        output_tokens=args.output_tokens, qwen_template=args.tokenizer,
        chat_template=None, hf_model_path=None, advertise_model=[args.model],
    )
    with ollama_gpu_model(args.ollama_url, args.model, context) as placement:
        (args.output / "placement.json").write_text(json.dumps(placement, indent=2) + "\n")
        capture = args.output / "wire.jsonl" if args.capture else None
        with BenchmarkGateway(config, capture, omit_assistant_drafts=args.omit_assistant_drafts,
                              retry_rejected_native_patch=args.retry_rejected_native_patch) as gateway:
            gateway.lookup_alias = args.lookup_alias
            gateway.lookup_parameter = args.lookup_parameter
            worker = Thread(target=gateway.serve_forever)
            worker.start()
            try:
                for scenario, seed in cases:
                    gateway.scenario, gateway.seed = scenario, seed
                    gateway.receipt_scope = None
                    print(f"{args.model} {scenario} {seed}", flush=True)
                    asyncio.run(run(SimpleNamespace(
                        scenario=scenario, seed=seed, model=args.model,
                        base_url=f"http://127.0.0.1:{gateway.server_port}/v1",
                        timeout=args.turn_timeout, startup_timeout=12, lookup_alias=args.lookup_alias,
                        lookup_parameter=args.lookup_parameter, lookup_english=True,
                        instructions_file=args.instructions_file, paraphrase_followup=False,
                        model_catalog=([codex_model_info(args.model, context, native_patch=True)]
                                       if scenario in NATIVE_REPAIR_SCENARIOS else None),
                        fixture_ready=(gateway.set_receipt_scope
                                       if scenario in ("lookup_receipts", "lookup_receipts_paths", *MIXED_RECEIPT_SCENARIOS,
                                                       "conditional_receipts",
                                                       "conditional_receipts_directory") else None),
                        output=args.output / f"{scenario}-{seed}.jsonl", training_instructions=False,
                    )))
            finally:
                gateway.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
