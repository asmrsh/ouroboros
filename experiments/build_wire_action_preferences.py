"""Build action preferences from the actual Codex inference prompt and a verified fixture."""

import argparse
import json
import re
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_codex_session import (
    DIALOGUE_SCENARIOS, LOOKUP_TOOL, MIXED_RECEIPT_SCENARIOS, Turn, conditional_receipts, file_selection,
    language_switch, lookup_receipts,
    lookup_session, mixed_receipts,
    native_calculation, native_value_pair, script_arguments, single_file_read, terminal_execution, turn_checks,
)
from everyday_dialogue_cases import dialogue, direct_message
from local_agent_cases import write_rows
from local_responses_gateway import RawQwen, TOOL_NAME, completed_commands, conversation, current_request, selected_tools
from probe_codex_local import command_argv


def dialogue_turns(directory):
    for scenario in DIALOGUE_SCENARIOS:
        for report in sorted(directory.glob(f"{scenario}-*.jsonl")):
            with report.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    rubrics = (dialogue(row["seed"]) if scenario == "everyday_dialogue" else
                               direct_message(row["seed"], equipment=scenario == "direct_message_handoff"))
                    expected = Turn(**{"required": (), **rubrics[row["turn"] - 1]})
                    if row["prompt"] != expected.prompt:
                        raise ValueError(f"Dialogue prompt in {report} does not match its fixture.")
                    passed = row.get("state_correct", True) and all(turn_checks(expected, row).values())
                    reference = expected.reference_reply
                    if reference and not all(turn_checks(expected, {"reply": reference, "commands": [],
                                                                    "status": "completed"}).values()):
                        raise ValueError(f"Dialogue reference for this turn failed its rubric: {report} turn {row['turn']}")
                    yield (scenario, row["seed"], row["prompt"]), {**row, "passed": passed, "reference_reply": reference}


def observed_dialogue_pairs(wire, references, *, include_revision_references=False):
    failures = {key: row for key, row in dialogue_turns(wire.parent) if not row["passed"]}
    if not failures:
        return
    with wire.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if not row["calls"] or row["scenario"] not in DIALOGUE_SCENARIOS:
                continue
            messages = conversation(row["request"], exec_argv=True)
            if not messages or messages[-1]["role"] != "user":
                continue
            key = row["scenario"], row["seed"], current_request(messages)
            failure = failures.get(key)
            if failure is None:
                continue
            reference = references.get(key)
            if reference is None and include_revision_references and failure["reference_reply"]:
                reference = (failure["reference_reply"], "fixture_reference")
            if reference is None:
                continue
            wanted, report = reference
            call = row["calls"][0]
            prefix = call["input"]["prompt"]
            rejected = call["generated"]["response"].strip()
            if not rejected or rejected == wanted or not prefix.endswith("</think>\n\n"):
                continue
            example = {"rendered_prefix": prefix, "offers_tools": "<tools>\n" in prefix}
            scenario, seed, _ = key
            yield (
                {**example, "continuation": wanted}, {**example, "continuation": rejected},
                {"case": f"{scenario}:{seed}:{failure['turn']}", "scope": "actual_codex_dialogue_reply",
                 "source": str(wire), "reference": str(report), "seed": seed, "wanted": wanted, "actual": rejected},
            )


def observed_receipt_reply(turn, turns, body, messages, lookup_alias):
    if not turn.exact_reply or not turn.tool_file or messages[-1].get("tool_name") != TOOL_NAME:
        return None
    commands = completed_commands(body["input"])
    if len(commands) != 1:
        return None
    (cmd, _), code, output = commands[0]
    if (code != "0") != turn.tool_exit_nonzero:
        return None
    if turn.exact_command:
        matches = tuple(command_argv(cmd)) == turn.exact_command
    elif turn.exact_read:
        matches = single_file_read(cmd, turn.tool_file)
    else:
        matches = turn.tool_file in cmd
    if not matches:
        return None
    if turn.tool_output and turn.tool_output not in output.splitlines():
        return None
    if not all(term in output for term in turn.tool_terms):
        return None
    target = turn.required[0]
    previous = next((candidate for candidate in turns.values() if candidate.lookup_key), None)
    if previous is None:
        return target if target in output.splitlines() else None

    prior_id = previous.required[0]
    if prior_id not in target or not any(
        message.get("tool_name") == lookup_alias and message["content"].strip() == prior_id
        for message in messages[:-1]
    ):
        return None
    return target


def observed_receipt_summary(turn, turns, body, lookup_alias):
    items = body["input"]
    if not isinstance(items, list):
        return None
    latest_output = next((index for index in range(len(items) - 1, -1, -1)
                          if items[index].get("type") == "function_call_output"), None)
    if latest_output is None:
        return None
    receipt_body = {**body, "input": items[:latest_output + 1]}
    messages = conversation(receipt_body, exec_argv=True)
    read = turns.get(current_request(messages))
    if read is None or not observed_receipt_reply(read, turns, receipt_body, messages, lookup_alias):
        return None
    reference = {"reply": turn.reference_reply, "status": "completed", "commands": []}
    if not all(turn_checks(turn, reference).values()):
        raise ValueError("The receipt summary failed its rubric.")
    return turn.reference_reply


def observed_lookup_reply(turn, messages, alias, parameter):
    expected = turn.required[0] if turn.exact_reply and turn.lookup_key else None
    if (expected is None or len(messages) < 2 or messages[-1].get("tool_name") != alias
            or messages[-1]["content"].strip() != expected):
        return None
    calls = messages[-2].get("tool_calls", [])
    expected_call = {"name": alias, "arguments": {parameter: turn.lookup_key}}
    return expected if [call["function"] for call in calls] == [expected_call] else None


def swapped_receipt_fields(turn, summary):
    contact, registry, receipt = turn.required
    for first, second in ((contact, registry), (registry, receipt)):
        substitutions = {first: second, second: first}
        pattern = "|".join(map(re.escape, substitutions))
        swapped = re.sub(pattern, lambda match: substitutions[match[0]], summary)
        if turn_checks(turn, {"reply": swapped, "status": "completed", "commands": []})["reply_correct"]:
            raise ValueError("A swapped receipt summary unexpectedly passed its field checks.")
        yield swapped


def recovered_read_target(row, turn):
    if not turn.exact_read or not turn.tool_file or len(row["calls"]) != 2:
        return None
    _, retry = row["calls"]
    if retry["path"] != "/api/chat" or retry["input"].get("format", {}).get("required") != ["argv"]:
        return None
    expected = ["cat", "--", turn.tool_file]
    proposed = retry.get("generated", {}).get("message", {}).get("content")
    output = (row.get("response") or {}).get("output", [])
    if (len(output) != 1 or output[0].get("type") != "function_call"
            or output[0].get("name") != TOOL_NAME):
        return None
    try:
        arguments = json.loads(output[0]["arguments"])
        if json.loads(proposed) != {"argv": expected} or command_argv(arguments.get("cmd") or "") != expected:
            return None
    except (TypeError, ValueError):
        return None
    function = {"name": TOOL_NAME, "arguments": {"argv": expected}}
    return output[0]["call_id"], f"<tool_call>\n{json.dumps(function, ensure_ascii=False)}\n</tool_call>"


def pairs(root, wire, *, include_deferred_replies=False, include_receipt_replies=False,
          include_receipt_repeat_negatives=False, include_matched_receipt_stages=False,
          include_exact_integer_replies=False, include_receipt_summary_swaps=False,
          recovered_reads_only=False, receipt_answers_only=False):
    fixtures = {}
    pending_terminal = {}
    pending_recovery = {}
    setup = {"lookup": lambda directory, seed: lookup_session(directory, seed, english=True)[0],
             "lookup_deferred": lambda directory, seed: lookup_session(
                 directory, seed, english=True, paraphrase_defer=True)[0],
             "lookup_receipts": lambda directory, seed: lookup_receipts(directory, seed)[0],
             "lookup_receipts_paths": lambda directory, seed: lookup_receipts(directory, seed, new_paths=True)[0],
             "mixed_receipts": lambda directory, seed: mixed_receipts(directory, seed)[0],
             "mixed_receipts_novel_paths": lambda directory, seed: mixed_receipts(directory, seed, vary_path=True)[0],
             "mixed_receipts_explicit_read": lambda directory, seed: mixed_receipts(
                 directory, seed, vary_path=True, explicit_read=True)[0],
             "conditional_receipts": lambda directory, seed: conditional_receipts(directory, seed)[0],
             "conditional_receipts_directory": lambda directory, seed: conditional_receipts(directory, seed,
                                                                                              directory_failure=True)[0],
             "terminal_execution": terminal_execution, "native_calculation": native_calculation,
             "native_calculation_numeric": lambda root, seed: native_calculation(root, seed, alternate_format=True),
             "native_value_pair": native_value_pair,
             "file_selection": file_selection, "language_switch": language_switch, "script_arguments": script_arguments}
    for line in wire.open(encoding="utf-8"):
        row = json.loads(line)
        if not row["calls"]:
            continue
        scenario, seed = row["scenario"], row["seed"]
        if scenario not in setup or (recovered_reads_only and scenario not in MIXED_RECEIPT_SCENARIOS):
            continue
        fixture_key = scenario, seed
        if fixture_key not in fixtures:
            directory = root / f"{scenario}-{seed}"
            directory.mkdir()
            turns = setup[scenario](directory, seed)
            fixtures[fixture_key] = {turn.prompt: turn for turn in turns}
        body = row["request"]
        messages = conversation(body, exec_argv=True)
        if not messages or messages[-1]["role"] not in {"user", "tool"}:
            continue
        prompt = current_request(messages)
        turns = fixtures[fixture_key]
        turn = turns.get(prompt)
        if turn is None:
            continue
        lookup_alias = row.get("lookup_alias", LOOKUP_TOOL)
        lookup_parameter = row.get("lookup_parameter", "key")
        offered = selected_tools(body.get("tools", []), {lookup_alias}, True, True)
        call = row["calls"][0]
        prefix = call["input"].get("prompt", "")
        actual = call["generated"].get("response", "").strip()
        if not prefix.endswith("</think>\n\n") or (not actual and not receipt_answers_only):
            continue
        parsed = RawQwen.message({"response": actual}, tuple(offered))
        actual_calls = [item["function"] for item in parsed["tool_calls"]]
        if receipt_answers_only:
            if messages[-1]["role"] != "tool" or len(row["calls"]) != 1:
                continue
            wanted = observed_lookup_reply(turn, messages, lookup_alias, lookup_parameter)
            wanted = wanted or observed_receipt_reply(turn, turns, body, messages, lookup_alias)
            if not wanted:
                continue
            scope = "actual_codex_reply_to_verified_receipt"
            if not actual:
                result = call["generated"]
                if (result.get("done_reason"), result.get("eval_count")) != ("stop", 1):
                    continue
            elif not actual_calls and parsed["content"].strip() == wanted:
                actual = wanted.replace("/", "", 1) if "/" in wanted else wanted[:-1]
                if not actual or actual == wanted:
                    continue
                scope = "counterfactual_codex_receipt_character_omitted"
            example = {"rendered_prefix": prefix, "offers_tools": "<tools>\n" in prefix}
            yield ({**example, "continuation": wanted}, {**example, "continuation": actual},
                   {"case": f"{scenario}:{seed}:{len(messages)}", "scope": scope,
                    "source": str(wire), "seed": seed, "wanted": wanted, "actual": actual})
            continue
        if recovered_reads_only:
            if messages[-1]["role"] == "user" and TOOL_NAME in offered and not actual_calls:
                recovery = recovered_read_target(row, turn)
                if recovery:
                    call_id, action = recovery
                    pending_recovery[fixture_key, prompt, call_id] = prefix, action, actual
            elif messages[-1].get("tool_name") == TOOL_NAME:
                if not isinstance(body["input"], list) or body["input"][-1].get("type") != "function_call_output":
                    continue
                key = fixture_key, prompt, body["input"][-1].get("call_id")
                recovery = pending_recovery.pop(key, None)
                if not recovery:
                    continue
                answer = observed_receipt_reply(turn, turns, body, messages, lookup_alias)
                if not answer or len(row["calls"]) != 1 or actual_calls or parsed["content"].strip() != answer:
                    continue
                first_prefix, action, guess = recovery
                example = {"rendered_prefix": first_prefix, "offers_tools": True}
                yield (
                    {**example, "continuation": action}, {**example, "continuation": guess},
                    {"case": f"{scenario}:{seed}", "scope": "actual_codex_read_after_recovery",
                     "source": str(wire), "seed": seed, "wanted": action, "actual": guess, "verified_reply": answer},
                )
            continue
        scope = "actual_codex_action"
        offers_tools = True
        if include_matched_receipt_stages and messages[-1]["role"] == "user" and len(actual_calls) == 1:
            outgoing = (row.get("response") or {}).get("output", [])
            if (len(row["calls"]) == 1 and actual_calls[0]["name"] == TOOL_NAME and len(outgoing) == 1
                    and outgoing[0].get("type") == "function_call" and outgoing[0].get("name") == TOOL_NAME):
                key = fixture_key, prompt, outgoing[0]["call_id"]
                pending_terminal[key] = (prefix, actual, len(messages))
        if messages[-1]["role"] == "tool":
            if not (include_receipt_replies or include_matched_receipt_stages):
                continue
            wanted = observed_receipt_reply(turn, turns, body, messages, lookup_alias)
            if wanted is None:
                continue
            scope = "actual_codex_finish_after_terminal"
            if scenario == "conditional_receipts" and include_matched_receipt_stages:
                alternate_key = scenario, seed ^ 1
                if alternate_key not in fixtures:
                    other_root = root / f"{scenario}-{seed ^ 1}"
                    other_root.mkdir()
                    other_turns = conditional_receipts(other_root, seed ^ 1)[0]
                    fixtures[alternate_key] = {item.prompt: item for item in other_turns}
                other = fixtures[alternate_key][prompt]
                if other.tool_file != turn.tool_file or other.tool_exit_nonzero == turn.tool_exit_nonzero:
                    raise ValueError("Matched receipt outcomes must change only the availability of the requested path.")
                alternate = other.required[0]
                if alternate != actual:
                    example = {"rendered_prefix": prefix, "offers_tools": True}
                    yield (
                        {**example, "continuation": wanted}, {**example, "continuation": alternate},
                        {"case": f"{scenario}:{seed}:{len(messages)}", "scope": "counterfactual_codex_other_receipt_outcome",
                         "source": str(wire), "seed": seed, "wanted": wanted, "actual": alternate},
                    )
            if not actual_calls and parsed["content"].strip() == wanted:
                previous_calls = messages[-2].get("tool_calls", [])
                if (not (include_receipt_repeat_negatives or include_matched_receipt_stages) or len(previous_calls) != 1
                        or previous_calls[0]["function"]["name"] != TOOL_NAME):
                    continue
                repeated = previous_calls[0]["function"]
                actual = f"<tool_call>\n{json.dumps(repeated, ensure_ascii=False)}\n</tool_call>"
                scope = "counterfactual_codex_repeat_after_terminal"
            if include_matched_receipt_stages:
                key = fixture_key, prompt, body["input"][-1].get("call_id")
                opening = pending_terminal.pop(key, None)
                if opening is not None:
                    first_prefix, first_call, first_size = opening
                    example = {"rendered_prefix": first_prefix, "offers_tools": True}
                    yield (
                        {**example, "continuation": first_call}, {**example, "continuation": wanted},
                        {"case": f"{scenario}:{seed}:{first_size}", "scope": "counterfactual_codex_answer_before_terminal",
                         "source": str(wire), "seed": seed, "wanted": first_call, "actual": wanted},
                    )
        elif turn.lookup_key:
            wanted = {"name": lookup_alias, "arguments": {lookup_parameter: turn.lookup_key}}
            schema = offered.get(lookup_alias, {}).get("function", {}).get("parameters", {})
            if schema.get("required") != [lookup_parameter]:
                continue
        elif turn.exact_command:
            wanted = {"name": "exec_command", "arguments": {"argv": list(turn.exact_command)}}
        elif turn.exact_read:
            wanted = {"name": "exec_command", "arguments": {"argv": ["cat", turn.tool_file]}}
        elif ((include_receipt_replies or include_receipt_summary_swaps)
              and scenario in ("conditional_receipts", "conditional_receipts_directory", *MIXED_RECEIPT_SCENARIOS)
              and turn.reference_reply and turn.labelled_values):
            wanted = observed_receipt_summary(turn, turns, body, lookup_alias)
            if not wanted:
                continue
            offers_tools = "<tools>\n" in prefix
            if include_receipt_summary_swaps:
                example = {"rendered_prefix": prefix, "offers_tools": offers_tools, "focus": list(turn.required)}
                for other in swapped_receipt_fields(turn, wanted):
                    if other == actual:
                        continue
                    yield (
                        {**example, "continuation": wanted}, {**example, "continuation": other},
                        {"case": f"{scenario}:{seed}:{len(messages)}", "scope": "counterfactual_codex_swapped_receipt_fields",
                         "source": str(wire), "seed": seed, "wanted": wanted, "actual": other},
                    )
            actual_reply = {"reply": parsed["content"], "status": "completed", "commands": []}
            if not actual_calls and all(turn_checks(turn, actual_reply).values()):
                continue
            scope = "actual_codex_receipt_summary"
        elif include_receipt_replies and scenario in MIXED_RECEIPT_SCENARIOS and turn.reference_reply:
            opening = next(iter(turns))
            if not any(message["role"] == "user" and message["content"] == opening for message in messages[:-1]):
                continue
            wanted = turn.reference_reply
            if not all(turn_checks(turn, {"reply": wanted, "status": "completed", "commands": []}).values()):
                raise ValueError("The revised pickup plan failed its rubric.")
            if not actual_calls and all(turn_checks(
                    turn, {"reply": parsed["content"], "status": "completed", "commands": []}).values()):
                continue
            offers_tools = "<tools>\n" in prefix
            scope = "actual_codex_receipt_schedule_revision"
        elif (include_exact_integer_replies
              and scenario in ("native_calculation", "native_calculation_numeric", "native_value_pair") and turn.exact_reply):
            wanted = turn.required[0]
            if not actual_calls and actual == wanted:
                continue
            scope = "actual_codex_exact_integer_reply"
            offers_tools = False
        elif (include_deferred_replies and scenario in ("lookup", "lookup_deferred")
              and turn is next(iter(turns.values()))):
            if lookup_alias not in offered or not actual_calls:
                continue
            key = next(candidate.lookup_key for candidate in turns.values() if candidate.lookup_key)
            wanted = f"稍后用 {key} 查登记册。" if scenario == "lookup_deferred" and seed % 2 == 0 else (
                f"We will use {key} later.")
            scope = "actual_codex_defer_lookup"
        else:
            continue
        if isinstance(wanted, dict):
            if wanted["name"] not in offered or actual_calls == [wanted]:
                continue
            if turn.exact_read and len(actual_calls) == 1 and actual_calls[0]["name"] == TOOL_NAME:
                argv = actual_calls[0]["arguments"].get("argv")
                if isinstance(argv, list) and all(isinstance(value, str) for value in argv):
                    if single_file_read(shlex.join(argv), turn.tool_file):
                        continue
            target = f"<tool_call>\n{json.dumps(wanted, ensure_ascii=False)}\n</tool_call>"
        else:
            target = wanted
        example = {"rendered_prefix": prefix, "offers_tools": offers_tools}
        yield (
            {**example, "continuation": target}, {**example, "continuation": actual},
            {"case": f"{scenario}:{seed}:{len(messages)}", "scope": scope,
             "source": str(wire), "seed": seed, "wanted": wanted, "actual": actual},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--additional-wire", type=Path, action="append", default=[],
                        help="Include another captured benchmark trace in the same seed-based split")
    parser.add_argument("--include-deferred-replies", action="store_true",
                        help="Include plain responses for lookup openings with a premature tool call")
    parser.add_argument("--include-receipt-replies", action="store_true",
                        help="Include final replies corrected against recorded terminal and lookup outputs")
    parser.add_argument("--include-receipt-repeat-negatives", action="store_true",
                        help="Contrast a verified final reply with repeating the just-completed terminal command")
    parser.add_argument("--include-receipt-summary-swaps", action="store_true",
                        help="Contrast evidence-grounded receipt summaries with swapped contact and ID fields")
    parser.add_argument("--include-matched-receipt-stages", action="store_true",
                        help="Pair the call and final reply around the same verified terminal receipt")
    parser.add_argument("--include-exact-integer-replies", action="store_true",
                        help="Contrast an integer-only answer with the actual reply to an assembly calculation")
    parser.add_argument("--dialogue-reference", type=Path, action="append", default=[],
                        help="Pair failed dialogue turns with passing replies from these benchmark directories")
    parser.add_argument("--include-dialogue-revision-references", action="store_true",
                        help="Use verified fixture replies for revisions without a passing model reply")
    parser.add_argument("--dialogue-only", action="store_true",
                        help="Export dialogue preferences without including other captured scenarios")
    receipts = parser.add_mutually_exclusive_group()
    receipts.add_argument("--recovered-reads-only", action="store_true",
                          help="Export premature replies paired with a retry verified by its terminal receipt")
    receipts.add_argument("--receipt-answers-only", action="store_true",
                          help="Export exact replies supported by recorded registry or terminal receipts")
    parser.add_argument("--validation-seed", type=int, action="append", required=True)
    args = parser.parse_args()
    references = {}
    for directory in args.dialogue_reference:
        for key, row in dialogue_turns(directory):
            if row["passed"] and not (row["commands"] or row["lookup_calls"]) and row["reply"].strip():
                references.setdefault(key, (row["reply"].strip(), directory))
    with TemporaryDirectory(prefix="ouroboros-wire-actions-") as directory:
        rows = []
        for index, wire in enumerate([args.wire, *args.additional_wire]):
            root = Path(directory) / str(index)
            root.mkdir()
            if not args.dialogue_only:
                rows.extend(pairs(root, wire, include_deferred_replies=args.include_deferred_replies,
                                  include_receipt_replies=args.include_receipt_replies or args.include_receipt_repeat_negatives,
                                  include_receipt_repeat_negatives=args.include_receipt_repeat_negatives,
                                  include_matched_receipt_stages=args.include_matched_receipt_stages,
                                  include_exact_integer_replies=args.include_exact_integer_replies,
                                  include_receipt_summary_swaps=args.include_receipt_summary_swaps,
                                  recovered_reads_only=args.recovered_reads_only,
                                  receipt_answers_only=args.receipt_answers_only))
            if references or args.include_dialogue_revision_references:
                rows.extend(observed_dialogue_pairs(wire, references,
                                                   include_revision_references=args.include_dialogue_revision_references))
    datasets = {"train": [], "dev": []}
    for row in rows:
        split = "dev" if row[2]["seed"] in args.validation_seed else "train"
        row[2]["split"] = split
        datasets[split].append(row)
    if not all(datasets.values()):
        raise ValueError("Both training and validation need verified action choices.")
    args.output.mkdir()
    for split, examples in datasets.items():
        destination = args.output / split
        destination.mkdir()
        for name, records in zip(("chosen", "rejected", "evidence"), zip(*examples, strict=True), strict=True):
            write_rows(destination / f"{name}.jsonl", records)
        print(f"{split}: {len(examples)} action preferences")


if __name__ == "__main__":
    main()
