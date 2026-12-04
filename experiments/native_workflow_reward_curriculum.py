"""Capture verified demonstrations disjoint from native policy rollout fixtures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_workflow_curriculum import transcript
from benchmark_repair_stages import direct_patch_cases
from counterfactual_edit_curriculum import patch_line
from local_agent_cases import TOOL_ARGV_ONLY, write_rows
from repair_episode_rewards import CHECK, RepairEpisode, workflow_prompt


def demonstrations(cases, excluded, failure_details=False):
    rollout_groups = {group for group, _, _ in direct_patch_cases(excluded)}
    for group, case, source in direct_patch_cases(cases):
        if group in rollout_groups:
            continue
        with TemporaryDirectory(prefix="ouroboros-native-reward-reference-") as directory:
            world = RepairEpisode(Path(directory), case, source, failure_details=failure_details)
            line = patch_line(case, source)
            commands = (CHECK, ["nl", "-ba", "--", world.relative],
                        ["sed", "-i", f"{line}c\\{case.reference}", world.relative], CHECK)
            observations = [(command, world.command(command)) for command in commands]
            world.final = observations[-1][1].strip()
            result = world.result()
            if not result["reported_marker"] or not result["read_after_failure"]:
                raise ValueError(f"The reference workflow did not repair {group}.")
            if failure_details and "Visible case:" not in observations[0][1]:
                raise ValueError(f"The reference workflow did not report a visible mismatch for {group}.")
            yield {**transcript(workflow_prompt(world), observations, world.final), "tools": [TOOL_ARGV_ONLY],
                   "group": group, "family": case.name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("excluded", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--failure-details", action="store_true", help="Include the measured visible failure in each trace")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new dataset path.")
    rows = list(demonstrations(args.cases, args.excluded, args.failure_details))
    if not rows:
        parser.error("Provide training cases outside the rollout set.")
    write_rows(args.output, rows)
    print(f"Verified {len(rows)} complete workflows before and after independent native tests.")


if __name__ == "__main__":
    main()
