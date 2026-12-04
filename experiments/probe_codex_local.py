"""Verify that a local model causes Codex to execute a real read-only command."""

import argparse
from io import StringIO
import json
import os
import secrets
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def codex_binary():
    return os.environ.get("OUROBOROS_CODEX_BIN", "codex")


def codex_version():
    return subprocess.check_output([codex_binary(), "--version"], text=True, timeout=15).strip()


def command_argv(command):
    try:
        argv = shlex.split(command)
        for _ in range(4):
            if len(argv) == 3 and Path(argv[0]).name in {"bash", "zsh"} and argv[1] in ("-c", "-lc"):
                argv = shlex.split(argv[2])
            elif argv[:2] == ["exec", "--"]:
                argv = argv[2:]
            elif argv[:1] == ["rtk"]:
                argv = argv[1:]
            else:
                break
    except ValueError:
        return []
    return argv


def terminal_output(commands):
    return "\n".join(item.get("aggregated_output") or "" for item in commands if item.get("exit_code") == 0)


def tool_environment_error(commands):
    return any(item.get("exit_code") == -1 and "Failed to create unified exec process" in
               (item.get("aggregated_output") or "") for item in commands)


def execute(model, base_url, timeout, root, prompt, sandbox="read-only", instructions=None):
    if instructions is None:
        instructions = Path(__file__).with_name("local_agent_instructions.md")
    instructions = instructions.resolve()
    command = [
        codex_binary(), "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check",
        "--sandbox", sandbox, "--json", "-C", str(root), "--disable", "goals", "--disable", "unified_exec",
        "--disable", "apps", "--disable", "plugins",
        "-m", model, "-c", f"model_instructions_file={json.dumps(str(instructions))}",
        "-c", "project_doc_max_bytes=0",
        "-c", 'model_provider="ouroboros"', "-c", f"model_providers.ouroboros.base_url={json.dumps(base_url)}",
        "-c", 'model_providers.ouroboros.name="Local Ouroboros"', prompt,
    ]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        output, errors = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        output, errors = process.communicate()
        errors += f"\nCodex did not finish within {timeout} seconds.\n"
    items = []
    for line in StringIO(output):
        row = json.loads(line)
        if (row["type"] == "item.completed"
                and row["item"]["type"] in {"command_execution", "file_change", "agent_message", "error"}):
            items.append(row["item"])
        elif row["type"] in {"error", "turn.failed"}:
            items.append(row)
    return process.returncode, items, errors


def run(model, base_url, timeout):
    with TemporaryDirectory(prefix="ouroboros-codex-check-") as directory:
        root = Path(directory)
        marker = "LOCAL-CODEX-PROOF-" + secrets.token_hex(5)
        (root / "verification.txt").write_text(marker + "\n")
        code, items, errors = execute(model, base_url, timeout, root,
                                       "Read verification.txt using the shell. Reply with its exact contents.")
        if code and not items:
            print(errors)
        for item in items:
            print(json.dumps(item, ensure_ascii=False))
        executed = any(item["type"] == "command_execution" and item.get("exit_code") == 0
                       and marker in item.get("aggregated_output", "") for item in items)
        answered = any(item["type"] == "agent_message" and item.get("text", "").strip() == marker for item in items)
        print(f"codex exit={code}, command executed={executed}, answer exact={answered}")
        return code == 0 and executed and answered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:11844/v1")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.model, args.base_url, args.timeout) else 1)


if __name__ == "__main__":
    main()
