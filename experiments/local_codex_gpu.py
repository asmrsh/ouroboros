"""Serve local checkpoints or launch an isolated Codex client."""

import json
import os
import re
from select import select
import signal
import socket
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryFile
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent.parent
MODEL = "ouroboros-0.4.0"
CONTEXT = 16384
INSTRUCTIONS = ROOT / "experiments/local_agent_instructions.md"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = os.environ.get("OUROBOROS_8B_MODEL", "ouroboros-agent:8b-receipt-preference-v1")
OLLAMA_CONTEXT = 4096
OLLAMA_INSTRUCTIONS = ROOT / "experiments/local_agent_instructions_8b.md"
NATIVE_WEIGHTS = ROOT / "build/native-transformer-17b-code-execution-16k-v1/model.asmbin"


def prepend_path(env, key, path):
    env[key] = os.pathsep.join(filter(None, (str(path), env.get(key))))


def ollama_request(base_url, path, data=None, *, timeout=30):
    body = json.dumps(data).encode() if data is not None else None
    request = Request(base_url + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def ollama_gpu_model(base_url, model, context):
    existing = ollama_request(base_url, "/api/ps")
    already_loaded = any(item["name"] == model for item in existing["models"])
    try:
        ollama_request(base_url, "/api/generate", {
            "model": model, "prompt": "Hi", "raw": True, "stream": False, "keep_alive": "90s",
            "options": {"num_ctx": context, "num_predict": 1, "num_thread": 2},
        }, timeout=90)
        active = ollama_request(base_url, "/api/ps")
        placement = next((item for item in active["models"] if item["name"] == model), None)
        if placement is None or not 0 < placement["size"] <= placement["size_vram"]:
            raise RuntimeError(f"{model} did not fit entirely on the GPU.")
        yield placement
    finally:
        if not already_loaded:
            try:
                ollama_request(base_url, "/api/generate", {"model": model, "stream": False, "keep_alive": 0})
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    models = ollama_request(base_url, "/api/ps")["models"]
                    if all(item["name"] != model for item in models):
                        break
                    time.sleep(0.2)
            except OSError as error:
                print(f"Could not unload {model}: {error}", file=sys.stderr)


def serve(port, args):
    env = os.environ.copy()
    build = ROOT / "build"
    checkpoint = env.get("OUROBOROS_CHECKPOINT", str(build / "code-agent-17b-code-execution-v1/merged"))
    compat = build / "local-agent-compat"
    cuda = build / "cuda-arch-pretrain-env/usr/lib"
    if compat.is_dir():
        prepend_path(env, "PYTHONPATH", compat)
    if cuda.is_dir():
        prepend_path(env, "LD_LIBRARY_PATH", cuda)
        python_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        prepend_path(env, "PYTHONPATH", cuda / python_version / "site-packages")
    print("Loading checkpoint onto CUDA. Wait for the gateway URL before opening Codex.", flush=True)
    os.execve(sys.executable, [
        sys.executable, "-B", str(ROOT / "experiments/local_responses_gateway.py"),
        "--port", port, "--hf-model-path", checkpoint, "--hf-device", "cuda",
        "--qwen-template", checkpoint, "--raw-model", MODEL, "--multi-step-model", MODEL,
        "--nonthinking-tool-model", MODEL, "--advertise-model", MODEL, "--exec-argv-only",
        "--stop-repeated-exec",
        "--context", str(CONTEXT), "--output-tokens", "160", *args,
    ], env)


@contextmanager
def gateway_8b(port, args, *, stdout=None, stderr=None):
    env = os.environ.copy()
    build = ROOT / "build"
    compat = build / "local-agent-compat"
    if compat.is_dir():
        prepend_path(env, "PYTHONPATH", compat)

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, terminate)
    print(f"Loading {OLLAMA_MODEL} onto the GPU.", flush=True)
    try:
        with ollama_gpu_model(OLLAMA_URL, OLLAMA_MODEL, OLLAMA_CONTEXT):
            process = subprocess.Popen([
                sys.executable, "-B", str(ROOT / "experiments/local_responses_gateway.py"),
                "--port", port, "--ollama-url", OLLAMA_URL,
                "--qwen-template", str(build / "qwen3-1.7b-train-base"),
                "--raw-model", OLLAMA_MODEL, "--multi-step-model", OLLAMA_MODEL,
                "--nonthinking-tool-model", OLLAMA_MODEL, "--advertise-model", OLLAMA_MODEL,
                "--exec-argv-only", "--stop-repeated-exec", "--stop-repeated-tool", "--repair-split-read-argv",
                "--recover-model-missed-read", "--ollama-receipt-references",
                "--threads", "2",
                "--context", str(OLLAMA_CONTEXT), "--output-tokens", "160", *args,
            ], env=env, start_new_session=True, stdout=stdout, stderr=stderr)
            try:
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if process.stdout is not None:
                    process.stdout.close()
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


def serve_8b(port, args):
    try:
        with gateway_8b(port, args) as process:
            return process.wait()
    except KeyboardInterrupt:
        return 130


def skill_config(command, env, cwd):
    requests = [
        {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "ouroboros", "version": "0.4.0"}}},
        {"method": "initialized"},
        {"id": 2, "method": "skills/list", "params": {"cwds": [str(cwd)]}},
    ]
    with subprocess.Popen([*command, "app-server"], env=env, cwd=cwd, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as server:
        try:
            for request in requests:
                server.stdin.write(json.dumps(request) + "\n")
                server.stdin.flush()
                if request.get("id") == 1:
                    json.loads(server.stdout.readline())
            for line in server.stdout:
                response = json.loads(line)
                if response.get("id") == 2:
                    entries = response["result"]["data"]
                    paths = {skill["path"] for entry in entries for skill in entry["skills"] if skill["enabled"]}
                    return "skills.config=[" + ",".join(
                        f"{{path={json.dumps(path)},enabled=false}}" for path in sorted(paths)
                    ) + "]"
            raise RuntimeError("Codex did not return its skill list.")
        finally:
            server.terminate()


def codex_client(base_url, cwd, state, instructions=INSTRUCTIONS):
    env = os.environ.copy()
    state.mkdir(parents=True, exist_ok=True)
    env["CODEX_HOME"] = str(state)
    codex = env.get("OUROBOROS_CODEX_BIN", "codex")
    project = json.dumps(str(cwd))
    command = [
        codex, "--disable", "apps", "--disable", "plugins", "--disable", "goals",
        "--disable", "multi_agent", "--disable", "memories", "--disable", "unified_exec",
        "--enable", "skip_host_skill_discovery",
        "-c", "suppress_unstable_features_warning=true", "-c", 'web_search="disabled"',
        "-c", "project_doc_max_bytes=0", "-c", 'developer_instructions=""',
        "-c", "tool_output_token_limit=2048",
        "-c", f'projects={{{project}={{trust_level="untrusted"}}}}',
    ]
    skills = skill_config(command, env, cwd)
    return [
        *command, "-c", skills, "-c", 'model_provider="ouroboros"',
        "-c", 'model_providers.ouroboros.name="Local Ouroboros"',
        "-c", f"model_providers.ouroboros.base_url={json.dumps(base_url)}",
        "-c", f"model_instructions_file={json.dumps(str(instructions))}",
    ], env


def chat_command(port, args, model=MODEL, context=CONTEXT, instructions=INSTRUCTIONS, *,
                 sandbox="read-only", catalog=None):
    command, env = codex_client(f"http://127.0.0.1:{port}/v1", Path.cwd(),
                                ROOT / "build/local-codex-client", instructions)
    if catalog is not None:
        command.extend(("-c", f"model_catalog_json={json.dumps(str(catalog))}"))
    return [
        *command, "--sandbox", sandbox, "--ask-for-approval", "never",
        "-m", model, "-c", f"model_context_window={context}", *args,
    ], env


def chat(port, args, model=MODEL, context=CONTEXT, instructions=INSTRUCTIONS):
    command, env = chat_command(port, args, model, context, instructions)
    os.execvpe(command[0], command, env)


def run_8b(port, args):
    with TemporaryFile() as server_log:
        try:
            with gateway_8b(port, (), stdout=subprocess.PIPE, stderr=server_log) as server:
                readable, _, _ = select([server.stdout], [], [], 25)
                ready = server.stdout.readline() if readable else b""
                address = re.fullmatch(rb"Local Responses proxy on http://127\.0\.0\.1:(\d+)/v1\n", ready)
                if address is None or server.poll() is not None:
                    raise RuntimeError("The local Responses gateway did not start within 25 seconds.")
                command, env = chat_command(address[1].decode(), args, OLLAMA_MODEL,
                                            OLLAMA_CONTEXT, OLLAMA_INSTRUCTIONS)
                return subprocess.run(command, env=env).returncode
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError) as error:
            print(error, file=sys.stderr)
            end = server_log.seek(0, os.SEEK_END)
            server_log.seek(max(0, end - 4096))
            if detail := server_log.read().decode(errors="replace").strip():
                print(detail, file=sys.stderr)
            return 1


def run_native(port, args):
    workspace_write = args[:1] == ["--workspace-write"]
    if workspace_write:
        args = args[1:]
    binary = ROOT / "build/ouroboros-transformer"
    weights = Path(os.environ.get("OUROBOROS_NATIVE_WEIGHTS", str(NATIVE_WEIGHTS))).resolve()
    try:
        threads = int(os.environ.get("OUROBOROS_NATIVE_THREADS", "4"))
        port_number = int(port)
        if not 1 <= threads <= 64 or not 0 <= port_number <= 65535:
            raise ValueError("Expected 1 to 64 native threads and a port from 0 to 65535.")
        if not binary.is_file() or not weights.is_file():
            raise FileNotFoundError(f"Native launch requires the binary {binary} and weights {weights}.")
        if port_number == 0:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port_number = listener.getsockname()[1]
        port = str(port_number)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, terminate)
    with TemporaryFile() as server_log:
        try:
            with subprocess.Popen([
                str(binary), "--serve-only", "--serve", port, "--transformer-threads", str(threads),
                "--transformer-weights", str(weights),
            ], stdout=subprocess.PIPE, stderr=server_log, start_new_session=True) as server:
                try:
                    readable, _, _ = select([server.stdout], [], [], 25)
                    ready = server.stdout.readline() if readable else b""
                    expected = f"[http] Native OpenResponses on http://127.0.0.1:{port} (POST /v1/responses)\n"
                    if ready != expected.encode() or server.poll() is not None:
                        detail = ready.decode(errors="replace").strip()
                        raise RuntimeError(detail or "The native OpenResponses service did not start within 25 seconds.")
                    print(f"Native OpenResponses running on CPU at http://127.0.0.1:{port}/v1", flush=True)
                    with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as response:
                        metadata = json.load(response)
                    context = next((entry.get("context_window") for entry in metadata.get("models", [])
                                    if entry.get("slug") == MODEL), None)
                    if type(context) is not int or context < 1:
                        raise RuntimeError("The native service did not advertise a valid model context window.")
                    if workspace_write:
                        with NamedTemporaryFile(mode="w", suffix=".json", dir=binary.parent) as catalog:
                            json.dump(metadata, catalog)
                            catalog.flush()
                            command, env = chat_command(port, args, context=context, instructions=OLLAMA_INSTRUCTIONS,
                                                        sandbox="workspace-write", catalog=catalog.name)
                            return subprocess.run(command, env=env).returncode
                    command, env = chat_command(port, args, context=context, instructions=OLLAMA_INSTRUCTIONS)
                    return subprocess.run(command, env=env).returncode
                finally:
                    if server.poll() is None:
                        server.terminate()
                        try:
                            server.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            server.kill()
                            server.wait()
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError) as error:
            print(error, file=sys.stderr)
            end = server_log.seek(0, os.SEEK_END)
            server_log.seek(max(0, end - 4096))
            if detail := server_log.read().decode(errors="replace").strip():
                print(detail, file=sys.stderr)
            return 1
        finally:
            signal.signal(signal.SIGTERM, previous_handler)


if __name__ == "__main__":
    args = sys.argv[1:]
    use_8b = args[:1] == ["--8b"]
    if args[:2] == ["--native", "run"]:
        sys.exit(run_native(os.environ.get("OUROBOROS_CODEX_PORT", "0"), args[2:]))
    if use_8b:
        args = args[1:]
    if not args or args[0] not in ({"serve", "chat", "run"} if use_8b else {"serve", "chat"}):
        sys.exit(f"Usage: {sys.argv[0]} [--8b] {{serve|chat}} [options] or "
                 f"{sys.argv[0]} {{--8b|--native}} run [Codex options]")
    default_port = "0" if args[0] == "run" else "11848" if use_8b else "11846"
    port = str(int(os.environ.get("OUROBOROS_CODEX_PORT", default_port)))
    if args[0] == "run":
        sys.exit(run_8b(port, args[1:]))
    if args[0] == "serve":
        sys.exit((serve_8b if use_8b else serve)(port, args[1:]))
    if use_8b:
        chat(port, args[1:], OLLAMA_MODEL, OLLAMA_CONTEXT, OLLAMA_INSTRUCTIONS)
    else:
        chat(port, args[1:])
