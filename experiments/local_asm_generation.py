"""Run the assembly decoder behind the experimental Responses gateway."""

import struct
import subprocess
from threading import Lock


class LocalASM:
    def __init__(self, name, model_dir, tokenizer, threads):
        self.name = name
        self.engine = model_dir.resolve() / "asm-llm"
        self.weights = model_dir.resolve() / "model.asmbin"
        self.tokenizer = tokenizer
        self.threads = threads
        self.lock = Lock()
        with self.weights.open("rb") as handle:
            header = handle.read(56)
        if len(header) != 56 or header[:8] != b"ASML\x02\0\0\0":
            raise ValueError("The assembly backend requires ASML v2 weights.")
        self.vocab = struct.unpack_from("<I", header, 32)[0]
        self.context = struct.unpack_from("<I", header, 36)[0]
        eos = struct.unpack_from("<II", header, 48)
        markers = ("<|im_end|>", "<|endoftext|>")
        if self.vocab < len(tokenizer) or eos != tuple(tokenizer.convert_tokens_to_ids(list(markers))):
            raise ValueError("The tokenizer does not match the assembly model header.")

    def context_limit(self, requested):
        return min(requested, self.context, 8192)

    def request(self, path, data):
        if path != "/api/generate" or data["model"] != self.name or not data.get("raw") or data.get("stream"):
            raise ValueError("Assembly inference accepts only raw generation for its configured model.")
        options = data["options"]
        if options["temperature"] != 0:
            raise ValueError("Assembly inference expects greedy generation.")
        prompt = self.tokenizer.encode(data["prompt"], add_special_tokens=False)
        context = self.context_limit(options["num_ctx"])
        budget = min(options["num_predict"], context - len(prompt))
        if not prompt or budget < 1 or max(prompt) >= self.vocab:
            raise ValueError(f"The {len(prompt)}-token prompt cannot be used in a {context}-token model window.")
        command = [str(self.engine), "-m", str(self.weights), "--raw", "--print-tokens",
                   "--tokens", ",".join(map(str, prompt)), "-t", str(self.threads),
                   "-n", str(budget), "-c", str(context)]
        try:
            with self.lock:
                result = subprocess.run(command, capture_output=True, timeout=120, check=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"Assembly decoder failed: {error}") from error
        for line in result.stderr.splitlines():
            if line.startswith(b"GEN_TOKENS:"):
                csv = line.split(b":", 1)[1].strip()
                generated = list(map(int, csv.split(b","))) if csv else []
                break
        else:
            raise ValueError("Assembly decoder returned no generated-token trace.")
        answer = self.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return {"response": answer, "prompt_eval_count": len(prompt), "eval_count": len(generated),
                "done_reason": "length" if len(generated) == budget else "stop"}
