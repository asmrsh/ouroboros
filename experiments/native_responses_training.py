"""Render terminal trajectories as the stock Qwen3 native server sees them."""

import json
from pathlib import Path

from tokenizers import Tokenizer


SCHEMA = Path(__file__).resolve().parents[1] / "include/ouroboros/exec-command-schema.txt"
PATCH_SCHEMA = SCHEMA.with_name("apply-patch-schema.txt")


class NativeTrainingPrompt:
    def __init__(self, tokenizer):
        configuration = json.loads(tokenizer.backend_tokenizer.to_str())
        configuration["added_tokens"] = []
        self.raw_tokenizer = Tokenizer.from_str(json.dumps(configuration))
        self.schema = self.raw(SCHEMA.read_text(encoding="utf-8").removesuffix("\n"))
        self.patch_schema = self.raw(PATCH_SCHEMA.read_text(encoding="utf-8").removesuffix("\n"))
        self.start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.nl, = self.raw("\n")
        double_nl, = self.raw("\n\n")
        self.think = [tokenizer.convert_tokens_to_ids("<think>"), double_nl,
                      tokenizer.convert_tokens_to_ids("</think>"), double_nl]
        self.call, self.call_end, self.result, self.result_end = tokenizer.convert_tokens_to_ids(
            ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"])
        self.roles = {"system": 8948, "user": 872, "assistant": 77091}
        if ((self.start, self.end, self.call, self.call_end, self.result, self.result_end)
                != (151644, 151645, 151657, 151658, 151665, 151666)
                or any(self.raw(role) != [token] for role, token in self.roles.items())):
            raise ValueError("Native Responses training requires the stock Qwen3 token IDs.")

    def raw(self, value):
        return self.raw_tokenizer.encode(value, add_special_tokens=False).ids

    def beginning(self, role):
        return [self.start, self.roles[role], self.nl]

    def call_body(self, function):
        expected = {"exec_command": {"argv"}, "apply_patch": {"patch"}}
        if set(function["arguments"]) != expected.get(function["name"]):
            raise ValueError("Expected a native exec_command argv or a free-form apply_patch patch.")
        return [self.call, self.nl, *self.raw(json.dumps(function, ensure_ascii=False)), self.nl, self.call_end]

    def prefix(self, messages, offer_terminal, *, offer_patch=False):
        ids = [*self.beginning("system"), *self.schema, self.end, self.nl] if offer_terminal else []
        if offer_patch:
            ids.extend([*self.beginning("system"), *self.patch_schema, self.end, self.nl])
        for message in messages:
            role = message["role"]
            content = message.get("content", "")
            if role == "tool":
                if message.get("name") != "apply_patch":
                    if content.startswith("[exit code ") and "\n" in content:
                        content = "[command did not succeed]\n" + content.partition("\n")[2]
                    content = content.rstrip("\r\n")
                payload = [self.result, self.nl, *self.raw(content), self.nl, self.result_end]
                role = "user"
            elif message.get("tool_calls"):
                call, = message["tool_calls"]
                payload = [*self.think, *self.call_body(call["function"])]
            elif content:
                role = "system" if role == "developer" else role
                payload = self.raw(content)
            else:
                continue
            ids.extend([*self.beginning(role), *payload, self.end, self.nl])
        return [*ids, *self.beginning("assistant"), *self.think]

    def sample(self, messages, offer_terminal, uses_tools, *, offer_patch=False):
        prompt = self.prefix(messages[:-1], offer_terminal, offer_patch=offer_patch)
        target = messages[-1]
        output = self.continuation(target)
        sample = (prompt + output, [-100] * len(prompt) + output, uses_tools)
        if "rejected" in target:
            rejected = self.continuation(target["rejected"])
            for index, (preferred, alternative) in enumerate(zip(output, rejected)):
                if preferred != alternative:
                    return (*sample, None, (index, preferred, alternative))
            raise ValueError("A rejected continuation must diverge from the reference response.")
        return sample

    def continuation(self, target):
        if target.get("tool_calls"):
            call, = target["tool_calls"]
            output = self.call_body(call["function"])
        else:
            output = self.raw(target.get("content", ""))
        return [*output, self.end]
