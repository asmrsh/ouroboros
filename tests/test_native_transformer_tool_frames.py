"""Exercise native terminal frame normalization without a model checkpoint."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
NASM = shutil.which(os.environ.get("NASM", "nasm"))
HARNESS = r"""
#include <stddef.h>
#include <stdio.h>
#include <string.h>
extern unsigned long ouro_transformer_can_call(const char *, size_t);
extern ptrdiff_t ouro_transformer_tool_args(const char *, size_t, char *, size_t, unsigned long, unsigned long);
extern size_t ouro_transformer_patch_text(const char *, const char *, char *, size_t);
extern void ouro_transformer_reset_failures(void);
extern void ouro_transformer_note_failure(const char *, size_t);
unsigned long ouro_transformer_live;
void ouro_transformer_live_note(void) {}
unsigned long ouro_mind_should_read(void) { return 0; }
int main(int argc, char **argv) {
    char reply[16384];
    if (argc < 3) return 2;
    if (strcmp(argv[1], "--patch-history") == 0) {
        size_t length = ouro_transformer_patch_text(argv[2], argv[2] + strlen(argv[2]), reply, sizeof(reply));
        return fwrite(reply, 1, length, stdout) != length;
    }
    unsigned long tools = ouro_transformer_can_call(argv[1], strlen(argv[1]));
    if (!tools) return 0;
    for (int i = 3; i < argc; ++i) {
        if (*argv[i]) ouro_transformer_note_failure(argv[i], strlen(argv[i]));
        else ouro_transformer_reset_failures();
    }
    ptrdiff_t length = ouro_transformer_tool_args(argv[2], strlen(argv[2]), reply, sizeof(reply), 1, tools);
    if (length < 0) {
        puts(length == -1 ? "blocked" : "malformed");
        return 0;
    }
    return fwrite(reply, 1, (size_t)length, stdout) != (size_t)length;
}
"""


@unittest.skipUnless(NASM and shutil.which("as") and shutil.which("cc"), "requires NASM, as and cc")
class NativeToolFrames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory(prefix="ouroboros-tool-frames-")
        cls.addClassCleanup(temp.cleanup)
        build = Path(temp.name)
        (build / "harness.c").write_text(HARNESS, encoding="utf-8")
        subprocess.run([NASM, "-f", "elf64", "src/transformer_tools.asm", "-o", build / "tools.o"],
                       cwd=ROOT, check=True)
        subprocess.run(["as", "-I", "include", "-I", ".asmr/include", "src/external_tools.s",
                        "-o", build / "external.o"], cwd=ROOT, check=True)
        subprocess.run(["as", "src/openresponses.s", "-o", build / "codec.o"],
                       cwd=ROOT / "include/openresponses", check=True)
        cls.binary = build / "harness"
        subprocess.run(["cc", "-no-pie", "-Wl,-z,noexecstack", build / "harness.c", build / "tools.o",
                        build / "external.o", build / "codec.o", "-o", cls.binary], check=True)

    def call(self, frame, failures=(), **options):
        request = {"tools": [{"type": "function", "name": "exec_command"}], **options}
        result = subprocess.check_output([self.binary, json.dumps(request), frame, *failures], text=True)
        if result in {"blocked\n", "malformed\n"}:
            return result.strip()
        return shlex.split(json.loads(result)["cmd"]) if result else None

    def test_abbreviated_and_wrapped_frames_use_identical_argv(self):
        argv = ["cat", "--", "a b's.txt", ""]
        for call in ({"argv": argv}, {"name": "exec_command", "arguments": {"argv": argv}}):
            self.assertEqual(self.call(f"<tool_call>\n{json.dumps(call)}\n</tool_call>"),
                             ["exec", "--", *argv])

    def test_reject_ambiguous_or_malformed_frames(self):
        for body in ('{"argv":["cat"],"name":"other"}', '{"argv":["cat"],"arguments":{}}',
                     '{"argv":["cat"],"argv":["cat"]}', '{"argv":[1]}', '{"argv":[""]}', '{"argv":[]}',
                     '{"cmd":"cat notes.txt"}', '{"argv":["cat"]}</tool_call> extra'):
            with self.subTest(body=body):
                self.assertEqual(self.call(f"<tool_call>{body}</tool_call>"), "malformed")

    def test_distinguish_text_from_incomplete_tool_frames(self):
        self.assertIsNone(self.call("A tool call is written as `<tool_call>`."))
        for frame in ("<tool_call>", "\n <tool_call>{", "<tool_call>\n<tool_call>"):
            with self.subTest(frame=frame):
                self.assertEqual(self.call(frame), "malformed")

    def test_abbreviated_frame_cannot_override_tool_choice(self):
        frame = '<tool_call>{"argv":["cat","notes.txt"]}</tool_call>'
        self.assertIsNone(self.call(frame, tools=[]))
        self.assertIsNone(self.call(frame, tool_choice="none"))
        self.assertIsNone(self.call(frame, tool_choice={"type": "function", "name": "other"}))

    def test_patch_requires_a_compatible_tool_advertisement_and_choice(self):
        patch = "*** Begin Patch\n*** Add File: note.txt\n+中文\n*** End Patch"
        frame = "<tool_call>" + json.dumps({"name": "apply_patch", "arguments": {"patch": patch}}) + "</tool_call>"
        offered = {"type": "custom", "name": "apply_patch"}
        request = {"tools": [offered], "tool_choice": offered}
        result = subprocess.check_output([self.binary, json.dumps(request), frame], text=True)
        self.assertEqual(result, patch)
        self.assertEqual(self.call(frame), "malformed")
        self.assertIsNone(self.call(frame, tools=[offered], tool_choice="none"))
        self.assertIsNone(self.call(frame, tools=[offered], tool_choice={"type": "function", "name": "apply_patch"}))
        exec_frame = '<tool_call>{"argv":["cat","notes.txt"]}</tool_call>'
        self.assertEqual(self.call(exec_frame, tools=[offered]), "malformed")
        for arguments in ({"patch": " "}, {"patch": "bad\x00"}, {"patch": patch, "extra": True}):
            invalid = "<tool_call>" + json.dumps({"name": "apply_patch", "arguments": arguments}) + "</tool_call>"
            self.assertEqual(self.call(invalid, tools=[offered]), "malformed")

    def test_patch_history_uses_training_json_escapes(self):
        patch = 'line\nline\t"quoted"\r\b\f\\u000a 中文'
        wire = {"type": "custom_tool_call", "name": "apply_patch", "input": patch}
        output = subprocess.check_output([self.binary, "--patch-history", json.dumps(wire)], text=True)
        expected = {"name": "apply_patch", "arguments": {"patch": patch}}
        self.assertEqual(output, json.dumps(expected, ensure_ascii=False))

    def test_only_consecutive_identical_failures_block_the_same_command(self):
        frame = '<tool_call>{"argv":["cat","notes.txt"]}</tool_call>'
        failed = "exec -- 'cat' 'notes.txt'"
        different = "exec -- 'cat' 'other.txt'"
        argv = ["exec", "--", "cat", "notes.txt"]
        self.assertEqual(self.call(frame, [failed]), argv)
        self.assertEqual(self.call(frame, [failed, failed]), "blocked")
        self.assertEqual(self.call(frame, [failed, different, failed]), argv)
        self.assertEqual(self.call(frame, [different, different]), argv)
        self.assertEqual(self.call(frame, [failed, failed, ""]), argv)


if __name__ == "__main__":
    unittest.main()
