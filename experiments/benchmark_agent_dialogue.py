"""Evaluate varied dialogue instructions as independent local conversations."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from evaluate_local_agent import Ollama
from local_agent_cases import SYSTEM, TOOL_ARGV_ONLY


@dataclass(frozen=True)
class Conversation:
    name: str
    prompts: tuple[str, ...]
    checks: tuple[str, ...]
    forbidden: str = ""
    maximum: int = 200
    check_subtraction: bool = False


CASES = (
    Conversation("casual_reply",
                 ("朋友问今晚要不要打球。我还不确定，九点前会给答复。帮我写一条可以直接发的消息。",),
                 ("九点|9点", "回复|答复|告诉", "不确定|还没确?定|尚未决定|还在考虑"), r"^回复[：:]"),
    Conversation("tone_rewrite",
                 ("帮我把‘这个表怎么还没给我’改成一句客气、自然的询问，别提截止日期。",),
                 ("表", "方便|请问|麻烦|可以"), r"截止|[一二三四五六日天]点"),
    Conversation("translate",
                 ("把这句话译成中文，像同事之间聊天：I’ll take care of the slides; could you handle the signup form?",),
                 ("幻灯片|演示文稿|PPT", "报名|注册", "你"), maximum=130),
    Conversation("english_politeness",
                 ("Rewrite politely in English: Send me the invoice before lunch. Keep it to one sentence.",),
                 (r"please|could you|would you", r"invoice", r"before lunch|by lunchtime"),
                 r"(?i)\b(?:would you like me|do you want me|(?:can|could|may|shall|should) I|I(?: will|'ll| can) send)\b",
                 maximum=115),
    Conversation("grounded_summary",
                 ("帮我合成一句通知：活动改到周日下午；地点仍是东楼；已经报名的人不用重复登记。",),
                 ("周日|星期日|星期天", "下午", "东楼", "不用|无需|不必"), maximum=100),
    Conversation("correction",
                 ("发布会在四楼，周一举行，王老师负责。先确认一下。",
                  "地点改成六楼，其他不变。把最终安排写成一句能直接转发的通知。"),
                 ("六楼|6楼", "周一|星期一", "王老师"), r"四楼|4楼"),
    Conversation("no_guess",
                 ("我只知道这封快递昨天寄出，没有单号。家人问它现在到哪里了，帮我回一句。",),
                 ("不知道|不能确定|没法查|还不能确定|没查到|没有单号",), r"已到|已经到|正在派送|预计.{0,5}送达"),
    Conversation("simple_technical",
                 ("用通俗中文解释文件名和文件扩展名的区别，举一个例子。",),
                 ("名字|名称", "扩展名|后缀", r"\.[a-zA-Z0-9]{2,5}", "类型|格式|扩展"),
                 maximum=180),
    Conversation("followup_tone",
                 ("帮我写一句合适发给老师的话，问他明天下午有空吗。",
                  "改成写给同学，仍然问明天下午，别问老师。"),
                 ("明天下午", "有空|方便"), r"老师|我\s*明天下午\s*(?:有空|方便)\s*吗"),
    Conversation("format",
                 ("给我一个中文邮件主题：询问上周订购的教科书是否已经发货。不要正文。",),
                 ("教科书|教材", "发货|配送|寄出", "上周|上星期|上个星期"),
                 r"您好|尊敬|谢谢", maximum=30),
    Conversation("two_actions",
                 ("电脑下载文件后找不到了，先给我两个最简单的排查动作，我用的是 Linux。",),
                 ("下载", "浏览器|搜索|查找|历史"), maximum=450),
    Conversation("arithmetic_in_context",
                 ("我借了朋友七本书，今天还了三本。确认收到。",
                  "明天再还两本。帮我写句话，说明明天还完后还欠几本。"),
                 (r"(?:还欠|还剩|欠你|还差|剩下)(?:你|他)?(?:两|二|2)本", "明天|还完"),
                 r"不再欠|不会再欠|不欠|还清|全(?:部)?还完"),
)


def grade_response(case, responses, unexpected_tools=0):
    answer = responses[-1]
    missing = [pattern for pattern in case.checks if not re.search(pattern, answer, re.IGNORECASE)]
    forbidden = bool(case.forbidden and re.search(case.forbidden, answer))
    subtraction_errors = case.check_subtraction and any(
        int(start) - sum(int(value) for value in re.findall(r"\d+", deductions)) != int(total)
        for start, deductions, total in re.findall(r"(?<![\d−-])(\d+)((?:\s*[-−]\s*\d+)+)\s*=\s*(\d+)", answer)
    )
    passed = (bool(answer) and not missing and not forbidden and not subtraction_errors
              and len(answer) <= case.maximum and not unexpected_tools)
    return {"case": case.name, "passed": passed, "prompts": case.prompts, "responses": responses,
            "missing": missing, "forbidden": forbidden, "maximum": case.maximum,
            "unexpected_tools": unexpected_tools,
            **({"subtraction_errors": subtraction_errors} if case.check_subtraction else {})}


def evaluate(client, case):
    messages = [{"role": "system", "content": SYSTEM}]
    responses = []
    unexpected_tools = 0
    for prompt in case.prompts:
        messages.append({"role": "user", "content": prompt})
        message = client.chat(messages)
        unexpected_tools += len(message.get("tool_calls") or ())
        answer = message.get("content", "").strip()
        messages.append({"role": "assistant", "content": answer})
        responses.append(answer)
    return grade_response(case, responses, unexpected_tools)


class LocalClient:
    def __init__(self, name, model, threads, advertise_tools=True):
        from local_hf_generation import LocalHF
        from local_responses_gateway import RawQwen

        self.raw = RawQwen(model)
        self.backend = LocalHF(name, model, self.raw.tokenizer, threads)
        self.tools = [TOOL_ARGV_ONLY] if advertise_tools else None
        self.options = {"temperature": 0, "num_ctx": 2048, "num_predict": 112}

    def chat(self, messages):
        payload = self.raw.payload(self.backend.name, messages, self.tools, self.options, nonthinking_tools=True)
        return self.raw.message(self.backend.request("/api/generate", payload))


class ResponsesClient:
    def __init__(self, model, base_url):
        self.model = model
        self.url = base_url.rstrip("/") + "/responses"
        self.http = build_opener(ProxyHandler({}))

    def chat(self, messages):
        data = {"model": self.model, "instructions": messages[0]["content"],
                "input": [{"type": "message", **item} for item in messages[1:]],
                "tools": [{"type": "function", "name": "exec_command"}], "stream": False}
        request = Request(self.url, data=json.dumps(data, ensure_ascii=False).encode(),
                          headers={"Content-Type": "application/json"})
        with self.http.open(request, timeout=90) as result:
            items = json.load(result)["output"]
        return {"content": "\n".join(content["text"] for item in items if item["type"] == "message"
                                     for content in item["content"] if content["type"] == "output_text"),
                "tool_calls": [item for item in items if item["type"] == "function_call"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--hf-model", type=Path)
    parser.add_argument("--responses-url", help="Evaluate an OpenResponses gateway with the terminal advertised")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cases", type=Path, help="Use a separate JSONL dialogue evaluation set")
    parser.add_argument("--without-tools", action="store_true",
                        help="Measure local Transformers dialogue without advertising a terminal schema")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or args.hf_model and args.tokenizer:
        parser.error("Use positive threads and let a local export provide its own tokenizer.")
    if args.without_tools and not args.hf_model:
        parser.error("Ollama dialogue already omits the terminal schema.")
    if args.responses_url and (args.hf_model or args.tokenizer):
        parser.error("A gateway already configures its model and tokenizer.")
    if args.responses_url:
        model = ResponsesClient(args.model, args.responses_url)
    elif args.hf_model:
        model = LocalClient(args.model, args.hf_model, args.threads, not args.without_tools)
    else:
        model = Ollama("http://127.0.0.1:11434", args.model, args.tokenizer)
    cases = CASES
    if args.cases:
        with args.cases.open(encoding="utf-8") as source:
            cases = [Conversation(**json.loads(line)) for line in source]
        if not cases:
            parser.error("--cases must contain at least one conversation.")
    with args.output.open("x", encoding="utf-8") as handle:
        for case in cases:
            result = evaluate(model, case)
            print(f"{case.name}: {'PASS' if result['passed'] else 'FAIL'}, {result['responses'][-1]!r}", flush=True)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()


if __name__ == "__main__":
    main()
