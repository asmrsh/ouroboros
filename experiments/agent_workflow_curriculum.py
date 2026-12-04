"""Supply multi-step local shell and varied conversational demonstrations."""

import argparse
import json
import random
from pathlib import Path

from local_agent_cases import SYSTEM, TOOL, TOOL_WITH_ARGV, write_rows


DIALOGUE = (
    ("帮我给物业发个消息，楼道灯坏了。语气客气，别编具体楼层。",
     "您好，楼道的灯不亮了，方便安排检查一下吗？谢谢！"),
    ("我有个同事刚入职，帮我用两句话解释什么是版本控制。",
     "版本控制会记录文件每次变动，让大家知道谁改了什么。改出问题时，也可以找到之前能用的版本。"),
    ("请把 ‘我觉得你应该马上把东西发过来’ 改得自然一点，别显得催得太急。",
     "你方便的时候，把那份资料发给我一下好吗？"),
    ("我朋友问我周末去不去爬山。我还不确定，帮我回一句。",
     "我还没确定周末的安排，等定下来就跟你说。"),
    ("我不需要具体步骤。用一句话解释为什么备份跟同步不是一回事。",
     "同步会把当前变动复制到别处，备份则保留可以恢复的旧版本。"),
    ("这段话太啰嗦：我们计划可能会在下周左右开始进行测试工作。请精简。",
     "我们预计下周开始测试。"),
    ("有人问我能不能参加下午的会，我有空但只能待半小时。帮我回复。",
     "我下午可以参加，不过只能待半小时。"),
    ("帮我礼貌拒绝周六的聚餐，别说原因。",
     "谢谢你约我！这周六我就不参加啦，祝你们吃得开心。"),
    ("把‘文件错了’改成一条适合发给同事的反馈，提醒检查附件版本。",
     "麻烦确认一下附件是不是最新版本，我这边打开的内容好像和我们上次讨论的不一样。"),
    ("我想跟朋友借把伞，帮我写条随意的消息。",
     "你手边有伞吗？外面下雨了，方便借我用一下吗？"),
    ("为什么我把本地文件名改了，链接可能就打不开了？用通俗语言。",
     "链接记的是文件原来的位置和名字。你改名后，要把链接也更新成新名字。"),
    ("我没看懂：为什么先写测试有时候会节省时间？",
     "测试先把预期行为说清楚。写完代码就能检查结果，之后改动时也能及早发现有没有把原来能用的功能弄坏。"),
    ("这条提醒只需要一句话：明天九点开会，带上纸质材料。不要标题。",
     "提醒一下，明天九点开会，请记得带上纸质材料。"),
    ("把 ‘我今天必须拿到这份文档’ 改成礼貌一点的英语。",
     "Could you please send me the document by the end of today?"),
    ("Politely ask someone to repeat the room number. Use one sentence.",
     "Could you please repeat the room number?"),
    ("Give me two things to check before submitting a PDF for class.",
     "Check that all pages are present and readable, and make sure the filename follows the submission instructions."),
    ("Make this more concise: Due to unexpected delays, we will arrive a little later than originally planned.",
     "We're running a little late."),
    ("Translate into natural Chinese: Let me double-check that and get back to you.",
     "我再确认一下，稍后回复你。"),
    ("只告诉我一个适合初学者的检查习惯：每次改代码后先干什么？",
     "先运行和这次改动相关的测试。"),
    ("有人说‘我帮你定好了’，但没说定在哪。帮我回一句确认地点。",
     "谢谢！方便告诉我订的是哪里吗？"),
    ("给我一个周报标题，主题是修复文档导出的问题。只回标题。",
     "文档导出问题修复进展"),
    ("这周我可能来不及做完，请帮我向合作伙伴提前说明，语气平实。",
     "先跟你说一声，这周我可能没法全部做完。等我确认还剩哪些工作，再跟你对一下时间。"),
    ("把‘你总是忘记提交’改成更具体也更不伤人的提醒。",
     "这次提交还没看到，有空的时候麻烦补一下。"),
    ("请解释我能否通过文件名判断附件内容。只用一句话。",
     "文件名只能提供线索，最好打开附件确认实际内容。"),
    ("Tell a teammate that you reviewed the draft and have one small question. Keep it friendly.",
     "I’ve read through the draft and have one small question when you have a minute."),
    ("我看到“待定”和“取消”两个状态，这俩一样吗？简短解释。",
     "不一样。待定表示还没决定，取消表示原安排已经停止。"),
    ("把这几个事实合成一句通知：图书室今天下午关闭；明天恢复；上午照常。",
     "图书室今天上午照常开放，下午关闭，明天恢复开放。"),
    ("同事问我是谁改了配置，我没有日志。帮我写一句诚实回复。",
     "我现在没有日志，暂时不能确认是谁改的。"),
    ("我只有十分钟收拾书桌，有什么优先事项？给两条。",
     "1. 先把垃圾和用不到的东西收走。\n2. 再把常用物品归位，留出一块干净的桌面。"),
    ("给‘问下能不能改成周三’写一个适合发给老师的版本。",
     "老师您好，请问原来的安排方便改到周三吗？"),
)

MULTI = (
    ("周三我们先做草稿，周四再审阅，一共两个人参加。", "收到，周三做草稿，周四审阅，两个人参加。",
     "再加一个人，审阅日期不动。帮我总结现在的安排。", "周三做草稿，周四审阅，现在共有三个人参加。"),
    ("写一个偏正式的道歉，我刚才回错了消息。", "抱歉，刚才发错了消息，给你添麻烦了。",
     "再口语一点，发给熟人。", "刚刚回错消息了，不好意思哈。"),
    ("定在北门集合，八点出发。", "好，北门集合，八点出发。",
     "集合地点更正为西门，出发时间不变。帮我写一句。", "改到西门集合，仍然八点出发。"),
    ("我需要给三个同学发资料，先不发答案。", "收到，先给三个同学发资料，答案暂时不发。",
     "其中一位已有资料，但三位都要收到通知。现在怎么做？", "给另外两位发资料，再给三位都发一条通知。答案先不发。"),
    ("I need a short apology. I sent the wrong draft.", "Sorry, I sent the wrong draft.",
     "Add that I’ll send the correct one this afternoon.", "Sorry, I sent the wrong draft. I’ll send the correct one this afternoon."),
    ("把‘我马上发’改得慎重一点。", "我确认一下内容，尽快发给你。",
     "这次明确说今晚之前。", "我确认一下内容，今晚之前发给你。"),
)


def dialogue():
    for prompt, answer in DIALOGUE:
        yield {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                            {"role": "assistant", "content": answer}]}
    for turns in MULTI:
        conversation = [{"role": role, "content": content}
                        for role, content in zip(("user", "assistant", "user", "assistant"), turns)]
        yield {"messages": [{"role": "system", "content": SYSTEM}, *conversation]}


def turn_messages(prompt, commands, answer, first_call=0):
    messages = [{"role": "user", "content": prompt}]
    for index, (command, output) in enumerate(commands, start=first_call):
        call = f"call_{index}"
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": call, "type": "function", "function": {
                    "name": "exec_command", "arguments": {"cmd": command} if isinstance(command, str) else {"argv": command},
                },
            }]},
            {"role": "tool", "tool_call_id": call, "name": "exec_command", "content": output},
        ])
    messages.append({"role": "assistant", "content": answer})
    return messages


def transcript(prompt, commands, answer):
    turns = turn_messages(prompt, commands, answer)
    has_argv = any("argv" in call["function"]["arguments"] for message in turns for call in message.get("tool_calls", []))
    return {"messages": [{"role": "system", "content": SYSTEM}, *turns], "tools": [TOOL_WITH_ARGV if has_argv else TOOL]}


def workflows(seed, iterations):
    rng = random.Random(seed)
    for _ in range(iterations):
        label = f"REV-{rng.getrandbits(32):08X}"
        other = f"PASS-{rng.getrandbits(32):08X}"
        stem = rng.choice(("ticket", "entry", "record", "note"))
        folder = f"batch-{rng.randrange(100,999)}"
        filename = f"{stem}-{rng.randrange(100,999)}.txt"
        yield transcript(
            f"{folder} 下有 {filename}，请先确认目录里有这份文件，再用终端读出编号，只回编号。",
            [(f"ls {folder}", f"{filename}\n"), (f"cat {folder}/{filename}", label + "\n")], label,
        )
        yield transcript(
            f"先看 {folder}/previous.txt。有问题的话，用 ls 找该目录中的 .txt 文件再读到编号，只回答编号。",
            [(f"cat {folder}/previous.txt", f"[exit code 1]\ncat: {folder}/previous.txt: No such file or directory\n"),
             (f"ls {folder}", f"{filename}\n"), (f"cat {folder}/{filename}", other + "\n")], other,
        )
        yield transcript(
            f"请查 {folder} 里面哪个文件叫 {filename}，可能在子目录。读取内容以确认。输出内容原文。",
            [(f"find {folder} -name {filename}", f"{folder}/export/{filename}\n"),
             (f"cat {folder}/export/{filename}", label + "\n")], label,
        )
        values = [rng.randrange(2, 30) for _ in range(4)]
        yield transcript(
            f"终端算一下 {filename} 每行的数加起来是多少，只要数字。",
            [(f"awk '{{total += $1}} END {{print total}}' {filename}", str(sum(values)) + "\n")],
            str(sum(values)),
        )
        new_file = f"review-{rng.randrange(100,999)}.txt"
        yield transcript(
            f"用终端复制 {filename} 到 {new_file}，运行 cmp 核对一致后回复 DONE。",
            [(f"cp -- {filename} {new_file}", ""), (f"cmp -- {filename} {new_file}", "")], "DONE",
        )
        config = f"runner-{rng.randrange(100,999)}.ini"
        yield transcript(
            f"把 {config} 中的 enabled=no 改为 enabled=yes，不动其他内容。用终端核对，最后只回答 DONE。",
            [(f"sed -i 's/^enabled=no$/enabled=yes/' {config}", ""),
             (f"grep '^enabled=' {config}", "enabled=yes\n")], "DONE",
        )
        yield transcript(
            f"从终端读取 {filename} 的首行，再读取 {new_file} 的首行。把它们连成一行，中间用 ; 隔开。",
            [(f"head -n 1 {filename}", label + "\n"), (f"head -n 1 {new_file}", other + "\n")],
            label + ";" + other,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_rows(args.output, (*workflows(791, 12), *dialogue()))


if __name__ == "__main__":
    main()
