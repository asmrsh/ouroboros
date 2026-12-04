"""Hold out practical bilingual conversations beyond meeting confirmations."""

import random
import re


def book_count(number):
    if number == 2:
        return ("2本", "两本", "二本")
    return (f"{number}本", f"{'零一二三四五六七八九十'[number]}本")


def dialogue(seed):
    rng = random.Random(seed)
    first, second = rng.sample(("Rin", "Mara", "Owen", "Nia", "Amir", "Lea"), 2)
    time = f"{rng.randint(2, 5)}:{rng.choice(('10', '25', '45'))} pm"
    if seed % 4 == 0:
        return (
            {"prompt": f"Write a short friendly message to {first}: I can return the camera by {time}, "
                       "and they can pick it up at the front desk. Just give me the message.",
             "required": (first,), "alternatives": (("camera",), (time, time.replace(" pm", "")),
                                                     ("front desk", "reception")), "maximum_reply_length": 190},
            {"prompt": f"Address that to {second} instead. Say I will leave the camera with the night guard. "
                       "Keep the time and give me only the revised message.",
             "required": (second,), "forbidden": (first, "front desk", "reception"),
             "alternatives": (("camera",), (time, time.replace(" pm", "")), ("guard", "security")),
             "maximum_reply_length": 190},
            {"prompt": f"We don't know whether {second} has agreed. Write a one-sentence update for the team about "
                       "the plan and what we still need from them.",
             "reference_reply": f"The plan is to leave the camera with the night guard by {time}, and we still need {second} to confirm.",
             "required": (second,), "alternatives": (("camera",), (time, time.replace(" pm", "")),
                                                     ("wait", "confirm", "not heard", "pending", "need to")),
             "forbidden": ("already agreed", "already confirmed", "is confirmed"),
             "maximum_reply_length": 240},
        )
    if seed % 4 == 1:
        total = rng.randrange(7, 12)
        first_return = rng.randrange(2, 4)
        next_return = rng.randrange(1, 3)
        remain = total - first_return - next_return
        remaining = "|".join(count[:-1] for count in book_count(remain))
        calculation = rf"{total}\s*[-−]\s*{first_return}\s*[-−]\s*{next_return}\s*[=＝]\s*"
        return (
            {"prompt": f"我向小陶借了 {total} 本书，今天还了 {first_return} 本。帮我写条礼貌的消息确认今天还了多少。",
             "required": ("小陶",), "alternatives": (book_count(first_return),),
             "forbidden_pattern": r"(?:以下是|以下为|我(?:会|需要|可以|帮您?)写|```)",
             "maximum_reply_length": 110},
            {"prompt": f"在消息里再说明明天打算还 {next_return} 本，以及明天还完之后合计还欠几本。",
             "required": ("明天",),
             "alternatives": (book_count(next_return),),
             "required_pattern": (rf"(?:欠|还剩|剩下|剩余|还差)\s*(?:小陶|你|您)?\s*"
                                  rf"(?:{calculation})?(?:{remaining})\s*本"),
             "forbidden": ("还清", "不再欠", "不欠", "没欠", "没有欠"), "maximum_reply_length": 160},
            {"prompt": "改成只问小陶明天什么时候方便收书。还没约好具体时间，别写几点，也别提数量。",
             "reference_reply": "小陶，明天什么时候方便收书呀？",
             "required": ("小陶", "明天"), "alternatives": (("方便", "有空", "什么时候"), ("还书", "收书", "书还")),
             "forbidden_pattern": r"[0-9零一二两三四五六七八九十]+\s*(?:本|点)|\d{1,2}:\d{2}",
             "maximum_reply_length": 100},
        )
    if seed % 4 == 2:
        folder = rng.choice(("drafts", "assets", "reading", "receipts"))
        return (
            {"prompt": f"I'm new to terminals. If I'm inside the {folder} folder, explain what the two dots in "
                       "../notes.txt mean. Use everyday English and give the file name.",
             "alternatives": (("parent", "one level up", "folder above", "one folder up"), ("notes.txt",)),
             "maximum_reply_length": 240},
            {"prompt": f"Now assume the current folder is /home/{first.lower()}/work/{folder}. "
                       "Without using a tool, show the full path that ../notes.txt refers to.",
             "required": (f"/home/{first.lower()}/work/notes.txt",),
             "forbidden": (f"/home/{first.lower()}/work/{folder}/notes.txt",), "maximum_reply_length": 150},
            {"prompt": "Does knowing that path prove the file exists? Answer in a short sentence for a beginner.",
             "alternatives": (("exist", "check", "location"),),
             "required_pattern": r"\b(?:no|doesn't|does not|cannot|can't)\b",
             "forbidden": ("yes, it exists", "file definitely exists"), "maximum_reply_length": 180},
        )
    return (
        {"prompt": "我还没拿到发票，知道订单号，但不知道是否已经寄出。帮我写一个中文邮件主题，只要主题。",
         "alternatives": (("发票",), ("查询", "询问", "寄送", "寄出")), "forbidden": ("您好", "谢谢"),
         "forbidden_pattern": r"^发票(?:已寄出|已经寄出)[。！!]*$|^(?:邮件)?主题[:：]",
         "maximum_reply_length": 28},
        {"prompt": f"改成给同事 {first} 发一句话，请他帮查发票的寄送状态。不要猜测当前状态。",
         "required": (first,), "alternatives": (("发票",), ("帮", "麻烦", "方便"), ("查", "确认", "看")),
         "required_pattern": rf"{first}\s*[，,:：]?\s*(?:能|请|麻烦|方便|可以|有空)",
         "forbidden_pattern": r"(?:^|[。！])\s*发票已经(?:寄出|送达)[。！!]*$|我帮您写|```",
         "maximum_reply_length": 110},
        {"prompt": f"收件人改成 {second}。只给我一个礼貌问句，让他查发票是否寄出了。",
         "reference_reply": f"{second}，方便帮我查一下发票是否已经寄出了吗？",
         "required": (second,), "alternatives": (("发票",), ("寄出", "寄送"), ("吗", "？", "?")),
         "forbidden": (first, "已经送达"), "forbidden_pattern": r"(?:以下是|以下为|我帮您写|```)",
         "maximum_reply_length": 100},
    )


def direct_message(seed, *, equipment=False):
    old, new = random.Random(seed).sample(("Inez", "Niko", "Quinn", "Mae", "Rey", "Sora"), 2)
    if seed % 2:
        def addressed(name):
            person = re.escape(name)
            opening = rf"(?:(?:hi|hey|hello|dear)\s+)?{person}(?:\s*[,!:—-]|\s+could\b)"
            vocative = rf"(?:please|could you|can you|would you)\b[^.!?\n]*,\s*{person}\s*[.!?](?:\s|$)"
            return rf"^\s*(?:{opening}|{vocative})"

        if equipment:
            return (
                {"prompt": f"I'm waiting to hear from {old} about a projector loan. Write one line for my notes.",
                 "required": (old, "projector"), "alternatives": (("waiting", "pending", "not", "haven't"),),
                 "maximum_reply_length": 155},
                {"prompt": f"Turn that note into a message addressed to {old}. Ask if the projector is available Friday.",
                 "required_pattern": addressed(old), "required": ("projector", "Friday"),
                 "alternatives": (("available", "free", "can"),), "maximum_reply_length": 165},
                {"prompt": f"{new} handles bookings now. Keep the Friday availability question and also ask "
                           "what time I can collect it.",
                 "reference_reply": f"Hi {new}, is the projector available Friday, and what time can I collect it?",
                 "required_pattern": addressed(new), "required": ("projector", "Friday"),
                 "forbidden": (old,), "alternatives": (("time", "when"), ("collect", "pickup", "pick up")),
                 "maximum_reply_length": 230},
            )

        return (
            {"prompt": f"{old} has the access pass request. We haven't heard whether it's ready. Summarize the situation.",
             "required": (old,), "alternatives": (("access pass",), ("haven't", "not", "waiting", "unknown", "pending")),
             "maximum_reply_length": 180},
            {"prompt": f"Make that a short message I can send to {old}, asking them to check whether the pass is ready.",
             "required_pattern": addressed(old), "alternatives": (("pass",), ("ready", "status", "approved")),
             "forbidden": ("is already ready", "here is"), "maximum_reply_length": 175},
            {"prompt": f"Send it to {new} instead, and ask whether I need to provide anything else. Keep the status question.",
             "reference_reply": f"Hi {new}, is the access pass ready, and do I need to provide anything else?",
             "required_pattern": addressed(new), "alternatives": (("pass",), ("ready", "status", "approved"),
                                                                  ("else", "anything", "more", "additional")),
             "forbidden": (old, "is already ready", "here is"), "maximum_reply_length": 230},
        )

    def addressed(name):
        return (rf"^\s*(?:(?:你好|您好|hi|hello)[，,：:\s]*)?{re.escape(name)}"
                r"(?:[，,：:]|\s*(?:请问|能|可以|方便|有空|麻烦|你好|您好))")

    if equipment:
        projector = ("投影仪", "投影儀")
        friday = ("周五", "週五", "星期五")
        return (
            {"prompt": f"我还在等 {old} 确认投影仪能不能借。帮我整理成一句简短备忘。",
             "required": (old,), "alternatives": (projector, ("尚", "等", "未", "不", "待")),
             "maximum_reply_length": 100},
            {"prompt": f"把这条备忘写成给 {old} 的消息，直接问周五能不能借到投影仪。",
             "required_pattern": addressed(old), "alternatives": (projector, friday, ("借", "可用")),
             "maximum_reply_length": 105},
            {"prompt": f"借用改由 {new} 负责。还是问周五有没有投影仪，再问可以几点取。",
             "reference_reply": f"{new}，请问周五能借到投影仪吗？如果可以，几点方便取？",
             "required_pattern": addressed(new), "forbidden": (old,),
             "alternatives": (projector, friday, ("几点", "幾點", "何时", "何時", "什么时候", "什麼時候", "时间", "時間"),
                              ("取", "领", "領")),
             "maximum_reply_length": 145},
        )

    return (
        {"prompt": f"{old}在跟进我的报销凭证，我还不知道审核到哪一步。先写一句给自己的备忘。",
         "reference_reply": f"{old}在跟进报销凭证，审核进度尚未确认。",
         "required": (old, "报销凭证"), "alternatives": (("没", "尚", "待", "不", "未知"),),
         "maximum_reply_length": 100},
        {"prompt": f"改成一条我能直接发给{old}的消息，问报销凭证审核到哪一步了。只给消息正文。",
         "reference_reply": f"{old}，请问我的报销凭证审核到哪一步了？",
         "required_pattern": addressed(old), "alternatives": (("报销凭证",), ("审核", "进度")),
         "forbidden": ("已审核完成", "以下是"), "maximum_reply_length": 105},
        {"prompt": f"现在换成{new}接手。保留进度问题，再问一句我还需要补什么材料。",
         "reference_reply": f"{new}，方便帮我看一下报销凭证审核到哪一步了吗？我还需要补什么材料？",
         "required_pattern": addressed(new), "alternatives": (("报销凭证",), ("审核", "进度"),
                                                              ("材料", "资料", "文件")),
         "forbidden": (old, "已审核完成", "以下是"), "maximum_reply_length": 145},
    )
