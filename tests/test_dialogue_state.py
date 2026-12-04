from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from dialogue_state import SLOTS, sources, substitute
from dialogue_fact_updates import merge_updates, read_fields, render_verified_pickup, scheduled_revision, verified_note
from everyday_dialogue_preferences import context_revision_examples
from local_responses_gateway import conversation
from prepare_open_conversation import prepare, user_history


class DialogueEvidenceTests(unittest.TestCase):
    def test_context_revision_pairs_train_only_the_changed_reply_and_reserve_distinct_scenes(self):
        scenes = []
        for heldout in (False, True):
            pairs = list(context_revision_examples(42, 12, heldout=heldout))
            self.assertEqual({row["language"] for _, _, row in pairs}, {"en", "zh"})
            self.assertEqual({row["split"] for _, _, row in pairs}, {"dev" if heldout else "train"})
            scenes.append({row["scene"] for _, _, row in pairs})
            for good, bad, _ in pairs:
                self.assertEqual(len(user_history(good)), 3)
                self.assertEqual(good["messages"][:-1], bad["messages"][:-1])
                self.assertNotEqual(good["messages"][-1], bad["messages"][-1])
                self.assertTrue(all(message.get("train") is False for message in good["messages"][:-1]
                                    if message["role"] == "assistant"))
        self.assertTrue(scenes[0].isdisjoint(scenes[1]))

    def test_conversation_split_excludes_normalized_holdout_roots_even_with_new_followups(self):
        def episode(first, followup):
            return {"messages": [{"role": "user", "content": first},
                                 {"role": "user", "content": followup}]}

        holdout = episode("  Ｃａｎ   you check this?", "Keep the venue.")
        related = episode("Can you CHECK this?", "Change the venue.")
        independent = episode("Write a notice.", "Change the venue.")
        roots = {user_history(holdout)[0]}
        self.assertEqual(list(prepare([related, independent], withheld_roots=roots)), [independent])
        self.assertEqual(list(prepare([related, holdout])), [related, holdout])

    def test_pickup_fallback_is_limited_to_one_sentence_notices_and_uses_verified_fields(self):
        facts = {"actor": "Yuna", "time": "11:20", "place": "北侧柜台", "action": "领取", "item": "相机",
                 "code": "RELEASE-17"}
        request = "写一句最终领取通知，带上放行编号。"
        self.assertEqual(render_verified_pickup(facts, request), "Yuna将于11:20前往北侧柜台领取相机，放行编号为RELEASE-17。")
        self.assertIsNone(render_verified_pickup(facts, "说明之前谁负责，后来改成了谁。"))
        self.assertIsNone(render_verified_pickup({**facts, "action": "会议"}, request))

    def test_schedule_updates_keep_fields_not_changed_in_the_source_message(self):
        previous = {"actor": "Sora", "place": "东侧柜台", "time": "11:20", "item": "相机", "action": "领取"}
        request = "现在由 Yuna 去北侧柜台领取。用一句中文写最终通知，带上放行编号。"
        drafted = {"actor": "Yuna", "place": "北侧柜台", "time": "现在", "item": "领取", "action": "去"}
        current = merge_updates(previous, read_fields(drafted, request), request)
        self.assertEqual(current, {**previous, "actor": "Yuna", "place": "北侧柜台"})
        time_update = "领取时间改为 13:40。"
        polluted = read_fields({"time": "13:40", "item": "领取", "place": "领取时间"}, time_update)
        self.assertEqual(merge_updates(current, polluted, time_update), {**current, "time": "13:40"})

    def test_schedule_note_filters_history_requests_and_preserves_verified_code(self):
        source = "Sora 将于 11:20 到东侧柜台领取相机。"
        history = [{"role": "user", "content": source}, {"role": "tool", "content": "PASS-42"}]
        latest = "现在由 Yuna 去北侧柜台领取。写最终通知，并带上放行编号。"
        self.assertEqual(scheduled_revision(history, latest), (source, "PASS-42"))
        self.assertIsNone(scheduled_revision(history, "告诉我原来是谁，现在改成谁。"))
        self.assertIsNone(scheduled_revision(history, "领取时间改为明天。写最终领取通知。"))
        self.assertIsNone(scheduled_revision([*history, {"role": "tool", "content": "CONFIRM-18"}], latest))

    def test_note_validation_rejects_invented_year_completed_action_and_old_values(self):
        facts = {"actor": "Yuna", "time": "11:20", "action": "领取", "item": "相机"}
        previous = {**facts, "actor": "Sora"}
        self.assertEqual(verified_note("Yuna将于11:20领取相机。", previous, facts), "Yuna将于11:20领取相机。")
        self.assertIsNone(verified_note("Yuna在11:20年领取相机。", previous, facts))
        self.assertIsNone(verified_note("Yuna于11:20已经领取相机。", previous, facts))
        self.assertIsNone(verified_note("Yuna于11:20领取。", previous, facts))
        self.assertIsNone(verified_note("Sora 已换成 Yuna，11:20 领取相机。", previous, facts))
        with_code = {**facts, "code": "RELEASE-17"}
        self.assertEqual(verified_note("Yuna将于11:20领取相机。代码：RELEASE-17", previous, with_code, "用一句中文写。"),
                         "Yuna将于11:20领取相机，代码：RELEASE-17")
        self.assertIsNone(verified_note("Yuna将于11:20领取相机。请准时。", previous, facts, "用一句话写。"))

    def test_only_verified_reads_and_user_facts_enter_evidence(self):
        body = {"input": [
            {"type": "message", "role": "user", "content": "The appointment is at 11:30 in Maple Room."},
            {"type": "message", "role": "assistant", "content": "Incorrectly guessed Cedar Room."},
            {"type": "function_call", "name": "exec_command", "call_id": "failed",
             "arguments": '{"cmd":"exec -- cat -- room.txt"}'},
            {"type": "function_call_output", "call_id": "failed",
             "output": "Process exited with code 1\nOutput:\nWrong Room\n"},
            {"type": "function_call", "name": "exec_command", "call_id": "other",
             "arguments": '{"cmd":"exec -- echo Other Room"}'},
            {"type": "function_call_output", "call_id": "other",
             "output": "Process exited with code 0\nOutput:\nOther Room\n"},
            {"type": "function_call", "name": "exec_command", "call_id": "read",
             "arguments": '{"cmd":"exec -- cat -- room.txt"}'},
            {"type": "function_call_output", "call_id": "read",
             "output": "Process exited with code 0\nOutput:\nOak Room\n"},
        ]}
        self.assertEqual(sources(conversation(body, exec_argv=True)),
                         [("User", "The appointment is at 11:30 in Maple Room."), ("Terminal", "Oak Room")])

    def test_one_sentence_must_contain_all_selected_facts(self):
        facts = {"event": "样稿评审", "time": "11:30", "room": "银杉会馆"}
        reply = f"{SLOTS['event']}定于{SLOTS['time']}，地点是{SLOTS['room']}。额外的场地。"
        self.assertEqual(substitute(reply, "用一句话确认。", facts), "样稿评审定于11:30，地点是银杉会馆。")
        self.assertIsNone(substitute(f"会议改期。{reply}", "用一句话确认。", facts))


if __name__ == "__main__":
    unittest.main()
