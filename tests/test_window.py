"""Offline tests for the window engine (no API key, no cost).

    python -m unittest discover -s tests -v
"""
import asyncio
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

from config.constants import BlockStatus, RowStatus
from pipeline.windowing import (build_chunks, clean_text, needs_punctuation, render_transcript,
                                split_units, turns_to_dialogues, validate_turns)
from utils.gemini_calls import cost_usd, rest_request, rest_response
from utils.rate_limit import MaxTokensError, SafetyBlockedError

PUNCTUATED = ("Good morning, and welcome to the programme. The Prime Minister spoke today about "
              "the budget, which has divided opinion. We will hear from our political editor in "
              "a moment, but first, the headlines.")
UNPUNCTUATED = " ".join(["the government said today that it would review the policy"] * 5)


def group(gid, time, text="One. Two.", end=None, program="P1", channel="CH", date="2026-12-01"):
    return {"group_id": gid, "broadcast_date": date, "channel_name": channel,
            "broadcast_time": time, "broadcast_end_time": end or time, "program_id": program,
            "program_title": "Prog", "plain_text": text, "status": RowStatus.PUNCTUATED}


class PunctuationGateTest(unittest.TestCase):
    def test_punctuated_text_skips_the_llm(self):
        self.assertFalse(needs_punctuation(PUNCTUATED))

    def test_unpunctuated_text_goes_to_the_llm(self):
        self.assertTrue(needs_punctuation(UNPUNCTUATED))

    def test_short_fragments_are_left_alone(self):
        self.assertFalse(needs_punctuation("and then the minister said"))


class UnitTest(unittest.TestCase):
    def test_sentences_become_units_and_join_back(self):
        units = split_units(PUNCTUATED)
        self.assertEqual(len(units), 3)
        self.assertEqual(" ".join(units), PUNCTUATED)

    def test_chevrons_start_units_and_are_cleaned_away(self):
        units = split_units("Thanks for that. >> No problem at all. >> Next caller")
        self.assertEqual(units, ["Thanks for that.", ">> No problem at all.", ">> Next caller"])
        self.assertEqual(clean_text(" ".join(units)), "Thanks for that. No problem at all. Next caller")

    def test_long_run_on_sentences_split_at_commas(self):
        text = ", ".join(["word " * 12] * 10).strip()      # ~120 words, no full stop
        units = split_units(text, max_words=50)
        self.assertGreater(len(units), 2)
        self.assertTrue(all(len(u.split()) <= 50 for u in units))
        self.assertEqual(" ".join(" ".join(units).split()), " ".join(text.split()))


class ChunkTest(unittest.TestCase):
    def setUp(self):
        # 07:00-07:24 in five 5-minute groups, then a new programme at 08:00.
        self.groups = [group(f"g{i}", f"07:{i * 5:02d}:00", f"Sentence {i}.", end=f"07:{i * 5 + 4:02d}:00")
                       for i in range(5)]
        self.groups.append(group("h0", "08:00:00", "Other show.", end="08:04:00", program="P2"))

    def test_programmes_never_share_a_chunk(self):
        chunks = build_chunks(self.groups, max_minutes=60)
        self.assertEqual([[g["group_id"] for g in c["groups"]] for c in chunks],
                         [["g0", "g1", "g2", "g3", "g4"], ["h0"]])

    def test_chunks_respect_max_minutes_and_carry_context(self):
        chunks = build_chunks(self.groups, max_minutes=10, context_minutes=5)
        self.assertEqual([len(c["groups"]) for c in chunks], [2, 2, 1, 1])
        self.assertEqual(chunks[0]["context"], "")
        self.assertEqual(chunks[1]["context"], "Sentence 1.")      # the group just before

    def test_resume_chunks_only_pending_groups_but_keeps_context(self):
        chunks = build_chunks(self.groups, pending_ids={"g3", "g4"}, max_minutes=30,
                              context_minutes=5)
        self.assertEqual([[g["group_id"] for g in c["groups"]] for c in chunks], [["g3", "g4"]])
        self.assertEqual(chunks[0]["context"], "Sentence 2.")

    def test_units_are_numbered_across_groups(self):
        chunk = build_chunks(self.groups[:2], max_minutes=30)[0]
        self.assertEqual([u["n"] for u in chunk["units"]], [1, 2])
        self.assertIn("== 07:05:00 ==\n[2] Sentence 1.", render_transcript(chunk))

    def test_chunk_ids_are_stable(self):
        a = build_chunks(self.groups, max_minutes=10)
        b = build_chunks(list(self.groups), max_minutes=10)
        self.assertEqual([c["chunk_id"] for c in a], [c["chunk_id"] for c in b])


class TurnContractTest(unittest.TestCase):
    roster = [{"id": 1, "name": "Ali Fortescue", "role": "Anchor", "speaker_type": "live"},
              {"id": 2, "name": "Voiceover", "role": None, "speaker_type": "voiceover"}]

    def test_clean_tiling_is_kept(self):
        data = {"speakers": self.roster, "turns": [
            {"start": 1, "end": 2, "speaker_id": 1, "confidence": 0.9, "content": "news"},
            {"start": 3, "end": 4, "speaker_id": 2, "confidence": 0.8, "content": "advert"}]}
        turns, repairs = validate_turns(data, 4)
        self.assertEqual(repairs, 0)
        self.assertEqual([(t["start"], t["end"], t["speaker"], t["content"]) for t in turns],
                         [(1, 2, "Ali Fortescue", "news"), (3, 4, "Voiceover", "advert")])

    def test_gaps_overlaps_and_short_endings_are_repaired(self):
        data = {"speakers": self.roster, "turns": [
            {"start": 2, "end": 3, "speaker_id": 1, "confidence": 0.9, "content": "news"},
            {"start": 3, "end": 5, "speaker_id": 2, "confidence": 0.9, "content": "news"}]}
        turns, repairs = validate_turns(data, 7)
        self.assertEqual([(t["start"], t["end"]) for t in turns], [(1, 3), (4, 7)])
        self.assertEqual(repairs, 3)

    def test_unknown_speaker_ids_and_labels_are_made_safe(self):
        data = {"speakers": self.roster, "turns": [
            {"start": 1, "end": 1, "speaker_id": 9, "confidence": 0.95, "content": "gossip"}]}
        (turn,), _ = validate_turns(data, 1)
        self.assertEqual(turn["speaker"], "Unknown")
        self.assertLessEqual(turn["confidence"], 0.3)
        self.assertEqual(turn["content"], "news")

    def test_no_usable_turns_is_an_error(self):
        with self.assertRaises(ValueError):
            validate_turns({"speakers": [], "turns": []}, 3)

    def test_a_turn_across_two_groups_becomes_two_verbatim_rows(self):
        chunk = build_chunks([group("a", "07:00:00", "Hello. >> Hi there."),
                              group("b", "07:05:00", "Still me. New voice.")], max_minutes=30)[0]
        turns = [{"start": 1, "end": 1, "speaker": "A", "role": None, "speaker_type": "live",
                  "confidence": 0.9, "content": "news"},
                 {"start": 2, "end": 3, "speaker": "B", "role": None, "speaker_type": "live",
                  "confidence": 0.9, "content": "news"},
                 {"start": 4, "end": 4, "speaker": "C", "role": None, "speaker_type": "live",
                  "confidence": 0.9, "content": "news"}]
        rows = turns_to_dialogues(chunk, turns)
        self.assertEqual([(r["group_id"], r["order_index"], r["speaker"], r["dialogue"]) for r in rows],
                         [("a", 0, "A", "Hello."), ("a", 1, "B", "Hi there."),
                          ("b", 0, "B", "Still me."), ("b", 1, "C", "New voice.")])


class RestShapesTest(unittest.TestCase):
    def test_request_carries_schema_thinking_and_safety(self):
        req = rest_request("sys", "user", {"type": "OBJECT"}, thinking_level="low",
                           max_output_tokens=100)
        self.assertEqual(req["generationConfig"]["thinkingConfig"], {"thinkingLevel": "LOW"})
        self.assertEqual(req["generationConfig"]["responseSchema"], {"type": "OBJECT"})
        self.assertTrue(all(s["threshold"] == "OFF" for s in req["safetySettings"]))

    def test_response_skips_thought_parts_and_counts_thinking(self):
        resp = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
                    {"text": "planning...", "thought": True}, {"text": '{"ok": 1}'}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10,
                                  "thoughtsTokenCount": 40}}
        text, usage = rest_response(resp)
        self.assertEqual(json.loads(text), {"ok": 1})
        self.assertEqual(usage["thinking"], 40)

    def test_blocks_and_truncation_raise(self):
        with self.assertRaises(SafetyBlockedError):
            rest_response({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})
        with self.assertRaises(MaxTokensError):
            rest_response({"candidates": [{"finishReason": "MAX_TOKENS",
                                           "content": {"parts": [{"text": "{"}]}}]})

    def test_batch_cost_is_discounted_and_thinking_billed_as_output(self):
        usage = {"input": 1_000_000, "output": 0, "thinking": 1_000_000}
        self.assertAlmostEqual(cost_usd("gemini-3.1-flash-lite", usage), 1.75)
        self.assertAlmostEqual(cost_usd("gemini-3.1-flash-lite", usage, batch=True), 0.875)



class BakeoffRechunkTest(unittest.TestCase):
    def test_sub_chunks_merge_back_and_stitch_same_speaker_joins(self):
        from eval.bakeoff import _merge_parts, rechunk
        groups = [group(f"g{i}", f"07:{i * 5:02d}:00", f"A{i}. B{i}.", end=f"07:{i * 5 + 4:02d}:00")
                  for i in range(4)]
        chunk = build_chunks(groups, max_minutes=30)[0]
        chunk["context"] = "lead-in"
        subs = rechunk(chunk, 10)
        self.assertEqual([len(s["groups"]) for s in subs], [2, 2])
        self.assertEqual(subs[0]["context"], "lead-in")
        self.assertEqual(subs[1]["context"], "A1. B1.")
        turn = lambda a, b, spk: {"start": a, "end": b, "speaker": spk, "content": "news"}
        parts = [(subs[0], "ok", {"repairs": 0, "turns": [turn(1, 3, "X"), turn(4, 4, "Y")]}),
                 (subs[1], "ok", {"repairs": 0, "turns": [turn(1, 2, "y"), turn(3, 4, "Z")]})]
        units = _merge_parts(chunk, parts)["units"]
        # Y continues across the join (case-insensitive), so units 4-6 are one turn.
        self.assertEqual([(u["speaker"], u["start"]) for u in units],
                         [("X", 1), ("X", 1), ("X", 1), ("Y", 4), ("y", 4), ("y", 4), ("Z", 7), ("Z", 7)])


class BakeoffLongLeadInTest(unittest.TestCase):
    def test_lead_in_reaches_back_before_the_sample_chunk(self):
        from eval.bakeoff import rechunk
        day = [group(f"g{i}", f"07:{i * 5:02d}:00", f"S{i}.", end=f"07:{i * 5 + 4:02d}:00")
               for i in range(8)]
        chunk = build_chunks(day[4:], max_minutes=30)[0]          # 07:20-07:39
        subs = rechunk(chunk, 5, day, context_minutes=15)
        self.assertEqual([s["groups"][0]["group_id"] for s in subs], ["g4", "g5", "g6", "g7"])
        self.assertEqual(subs[0]["context"], "S1. S2. S3.")       # 15 minutes before 07:20
        self.assertEqual(subs[3]["context"], "S4. S5. S6.")


class BakeoffLegacyAlignmentTest(unittest.TestCase):
    def test_runs_of_dropped_units_and_turn_starts(self):
        from eval.bakeoff import _units_from_speakers
        units = _units_from_speakers(["A", "A", None, None, "A", "B", "B"])
        self.assertEqual([u and (u["speaker"], u["start"]) for u in units],
                         [("A", 1), ("A", 1), None, None, ("A", 5), ("B", 6), ("B", 6)])

# ------------------------------------------------------------------------------------------ #
# Database + agent with a fake Gemini client
# ------------------------------------------------------------------------------------------ #
class _FakeModels:
    """Answers each chunk with one turn per unit; refuses any prompt containing BLOCKME."""

    def __init__(self):
        self.calls = 0

    async def generate_content(self, model, contents, config):
        self.calls += 1
        usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=10,
                                thoughts_token_count=5, cached_content_token_count=0)
        transcript = contents.split("--- TRANSCRIPT", 1)[1]
        if "BLOCKME" in transcript:
            return SimpleNamespace(prompt_feedback=SimpleNamespace(block_reason="PROHIBITED_CONTENT"),
                                   candidates=[], text=None, usage_metadata=usage)
        n = sum(1 for line in transcript.splitlines() if line.startswith("["))
        body = json.dumps({
            "speakers": [{"id": 1, "name": "Presenter", "role": "Anchor", "speaker_type": "live"},
                         {"id": 2, "name": "Voiceover", "role": None, "speaker_type": "voiceover"}],
            # odd units: Voiceover/advert, even units: Presenter/news
            "turns": [{"start": i, "end": i, "speaker_id": 2 if i % 2 else 1, "confidence": 0.9,
                       "content": "advert" if i % 2 else "news"} for i in range(1, n + 1)]})
        return SimpleNamespace(prompt_feedback=None, usage_metadata=usage, text=body,
                               candidates=[SimpleNamespace(finish_reason="STOP")])


class _FakeClient:
    def __init__(self):
        self.aio = SimpleNamespace(models=_FakeModels(), aclose=self._aclose)

    async def _aclose(self):
        return None


class AgentTest(unittest.TestCase):
    def setUp(self):
        from utils.db_manager import DatabaseManager
        self.tmp = tempfile.mkdtemp()
        self.db = DatabaseManager(os.path.join(self.tmp, "t.db"))
        rows = [group("g0", "07:00:00", "Welcome. Buy now.", end="07:04:00"),
                group("g1", "07:05:00", "BLOCKME graphic report.", end="07:09:00"),
                group("g2", "07:10:00", "Back to the news. Sale ends soon.", end="07:14:00")]
        self.db.insert_grouped(rows)
        for r in rows:
            self.db.update_status("grouped", r["group_id"], RowStatus.PUNCTUATED)
        os.environ.setdefault("GOOGLE_API_KEY", "offline-test")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self):
        from pipeline.window_diarize import ModelSettings, WindowDiarizationAgent
        from unittest import mock
        import pipeline.window_diarize as wd
        agent = WindowDiarizationAgent(self.db, settings=ModelSettings("gemini-3.1-flash-lite", ""))
        agent.client = _FakeClient()
        # One 15-minute chunk of three groups, whatever WINDOW_MAX_MINUTES is, so the
        # blocked-chunk path has something to split.
        real = wd.build_chunks
        with mock.patch.object(wd, "build_chunks",
                               lambda groups, pending_ids=None: real(groups, pending_ids, max_minutes=30)):
            agent.diarize()
        return agent

    def test_blocked_chunk_is_retried_group_by_group(self):
        agent = self._run()
        # 1 whole-chunk call (blocked) + 3 single-group calls, one of them blocked again.
        self.assertEqual(agent.client.aio.models.calls, 4)
        self.assertEqual(agent.groups_blocked, 1)
        export = self.db.get_dialogues_export()
        by_group = {}
        for r in export:
            by_group.setdefault(r["Broadcast Time"], []).append(r)
        self.assertEqual([r["Speaker"] for r in by_group["07:05:00"]], ["UNKNOWN"])
        self.assertEqual(by_group["07:05:00"][0]["Block Status"], BlockStatus.WINDOW)
        self.assertEqual([(r["Speaker"], r["Content"], r["Dialogue"]) for r in by_group["07:00:00"]],
                         [("Voiceover", "advert", "Welcome."), ("Presenter", "news", "Buy now.")])
        statuses = {g["group_id"]: g["status"] for g in self.db.get_groups_for_windows()}
        self.assertEqual(set(statuses.values()), {RowStatus.ATTRIBUTED})

    def test_rerun_does_not_duplicate_and_export_tags_content(self):
        self._run()
        for gid in ("g0", "g2"):
            self.db.update_status("grouped", gid, RowStatus.FAILED_A)   # force a redo
        self._run()
        self.assertEqual(len(self.db.get_dialogues_export()), 2 + 1 + 2)
        self.db.build_final_table()
        (window,) = self.db.get_final_export()
        self.assertIn("**Speaker ( Voiceover )** [advert] : Welcome.", window["diarized_dialogue"])
        self.assertIn("news", window["content_mix"])


if __name__ == "__main__":
    unittest.main()
