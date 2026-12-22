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

    def test_group_with_no_text_is_skipped_not_failed(self):
        self.db.insert_grouped([group("e0", "07:15:00", "   ", end="07:19:00"),
                                group("e1", "07:20:00", " >> ", end="07:24:00")])
        self.db.update_status("grouped", "e0", RowStatus.PUNCTUATED)
        self.db.update_status("grouped", "e1", RowStatus.FAILED_A)   # failed on an older run
        agent = self._run()
        self.assertEqual(agent.client.aio.models.calls, 4)           # as without the empty groups
        self.assertEqual((agent.groups_empty, agent.chunks_failed), (2, 0))
        statuses = {g["group_id"]: g["status"] for g in self.db.get_groups_for_windows()}
        self.assertEqual((statuses["e0"], statuses["e1"]), (RowStatus.EMPTY, RowStatus.EMPTY))
        # A rerun has nothing left to do: no call, no retry of the empty groups.
        again = self._run()
        self.assertEqual(again.client.aio.models.calls, 0)
        # They have no turns, and the export is built without them.
        self.db.build_final_table()
        (window,) = self.db.get_final_export()
        self.assertEqual(window["broadcast_time"], "07:00:00 - 07:14:00")
        self.assertEqual({r["Broadcast Time"] for r in self.db.get_dialogues_export()},
                         {"07:00:00", "07:05:00", "07:10:00"})


# ------------------------------------------------------------------------------------------ #
# Batch mode with a fake Batch API
# ------------------------------------------------------------------------------------------ #
class _FakeBatchClient(_FakeClient):
    """A Batch API that answers every request with one turn per unit, or a job that fails."""

    def __init__(self, state="JOB_STATE_SUCCEEDED"):
        super().__init__()
        self.state = state
        self.jobs_created = 0
        self.requests = []
        self.files = SimpleNamespace(upload=self._upload, download=self._download)
        self.batches = SimpleNamespace(create=self._create, get=lambda name: self._job())

    def _job(self):
        return SimpleNamespace(name="batches/1", state=SimpleNamespace(name=self.state),
                               dest=SimpleNamespace(file_name="files/out"), error="quota")

    def _upload(self, file, config):
        with open(file, encoding="utf-8") as f:
            self.requests = [json.loads(line) for line in f]
        return SimpleNamespace(name="files/in")

    def _create(self, model, src, config):
        self.jobs_created += 1
        return self._job()

    def _download(self, file):
        lines = []
        for item in self.requests:
            text = item["request"]["contents"][0]["parts"][0]["text"].split("--- TRANSCRIPT", 1)[1]
            n = sum(1 for line in text.splitlines() if line.startswith("["))
            body = json.dumps({
                "speakers": [{"id": 1, "name": "Presenter", "speaker_type": "live"}],
                "turns": [{"start": i, "end": i, "speaker_id": 1, "confidence": 0.9,
                           "content": "news"} for i in range(1, n + 1)]})
            lines.append(json.dumps({"key": item["key"], "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": body}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10}}}))
        return "\n".join(lines).encode("utf-8")


class _CountingDb:
    """Counts the connections (one commit each, at most) a piece of work opens."""

    def __init__(self, db):
        from contextlib import contextmanager
        self.opened = 0
        real = db.get_connection

        @contextmanager
        def counted():
            self.opened += 1
            with real() as conn:
                yield conn
        self._db, self._real = db, real
        db.get_connection = counted

    def restore(self):
        self._db.get_connection = self._real


class BatchAgentTest(unittest.TestCase):
    N = 7

    def setUp(self):
        from utils.db_manager import DatabaseManager
        self.tmp = tempfile.mkdtemp()
        self.db = DatabaseManager(os.path.join(self.tmp, "t.db"))
        rows = [group(f"g{i}", f"07:{i * 5:02d}:00", f"Hello {i}. Goodbye {i}.",
                      end=f"07:{i * 5 + 4:02d}:00") for i in range(self.N)]
        self.db.insert_grouped(rows)
        self.db.set_status_many([r["group_id"] for r in rows], RowStatus.PUNCTUATED)
        os.environ.setdefault("GOOGLE_API_KEY", "offline-test")
        self.state = self.db.db_path + ".batch.json"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _agent(self, client):
        from pipeline.window_diarize import ModelSettings, WindowDiarizationAgent
        agent = WindowDiarizationAgent(self.db, batch=True,
                                       settings=ModelSettings("gemini-3.1-flash-lite", ""))
        agent.client = client
        return agent

    def _statuses(self):
        return [g["status"] for g in self.db.get_groups_for_windows()]

    def test_results_are_stored_in_few_transactions(self):
        client = _FakeBatchClient()
        agent = self._agent(client)
        counter = _CountingDb(self.db)
        try:
            agent.diarize()
        finally:
            counter.restore()
        self.assertEqual(self._statuses(), [RowStatus.ATTRIBUTED] * self.N)
        self.assertEqual(len(self.db.get_dialogues_export()), 2 * self.N)
        self.assertEqual((agent.chunks_done, agent.turns_total), (self.N, 2 * self.N))
        self.assertEqual(client.aio.models.calls, 0)                 # nothing went to realtime
        # One read of the groups and one write for all seven chunks, not one write each.
        self.assertEqual(counter.opened, 2)
        self.assertFalse(os.path.exists(self.state))
        self.assertFalse(os.path.exists(self.state + ".results.jsonl"))

    def test_stop_while_storing_then_rerun_uses_the_same_results(self):
        import pipeline.window_diarize as wd
        from unittest import mock
        client = _FakeBatchClient()
        real = self.db.replace_dialogues_many
        calls = []

        def stop_on_third(items, **kw):
            calls.append(len(items))
            if len(calls) == 3:
                raise KeyboardInterrupt()
            return real(items, **kw)

        with mock.patch.object(wd, "PERSIST_EVERY", 2), \
                mock.patch.object(self.db, "replace_dialogues_many", stop_on_third):
            with self.assertRaises(KeyboardInterrupt):
                self._agent(client).diarize()
        # Two transactions of two chunks were kept; the other three groups still wait.
        self.assertEqual(self._statuses().count(RowStatus.ATTRIBUTED), 4)
        self.assertEqual(len(self.db.get_dialogues_export()), 8)
        self.assertTrue(os.path.exists(self.state + ".results.jsonl"))

        agent = self._agent(client)
        agent.diarize()
        self.assertEqual(client.jobs_created, 1)                     # no second job, no second bill
        self.assertEqual(client.aio.models.calls, 0)
        self.assertEqual(agent.chunks_done, 3)
        self.assertEqual(self._statuses(), [RowStatus.ATTRIBUTED] * self.N)
        export = self.db.get_dialogues_export()
        self.assertEqual(len(export), 2 * self.N)
        self.assertEqual(len({(r["Broadcast Time"], r["Dialogue"]) for r in export}), 2 * self.N)
        self.assertFalse(os.path.exists(self.state))

    def test_failed_job_stops_instead_of_paying_realtime(self):
        client = _FakeBatchClient(state="JOB_STATE_FAILED")
        with self.assertRaises(RuntimeError):
            self._agent(client).diarize()
        self.assertEqual(client.aio.models.calls, 0)
        self.assertEqual(self._statuses(), [RowStatus.PUNCTUATED] * self.N)
        self.assertFalse(os.path.exists(self.state))                 # the next run resubmits

    def test_new_groups_get_a_new_job_not_stale_results(self):
        from utils.gemini_calls import run_batch
        import logging
        client = _FakeBatchClient()
        req = lambda k: (k, {"contents": [{"parts": [{"text": "--- TRANSCRIPT\n[1] x"}]}]})
        run_batch(client, "m", [req("a"), req("b")], self.state, logging.getLogger("t"))
        self.assertEqual(client.jobs_created, 1)
        run_batch(client, "m", [req("b")], self.state, logging.getLogger("t"))          # subset
        self.assertEqual(client.jobs_created, 1)
        got = run_batch(client, "m", [req("b"), req("c")], self.state, logging.getLogger("t"))
        self.assertEqual(client.jobs_created, 2)
        self.assertEqual(set(got), {"b", "c"})


# ------------------------------------------------------------------------------------------ #
# Orchestrator steps that only write locally: punctuation gate, boundary stitching
# ------------------------------------------------------------------------------------------ #
def _pipeline(db):
    """A DiarizationPipeline around `db` without reading a CSV."""
    from pipeline.orchestrator import DiarizationPipeline
    p = object.__new__(DiarizationPipeline)
    p.db = db
    p.sent_to_llm = []
    p._punctuate = lambda rows: p.sent_to_llm.extend(r["group_id"] for r in rows)
    return p


class PunctuationGateDbTest(unittest.TestCase):
    def setUp(self):
        from utils.db_manager import DatabaseManager
        self.tmp = tempfile.mkdtemp()
        self.db = DatabaseManager(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rows(self):
        with self.db.get_connection() as conn:
            return {r["group_id"]: dict(r) for r in conn.execute("SELECT * FROM grouped")}

    def test_gate_sorts_groups_without_a_model_call(self):
        self.db.insert_grouped([group("ok", "07:00:00", PUNCTUATED),
                                group("raw", "07:05:00", UNPUNCTUATED),
                                group("blank", "07:10:00", ""),
                                group("spaces", "07:15:00", "  \n "),
                                group("old", "07:20:00", UNPUNCTUATED)])
        self.db.update_status("grouped", "old", RowStatus.FAILED_P)
        p = _pipeline(self.db)
        p._punctuation_gate()
        rows = self._rows()
        self.assertEqual({k: v["status"] for k, v in rows.items()},
                         {"ok": RowStatus.PUNCTUATED, "raw": RowStatus.PENDING,
                          "blank": RowStatus.EMPTY, "spaces": RowStatus.EMPTY,
                          "old": RowStatus.FAILED_P})
        self.assertEqual((rows["ok"]["plain_text"], rows["ok"]["punctuation_source"]),
                         (PUNCTUATED, "source"))
        self.assertIsNone(rows["blank"]["punctuation_source"])
        self.assertEqual(p.sent_to_llm, ["raw", "old"])
        # Empty groups are not looked at again.
        p.sent_to_llm.clear()
        self.db.update_status("grouped", "raw", RowStatus.PUNCTUATED)
        self.db.update_status("grouped", "old", RowStatus.PUNCTUATED)
        p._punctuation_gate()
        self.assertEqual(p.sent_to_llm, [])
        self.assertEqual(self._rows()["blank"]["status"], RowStatus.EMPTY)

    def test_gate_writes_do_not_grow_with_the_number_of_groups(self):
        self.db.insert_grouped([group(f"g{i}", "07:00:00", PUNCTUATED, channel=f"C{i}")
                                for i in range(300)])
        counter = _CountingDb(self.db)
        try:
            _pipeline(self.db)._punctuation_gate()
        finally:
            counter.restore()
        self.assertLessEqual(counter.opened, 4)      # was two connections and commits per group
        self.assertEqual({r["status"] for r in self._rows().values()}, {RowStatus.PUNCTUATED})

    def test_lookup_indexes_exist(self):
        with self.db.get_connection() as conn:
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            plan = " ".join(r[3] for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM dialogues WHERE group_id = 'x' "
                "ORDER BY order_index DESC LIMIT 1"))
        self.assertLessEqual({"dialogues_group", "grouped_status"}, names)
        self.assertIn("dialogues_group", plan)
        self.assertNotIn("TEMP B-TREE", plan)


def _d(gid, order, speaker, text, time, content="news"):
    return {"dialogue_id": f"{gid}-{order}", "group_id": gid, "program_id": "P1",
            "broadcast_time": time, "dialogue": text, "speaker": speaker, "role": None,
            "confidence_score": 0.9, "order_index": order, "content": content}


class StitchTest(unittest.TestCase):
    def setUp(self):
        from utils.db_manager import DatabaseManager
        self.tmp = tempfile.mkdtemp()
        self.db = DatabaseManager(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _load(self, times, turns):
        ids = [f"g{i}" for i in range(len(times))]
        self.db.insert_grouped([group(g, t, "Some text.", end=t) for g, t in zip(ids, times)])
        self.db.set_status_many(ids, RowStatus.ATTRIBUTED)
        self.db.insert_dialogues([_d(*t) for t in turns])

    def _turns(self):
        return [(r["Broadcast Time"], r["Speaker"], r["Dialogue"])
                for r in self.db.get_dialogues_export()]

    def test_same_speaker_joins_across_a_group_edge_once(self):
        self._load(["07:00:00", "07:05:00"],
                   [("g0", 0, "Ann", "One.", "07:00:00"), ("g0", 1, "Bob", "Two", "07:00:00"),
                    ("g1", 0, "bob", "three.", "07:05:00"), ("g1", 1, "Bob", "Four.", "07:05:00")])
        p = _pipeline(self.db)
        p._stitch_boundaries()
        want = [("07:00:00", "Ann", "One."), ("07:00:00", "Bob", "Two three."),
                ("07:05:00", "Bob", "Four.")]
        self.assertEqual(self._turns(), want)
        p._stitch_boundaries()                       # a rerun must not pull "Four." across too
        self.assertEqual(self._turns(), want)

    def test_no_join_across_a_break_or_a_change_of_content(self):
        self._load(["07:00:00", "13:00:00", "13:05:00"],
                   [("g0", 0, "Presenter", "Morning.", "07:00:00"),
                    ("g1", 0, "Presenter", "Afternoon.", "13:00:00"),
                    ("g2", 0, "Presenter", "Buy now.", "13:05:00", "advert")])
        _pipeline(self.db)._stitch_boundaries()
        self.assertEqual(len(self._turns()), 3)

    def test_many_joins_use_one_connection_and_survive_a_stop(self):
        import pipeline.orchestrator as orch
        from unittest import mock
        n = 12
        times = [f"07:{i * 5:02d}:00" for i in range(n)]
        turns = []
        for i, t in enumerate(times):                # X ends each group and starts the next
            turns += [(f"g{i}", 0, "X", f"a{i}", t), (f"g{i}", 1, f"S{i}", f"b{i}", t),
                      (f"g{i}", 2, "X", f"c{i}", t)]
        self._load(times, turns)

        # Stop after the 5th merge: the 4 committed ones stay, the 5th is rolled back whole.
        real = self.db.merge_boundary_dialogues
        seen = []

        def stop_on_fifth(*a, **kw):
            real(*a, **kw)
            seen.append(1)
            if len(seen) == 5:
                raise KeyboardInterrupt()

        with mock.patch.object(orch, "STITCH_COMMIT_EVERY", 2), \
                mock.patch.object(self.db, "merge_boundary_dialogues", stop_on_fifth):
            with self.assertRaises(KeyboardInterrupt):
                _pipeline(self.db)._stitch_boundaries()
        self.assertEqual(len(self._turns()), 3 * n - 4)

        counter = _CountingDb(self.db)
        try:
            _pipeline(self.db)._stitch_boundaries()
        finally:
            counter.restore()
        self.assertEqual(counter.opened, 2)          # the group list, then one for all the work
        got = self._turns()
        self.assertEqual(len(got), 3 * n - (n - 1))
        text = " ".join(t[2] for t in got)
        self.assertEqual(text, " ".join(f"a{i} b{i} c{i}" for i in range(n)))   # nothing lost or doubled

    def test_group_stitched_away_does_not_cut_the_window(self):
        # g1 is one turn by the same speaker: stitching moves it into g0 and leaves g1 bare.
        self._load(["07:00:00", "07:05:00", "07:10:00", "07:15:00"],
                   [("g0", 0, "Ann", "One.", "07:00:00"), ("g1", 0, "Ann", "Two.", "07:05:00"),
                    ("g2", 0, "Bob", "Three.", "07:10:00"), ("g3", 0, "Bob", "Four.", "07:15:00")])
        _pipeline(self.db)._stitch_boundaries()
        self.db.build_final_table()
        (window,) = self.db.get_final_export()
        self.assertEqual(window["broadcast_time"], "07:00:00 - 07:15:00")
        self.assertEqual(window["n_segments"], 2)
        self.assertIn("One. Two.", window["stitched_dialogue"])

    def test_run_that_called_no_model_is_not_recorded(self):
        p = _pipeline(self.db)
        p.run_info, p.stage_costs = {"engine": "window"}, {"window_diarization": (0, 0, 0.0)}
        p.total_input_tokens = p.total_output_tokens = 0
        p._record_run()
        with self.db.get_connection() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
