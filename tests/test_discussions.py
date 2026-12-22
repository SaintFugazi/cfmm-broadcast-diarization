"""Offline tests for the discussion finder (pipeline/discussions.py): no model is called."""

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from types import SimpleNamespace

from google.genai import types

from pipeline import discussions as d
from utils.results_db import SCHEMA

A = "2026-12-01 06:00:00 TEST (Test)"      # has a keyword hit
B = "2026-12-01 07:00:00 TEST (Test)"      # has none

TURNS = {
    A: [("news", "Newsreader", "Good morning. Here are the headlines.", 0, None),
        ("news", "Host", "A new mosque has opened in the town today.", 1, "Mosque"),
        ("news", "Guest", "Hundreds came to see it open.", 0, None),
        ("advert", "Voice", "Buy our sofas now.", 0, None),
        ("news", "Host", "Now, the Gaza protest in London.", 0, None),
        ("news", "Caller", "The marchers were peaceful.", 0, None)],
    B: [("news", "Host", "The weather is cold.", 0, None),
        ("news", "Host", "Football next.", 0, None)],
}


def make_results(path):
    with closing(sqlite3.connect(path)) as c:
        c.executescript(SCHEMA)
        for w, turns in TURNS.items():
            date, time = w.split(" ")[:2]
            hits = sum(t[3] for t in turns)
            c.execute("INSERT INTO windows (window_id, broadcast_date, start_time, channel_name, "
                      "keyword_hits) VALUES (?, ?, ?, ?, ?)", (w, date, time, "TEST (Test)", hits))
            for i, (content, speaker, text, kw, terms) in enumerate(turns):
                c.execute("INSERT INTO turns (turn_id, window_id, turn_index, broadcast_date, "
                          "broadcast_time, channel_name, speaker, content, text, keyword_hits, "
                          "keyword_terms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          (f"{w}/{i}", w, i, date, time, "TEST (Test)", speaker, content, text, kw,
                           terms))
        c.commit()


def response(payload: dict):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=json.dumps(payload))]),
                                    finish_reason="STOP")],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=50))


def answer(contents: str, gaza_proxy: bool = False) -> dict:
    """A stand-in model: boundaries for a whole programme, verdicts for one discussion."""
    if "THIS IS ONE PART" in contents:          # a long segment sent back to be split again
        return {"discussions": [
            {"start_turn": 1, "kind": "discussion", "title": "Mosque opening", "trigger": "t", "continues": -1},
            {"start_turn": 2, "kind": "discussion", "title": "Crowds", "trigger": "t", "continues": 0}]}
    if "DISCUSSION TITLE:" not in contents:
        if "Good morning" in contents:
            return {"discussions": [
                {"start_turn": 0, "kind": "headlines", "title": "Headlines", "trigger": "t", "continues": -1},
                {"start_turn": 1, "kind": "discussion", "title": "New mosque", "trigger": "t", "continues": -1},
                {"start_turn": 3, "kind": "filler", "title": "Advert", "trigger": "t", "continues": -1},
                {"start_turn": 4, "kind": "discussion", "title": "Gaza protest", "trigger": "t", "continues": -1}]}
        return {"discussions": [{"start_turn": 0, "kind": "discussion", "title": "Weather",
                                 "trigger": "t", "continues": -1}]}
    base = {"reasoning": "r", "via_proxy": False, "stands_in_for": "", "adjacent_topic": "none",
            "confidence": 0.9}
    if "New mosque" in contents:
        return dict(base, relation="direct",
                    evidence=[{"turn": 1, "quote": "A new mosque has opened in the town today."}])
    if "Gaza protest" in contents:
        return dict(base, relation="passing", via_proxy=gaza_proxy,
                    stands_in_for="protesters as a stand-in" if gaza_proxy else "",
                    evidence=[{"turn": 4, "quote": "Now, the Gaza protest in London."}])
    return dict(base, relation="none", evidence=[])


class FakeClient:
    def __init__(self, **kw):
        self.calls = []

        async def generate_content(model, contents, config):
            self.calls.append(contents)
            return response(answer(contents, **kw))

        async def aclose():
            return None

        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content),
                                   aclose=aclose)


class HelpersTest(unittest.TestCase):
    def test_segments_from_drops_bad_starts_and_starts_at_zero(self):
        segs, problems = d.segments_from(
            [{"start_turn": 2}, {"start_turn": 5}, {"start_turn": 4}, {"start_turn": 9}], 10)
        self.assertEqual([(a, b) for a, b, _ in segs], [(0, 4), (5, 8), (9, 9)])
        self.assertEqual(len(problems), 2)

    def test_judge_naming_test_and_flags(self):
        from utils.keywords import load_matcher
        m = load_matcher()
        named = {"relation": "passing", "evidence": [{"quote": "a Muslim councillor said"}]}
        self.assertEqual(d.judge(named, m)["relation"], "passing")
        self.assertEqual(d.judge(named, m)["naming_test"], "ok")
        unnamed = {"relation": "passing", "evidence": [{"quote": "the Gaza march"}]}
        j = d.judge(unnamed, m)
        self.assertEqual((j["relation"], j["naming_test"], j["review_flag"]), ("none", "FAIL", None))
        proxy = dict(unnamed, via_proxy=True, stands_in_for="'Pakistani rape gangs'")
        j = d.judge(proxy, m)
        self.assertEqual((j["relation"], j["naming_test"], j["review_flag"]),
                         ("passing", "proxy", "passing by proxy"))
        ref = {"relation": "reference", "via_proxy": True, "stands_in_for": "x", "evidence": []}
        self.assertEqual(d.judge(ref, m)["review_flag"], "reference")
        direct = {"relation": "direct", "evidence": [{"quote": "Hamas said"}]}
        self.assertEqual(d.judge(direct, m)["naming_test"], "ok")       # an Islamist group names

    def test_keyword_counts(self):
        turns = [{"kw_terms": "Muslim (2), Islam"}, {"kw_terms": None}, {"kw_terms": "Muslim"}]
        self.assertEqual(d.keyword_counts(turns), {"Muslim": 3, "Islam": 1})

    def test_definitions_and_schemas(self):
        sections = d.definition_sections()
        self.assertTrue({"1", "2", "3"} <= set(sections))
        for schema in (d.SEGMENT_SCHEMA, d.CLASSIFY_SCHEMA):
            types.Schema.model_validate(schema)


class FinderRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.results = os.path.join(self.tmp, "r.sqlite")
        self.cache = os.path.join(self.tmp, "cache")
        make_results(self.results)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def finder(self, client, **kw):
        return d.DiscussionFinder(self.results, self.cache, model="gemini-3.1-flash-lite",
                                  client=client, **kw)

    def table(self):
        with closing(sqlite3.connect(self.results)) as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute("SELECT * FROM discussions ORDER BY window_id, seg_index")]

    def test_keyword_scope_runs_only_matching_programmes_and_writes_table(self):
        client = FakeClient()
        f = self.finder(client)
        summary = f.run()
        # 1 boundary call for A only, then headlines + 2 discussions (the advert has no hit).
        self.assertEqual(len(client.calls), 4)
        self.assertEqual((summary["segmented"], summary["classified"], summary["failed"]), (1, 3, 0))
        self.assertGreater(f.cost(), 0)
        f.write(os.path.join(self.tmp, "review.xlsx"), run={"engine": "discussions", "cost_usd": f.cost()})
        rows = self.table()
        self.assertEqual([r["title"] for r in rows], ["Headlines", "New mosque", "Advert", "Gaza protest"])
        mosque, advert, gaza = rows[1], rows[2], rows[3]
        self.assertEqual((mosque["relation"], mosque["start_turn"], mosque["end_turn"]), ("direct", 1, 2))
        self.assertEqual(mosque["quotes_verified"], 1)
        self.assertEqual(mosque["keyword_terms"], "Mosque (1)")
        self.assertIsNone(advert["relation"])                      # filler without a hit
        self.assertEqual((gaza["relation"], gaza["model_relation"], gaza["naming_test"]),
                         ("none", "passing", "FAIL"))
        with closing(sqlite3.connect(self.results)) as c:
            meta = dict(c.execute("SELECT key, value FROM meta").fetchall())
            self.assertEqual(meta["discussions_scope"], "keywords")
            self.assertEqual(c.execute("SELECT engine FROM runs").fetchone()[0], "discussions")
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "review.xlsx")))

    def test_rerun_uses_the_cache(self):
        self.finder(FakeClient()).run()
        again = FakeClient()
        self.assertEqual(self.finder(again).run()["classified"], 0)
        self.assertEqual(again.calls, [])

    def test_changed_definitions_redo_only_classification(self):
        self.finder(FakeClient()).run()
        f = self.finder(FakeClient(gaza_proxy=True))
        f.classify_sha = "changed"
        client = f._client
        summary = f.run()
        self.assertEqual((summary["segmented"], summary["classified"]), (0, 3))
        self.assertEqual(len(client.calls), 3)
        f.write()
        gaza = self.table()[3]
        self.assertEqual((gaza["relation"], gaza["review_flag"]), ("passing", "passing by proxy"))

    def test_all_scope_includes_programmes_without_hits(self):
        client = FakeClient()
        summary = self.finder(client, scope="all").run()
        self.assertEqual((summary["programmes"], summary["segmented"]), (2, 2))

    def test_an_over_long_segment_is_split_again(self):
        client = FakeClient()
        # "New mosque" (T1-T2) is 14 words: over a threshold of 11 words, the others are under.
        with unittest.mock.patch("pipeline.discussions.DISCUSSIONS_RESEGMENT_MINUTES", 11 / d.WPM):
            f = self.finder(client)
            f.run()
        resplits = [c for c in client.calls if "THIS IS ONE PART" in c]
        self.assertEqual(len(resplits), 1)
        self.assertIn("[T1]", resplits[0])
        self.assertNotIn("[T0]", resplits[0])
        f.write()
        rows = self.table()
        self.assertEqual([(r["title"], r["start_turn"], r["end_turn"]) for r in rows],
                         [("Headlines", 0, 0), ("Mosque opening", 1, 1), ("Crowds", 2, 2),
                          ("Advert", 3, 3), ("Gaza protest", 4, 5)])
        self.assertEqual(rows[2]["continues"], None)    # positions from a split are not kept
        rec = json.load(open(os.path.join(self.cache, "step1", d.slug(A) + ".json"), encoding="utf-8"))
        self.assertEqual(rec["resegmented"], [1])

    def test_a_bad_answer_is_retried_then_skipped(self):
        client = FakeClient()

        async def broken(model, contents, config):
            client.calls.append(contents)
            return response({"discussions": []})          # no segments: unusable

        client.aio.models.generate_content = broken
        f = self.finder(client)
        with unittest.mock.patch("pipeline.discussions.asyncio.sleep", new=_no_sleep):
            summary = f.run()
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(len(client.calls), d.DISCUSSIONS_MAX_RETRIES)
        self.assertEqual(f.write(), {"programmes": 0})


async def _no_sleep(*_):
    return None


import unittest.mock  # noqa: E402

if __name__ == "__main__":
    unittest.main()
