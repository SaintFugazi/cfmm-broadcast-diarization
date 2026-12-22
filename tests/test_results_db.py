"""Offline tests for the SQLite results file (utils/results_db.py).

    python -m unittest discover -s tests -v
"""
import os
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing

from config.constants import RowStatus
from utils.db_manager import DatabaseManager
from utils.results_db import write_results_db

LONG = "word " * 8000   # 40,000 characters: more than one Excel cell holds


def _group(gid, time, end, channel="CH", date="2026-12-01"):
    return {"group_id": gid, "broadcast_date": date, "channel_name": channel,
            "broadcast_time": time, "broadcast_end_time": end, "program_id": "P1",
            "program_title": "Prog", "plain_text": "x"}


def _turn(did, gid, time, order, speaker, text, content="news"):
    return {"dialogue_id": did, "group_id": gid, "program_id": "P1", "broadcast_time": time,
            "dialogue": text, "speaker": speaker, "role": "Host", "confidence_score": 0.9,
            "order_index": order, "speaker_type": "journalist", "content": content}


class ResultsDbTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = DatabaseManager(os.path.join(self.tmp, "work.db"))
        # One window of two groups (07:00, 07:05), then a second window at 09:00.
        self.db.insert_grouped([_group("g0", "07:00:00", "07:04:00"),
                                _group("g1", "07:05:00", "07:09:00"),
                                _group("g2", "09:00:00", "09:04:00")])
        self.db.insert_dialogues([
            _turn("d0", "g0", "07:00:00", 0, "Ali", "Good morning."),
            _turn("d1", "g0", "07:00:00", 1, "Voiceover", "Buy now.", content="advert"),
            _turn("d2", "g1", "07:05:00", 0, "Ali Fortescue", LONG),
            _turn("d3", "g2", "09:00:00", 0, "Host", "Later news."),
        ])
        for gid in ("g0", "g1", "g2"):
            self.db.update_status("grouped", gid, RowStatus.ATTRIBUTED)
        self.db.record_run({"finished_at": "2026-12-22T08:34:37+00:00", "engine": "window",
                            "model": "gemini-3.1-flash-lite", "cost_usd": 1.5})
        self.db.build_final_table()
        self.out = os.path.join(self.tmp, "out", "results.sqlite")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _q(self, sql):
        with closing(sqlite3.connect(self.out)) as c:
            return c.execute(sql).fetchall()

    def test_windows_and_turns_are_linked_in_reading_order(self):
        stats = write_results_db(self.db.db_path, self.out, source_file="in.csv")
        self.assertEqual((stats["windows"], stats["turns"], stats["runs"]), (2, 4, 1))
        self.assertEqual(self._q("SELECT window_id, start_time, end_time, n_turns FROM windows "
                                 "ORDER BY start_time"),
                         [("2026-12-01 07:00:00 CH", "07:00:00", "07:09:00", 3),
                          ("2026-12-01 09:00:00 CH", "09:00:00", "09:04:00", 1)])
        self.assertEqual(self._q("SELECT turn_id, turn_index FROM turns "
                                 "WHERE window_id = '2026-12-01 07:00:00 CH' ORDER BY turn_index"),
                         [("d0", 0), ("d1", 1), ("d2", 2)])

    def test_speaker_is_shown_as_the_window_names_it_and_raw_label_is_kept(self):
        write_results_db(self.db.db_path, self.out)
        self.assertEqual(self._q("SELECT speaker, speaker_raw FROM turns WHERE turn_id = 'd0'"),
                         [("Ali Fortescue", "Ali")])

    def test_text_is_never_cut_off(self):
        write_results_db(self.db.db_path, self.out)
        (text,), = self._q("SELECT text FROM turns WHERE turn_id = 'd2'")
        (diarized,), = self._q("SELECT diarized_dialogue FROM windows "
                               "WHERE window_id = '2026-12-01 07:00:00 CH'")
        self.assertEqual(text, LONG)
        self.assertGreater(len(diarized), 32767)

    def test_rewrite_replaces_the_file_and_keeps_run_and_meta(self):
        write_results_db(self.db.db_path, self.out)
        self.db.build_final_table()            # window row ids change on every rebuild...
        write_results_db(self.db.db_path, self.out, source_file="in.csv")
        # ...but the file's ids are stable and nothing is duplicated.
        self.assertEqual(self._q("SELECT count(*) FROM turns"), [(4,)])
        self.assertEqual(self._q("SELECT model, cost_usd FROM runs"),
                         [("gemini-3.1-flash-lite", 1.5)])
        meta = dict(self._q("SELECT key, value FROM meta"))
        self.assertEqual((meta["schema_version"], meta["source_file"]), ("1", "in.csv"))
        self.assertFalse(os.path.exists(self.out + ".tmp"))

    def test_monthly_files_combine_without_id_clashes(self):
        a = os.path.join(self.tmp, "a.sqlite")
        write_results_db(self.db.db_path, a)
        other = DatabaseManager(os.path.join(self.tmp, "work2.db"))
        other.insert_grouped([_group("h0", "07:00:00", "07:04:00", date="2026-11-30")])
        other.insert_dialogues([_turn("e0", "h0", "07:00:00", 0, "Host", "Earlier.")])
        other.build_final_table()
        write_results_db(other.db_path, self.out)
        with closing(sqlite3.connect(self.out)) as c:
            c.execute("ATTACH DATABASE ? AS a", (a,))
            c.execute("INSERT INTO windows SELECT * FROM a.windows")
            c.execute("INSERT INTO turns SELECT * FROM a.turns")
            self.assertEqual(c.execute("SELECT count(*) FROM turns").fetchone(), (5,))

    def test_empty_group_has_no_turns_and_ends_the_window(self):
        # A group with no text between two with turns: it is left out, and the silence
        # splits the window just as any other gap does.
        db = DatabaseManager(os.path.join(self.tmp, "work3.db"))
        db.insert_grouped([_group("g0", "07:00:00", "07:04:00"),
                           dict(_group("g1", "07:05:00", "07:09:00"), plain_text="  "),
                           _group("g2", "07:10:00", "07:14:00")])
        db.insert_dialogues([_turn("d0", "g0", "07:00:00", 0, "Ali", "Good morning."),
                             _turn("d1", "g2", "07:10:00", 0, "Ali", "Welcome back.")])
        db.set_status_many(["g0", "g2"], RowStatus.ATTRIBUTED)
        db.set_status_many(["g1"], RowStatus.EMPTY)
        db.build_final_table()
        stats = write_results_db(db.db_path, self.out)
        self.assertEqual((stats["windows"], stats["turns"]), (2, 2))
        self.assertEqual(self._q("SELECT start_time, end_time, n_turns FROM windows ORDER BY 1"),
                         [("07:00:00", "07:04:00", 1), ("07:10:00", "07:14:00", 1)])
        self.assertEqual(self._q("SELECT count(*) FROM turns WHERE group_id = 'g1'"), [(0,)])


if __name__ == "__main__":
    unittest.main()
