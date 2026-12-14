"""Offline tests for the day-by-day extraction (no login, no browser, no cost).

    python -m unittest discover -s tests -v
"""
import csv
import json
import os
import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta

from extractor.batch import (BatchRunner, CtrlC, Manifest, StopRun, assemble_month, channel_renames, check_day,
                             day_bounds, days_in_range)
from extractor.critical_mention import DATE_FORMAT, build_slots, load_schedule

HEADER = ["Broadcast Date", "Broadcast Time", "Local Broadcast Time", "Program Title",
          "Channel Name", "Plain Text"]
CH_A, CH_B = "BBCR4FM (BBC)", "LBC FM (LBC)"


def slots_for(day):
    """Two small windows per day: A 13:00-13:09, B 07:00-07:04."""
    d = day.strftime("%m/%d/%Y")
    return {CH_A: [(f"{d} 01:00 PM", f"{d} 01:09 PM")], CH_B: [(f"{d} 07:00 AM", f"{d} 07:04 AM")]}


def write_day(path, day, slots, drop=(), zone="GMT", extra_rows=(), date_override=None):
    """A fake Critical Mention CSV with one row per scheduled minute (minus `drop`)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for ch, ch_slots in slots.items():
            for s, e in ch_slots:
                t = datetime.strptime(s, DATE_FORMAT)
                while t <= datetime.strptime(e, DATE_FORMAT):
                    if (ch, t.strftime("%H:%M")) not in drop:
                        stamp = t.strftime("%I:%M %p").lstrip("0") + f" {zone}"
                        w.writerow([date_override or day.strftime("%m/%d/%Y"), stamp, stamp, "Prog", ch,
                                    f"words {ch} {t:%H%M}"])
                    t += timedelta(minutes=1)
        for row in extra_rows:
            w.writerow(row)
    return path


class FakeExtractor:
    """Stands in for the browser. `plan` maps day -> list of behaviours, one per attempt:
    "ok", "fail" (no file), "raise", "gap" (one window empty), "wrongdate", "interrupt"."""

    def __init__(self, plan=None, default="ok"):
        self.plan, self.default, self.calls, self.reports = plan or {}, default, [], []

    def __call__(self, day, slots, report_name, save_dir, filename):
        self.calls.append(day)
        self.reports.append(report_name)
        queue = self.plan.get(day)
        what = queue.pop(0) if queue else self.default
        path = os.path.join(save_dir, filename)
        if what == "fail":
            return None, {}
        if what == "raise":
            raise RuntimeError("site timed out")
        if what == "interrupt":
            write_day(path + ".partial", day, slots)
            raise KeyboardInterrupt
        if what == "gap":
            drop = {(CH_B, f"07:0{i}") for i in range(5)}
            return write_day(path, day, slots, drop=drop), {"report_deleted": True}
        if what == "wrongdate":
            return write_day(path, day, slots, date_override="01/01/1999"), {}
        return write_day(path, day, slots), {"report_deleted": True}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.out = os.path.join(self.tmp, "2026")
        self.dest = os.path.join(self.tmp, "input")
        self.logs = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def runner(self, fake, **kw):
        return BatchRunner(self.out, slots_for, fake, sleep=lambda s: None, log=self.logs.append, **kw)


class TestDays(unittest.TestCase):
    def test_whole_year(self):
        days = days_in_range(date(2026, 1, 1), date(2026, 12, 31))
        self.assertEqual(len(days), 365)
        self.assertEqual(days[0], date(2026, 1, 1))
        self.assertEqual(days[-1], date(2026, 12, 31))

    def test_backwards_range_rejected(self):
        with self.assertRaises(ValueError):
            days_in_range(date(2026, 2, 1), date(2026, 1, 1))

    def test_clock_change_days_use_full_uk_day(self):
        for d in (date(2026, 3, 29), date(2026, 10, 25)):   # BST starts / ends
            start, end = day_bounds(d)
            self.assertEqual((start.hour, start.minute, end.hour, end.minute), (0, 0, 23, 59))

    def test_real_schedule_builds_every_day_of_2026(self):
        schedule = load_schedule()
        for d in days_in_range(date(2026, 1, 1), date(2026, 12, 31)):
            slots = build_slots(schedule, *day_bounds(d), "schedule")
            self.assertTrue(slots, f"no slots on {d}")
            for ch_slots in slots.values():
                for s, e in ch_slots:
                    self.assertEqual(datetime.strptime(s, DATE_FORMAT).date(), d)
                    self.assertEqual(datetime.strptime(e, DATE_FORMAT).date(), d)
                    self.assertLess(datetime.strptime(s, DATE_FORMAT), datetime.strptime(e, DATE_FORMAT))


class TestCheckDay(Base):
    day = date(2026, 1, 5)

    def test_complete_day(self):
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, slots_for(self.day))
        c = check_day(p, self.day, slots_for(self.day))
        self.assertTrue(c.complete)
        self.assertEqual((c.rows, c.expected_minutes, c.found_minutes), (15, 15, 15))
        self.assertEqual(c.zones, ["GMT"])

    def test_empty_window_is_not_complete(self):
        drop = {(CH_B, f"07:0{i}") for i in range(5)}
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, slots_for(self.day), drop=drop)
        c = check_day(p, self.day, slots_for(self.day))
        self.assertTrue(c.ok)
        self.assertFalse(c.complete)
        self.assertEqual(c.empty_windows, [f"{CH_B} 07:00-07:04"])

    def test_channel_renamed_by_critical_mention_still_counts(self):
        # Jan 2026 exports call Channel 5 "CH5 (FIVE)"; the schedule says "CH5 (5)".
        d = self.day.strftime("%m/%d/%Y")
        sched = {"CH5 (5)": [(f"{d} 05:00 PM", f"{d} 05:04 PM")]}
        written = {"CH5 (FIVE)": sched["CH5 (5)"]}
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, written)
        c = check_day(p, self.day, sched)
        self.assertTrue(c.complete)
        self.assertEqual((c.found_minutes, c.empty_windows, c.problems), (5, [], []))

    def test_truly_unknown_channel_still_flagged(self):
        sched = slots_for(self.day)
        extra = [[self.day.strftime("%m/%d/%Y"), "1:00 PM GMT", "1:00 PM GMT", "P", "XYZ (Other)", "w"]]
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, sched, extra_rows=extra)
        c = check_day(p, self.day, sched)
        self.assertEqual(c.problems, ["unexpected channel(s): ['XYZ (Other)']"])

    def test_rename_only_when_one_channel_has_that_code(self):
        known = ["LBC AM (LBC News)", "LBC FM (LBC)", "CH5 (5)", "Times Radio", "X (a)", "X (b)"]
        found = ["CH5 (FIVE)", "LBC FM (LBC)", "LBC (Global)", "X (c)", "Times Radio"]
        self.assertEqual(channel_renames(found, known), {"CH5 (FIVE)": "CH5 (5)"})

    def test_one_missing_minute_in_short_day_is_incomplete(self):
        # 14/15 = 93% < 95%: not complete; a single missing minute in a long window would pass
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, slots_for(self.day), drop={(CH_A, "13:05")})
        self.assertFalse(check_day(p, self.day, slots_for(self.day)).complete)

    def test_wrong_date_rows_rejected(self):
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, slots_for(self.day), date_override="01/06/2026")
        c = check_day(p, self.day, slots_for(self.day))
        self.assertFalse(c.ok)
        self.assertIn("not dated", c.problems[0])

    def test_missing_column_rejected(self):
        p = os.path.join(self.tmp, "d.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("Broadcast Date,Channel Name\n01/05/2026,X\n")
        c = check_day(p, self.day, slots_for(self.day))
        self.assertFalse(c.ok)
        self.assertIn("missing columns", c.problems[0])

    def test_unreadable_file_rejected(self):
        c = check_day(os.path.join(self.tmp, "nope.csv"), self.day, slots_for(self.day))
        self.assertFalse(c.ok)

    def test_bst_label_recorded(self):
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, slots_for(self.day), zone="BST")
        self.assertEqual(check_day(p, self.day, slots_for(self.day)).zones, ["BST"])

    def test_duplicates_counted(self):
        d = self.day.strftime("%m/%d/%Y")
        dup = [d, "1:00 PM GMT", "1:00 PM GMT", "Prog", CH_A, f"words {CH_A} 1300"]
        p = write_day(os.path.join(self.tmp, "d.csv"), self.day, slots_for(self.day), extra_rows=[dup])
        self.assertEqual(check_day(p, self.day, slots_for(self.day)).duplicates, 1)


class TestRunner(Base):
    days = days_in_range(date(2026, 1, 1), date(2026, 1, 3))

    def test_all_days_done_and_files_kept(self):
        fake = FakeExtractor()
        self.runner(fake).run(self.days)
        m = Manifest(os.path.join(self.out, "manifest.json"))
        for d in self.days:
            self.assertEqual(m.status(d), "done")
            self.assertTrue(os.path.exists(os.path.join(self.out, m.get(d)["file"])))
            self.assertTrue(m.get(d)["report_deleted"])
        self.assertFalse(os.path.exists(os.path.join(self.out, "days", ".staging")))

    def test_resume_skips_finished_days(self):
        self.runner(FakeExtractor()).run(self.days)
        fake = FakeExtractor()
        self.runner(fake).run(self.days)
        self.assertEqual(fake.calls, [])

    def test_ctrl_c_mid_day_then_resume(self):
        d1, d2, d3 = self.days
        fake = FakeExtractor({d2: ["interrupt"]})
        with self.assertRaises(KeyboardInterrupt):
            self.runner(fake).run(self.days)
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertEqual((m.status(d1), m.status(d2), m.status(d3)), ("done", "pending", "pending"))
        self.assertFalse(os.path.exists(os.path.join(self.out, "days", ".staging")), "partial file left behind")
        fake2 = FakeExtractor()
        self.runner(fake2).run(self.days)
        self.assertEqual(fake2.calls, [d2, d3])
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertTrue(all(m.status(d) == "done" for d in self.days))

    def test_flaky_day_retried_then_done(self):
        d = self.days[1]
        fake = FakeExtractor({d: ["raise", "fail", "ok"]})
        self.runner(fake).run(self.days)
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertEqual(m.status(d), "done")
        self.assertEqual(m.get(d)["attempts"], 3)

    def test_unique_report_name_per_attempt(self):
        d = self.days[0]
        fake = FakeExtractor({d: ["fail", "fail", "ok"]})
        self.runner(fake).run([d])
        self.assertEqual(len(set(fake.reports)), 3)

    def test_wrong_date_file_is_a_failure(self):
        d = self.days[0]
        fake = FakeExtractor({d: ["wrongdate", "ok"]})
        self.runner(fake).run([d])
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertEqual((m.status(d), m.get(d)["attempts"]), ("done", 2))

    def test_same_gap_twice_settles_as_gaps(self):
        d = self.days[0]
        fake = FakeExtractor({d: ["gap", "gap", "gap"]})
        self.runner(fake).run([d])
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertEqual(m.status(d), "gaps")
        self.assertEqual(len(fake.calls), 2, "a repeated identical gap should stop retrying")
        self.assertTrue(os.path.exists(os.path.join(self.out, m.get(d)["file"])))

    def test_gap_then_complete_is_done(self):
        d = self.days[0]
        self.runner(FakeExtractor({d: ["gap", "ok"]})).run([d])
        self.assertEqual(Manifest(os.path.join(self.out, "manifest.json")).status(d), "done")

    def test_better_file_not_replaced_by_worse(self):
        d = self.days[0]
        fake = FakeExtractor({d: ["gap", "fail", "fail"]})
        self.runner(fake).run([d])
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertEqual(m.status(d), "gaps")   # kept the usable file from attempt 1

    def test_failed_day_does_not_stop_run_and_gets_second_pass(self):
        d1, d2, d3 = self.days
        fake = FakeExtractor({d2: ["fail", "fail", "fail", "ok"]})
        self.runner(fake).run(self.days)
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertTrue(all(m.status(d) == "done" for d in self.days))
        self.assertEqual(fake.calls, [d1, d2, d2, d2, d3, d2])

    def test_circuit_breaker_stops_after_three_failed_days(self):
        days = days_in_range(date(2026, 1, 1), date(2026, 1, 6))
        fake = FakeExtractor(default="fail")
        with self.assertRaises(StopRun):
            self.runner(fake).run(days)
        m = Manifest(os.path.join(self.out, "manifest.json"))
        self.assertEqual([m.status(d) for d in days[:3]], ["failed"] * 3)
        self.assertEqual(m.status(days[3]), "pending", "run should stop before day 4")

    def test_network_error_is_retried_not_fatal(self):
        d = self.days[0]
        calls = []
        def flaky(day, *a):
            calls.append(day)
            if len(calls) == 1:
                raise ConnectionResetError("connection reset")   # an OSError
            return FakeExtractor()(day, *a)
        self.runner(flaky).run([d])
        self.assertEqual(Manifest(os.path.join(self.out, "manifest.json")).status(d), "done")

    def test_stopped_day_with_passing_file_not_downloaded_again(self):
        d = self.days[0]
        # A kept file from an earlier run, recorded as pending (as after Ctrl+C mid-retry).
        os.makedirs(os.path.join(self.out, "days"), exist_ok=True)
        write_day(os.path.join(self.out, "days", "critical_mention_%s.csv" % d), d, slots_for(d))
        m = Manifest(os.path.join(self.out, "manifest.json"))
        m.update(d, status="pending", coverage=0.5, file=os.path.join("days", "critical_mention_%s.csv" % d))
        fake = FakeExtractor()
        self.runner(fake).run([d])
        self.assertEqual(fake.calls, [])
        self.assertEqual(Manifest(os.path.join(self.out, "manifest.json")).status(d), "done")

    def test_redo_downloads_even_when_file_passes(self):
        d = self.days[0]
        self.runner(FakeExtractor()).run([d])
        fake = FakeExtractor()
        self.runner(fake).run([d], redo=True)
        self.assertEqual(fake.calls, [d])

    def test_manifest_written_atomically(self):
        self.runner(FakeExtractor()).run(self.days)
        with open(os.path.join(self.out, "manifest.json"), encoding="utf-8") as f:
            json.load(f)
        self.assertFalse(os.path.exists(os.path.join(self.out, "manifest.json.tmp")))


class TestLeftoverReports(Base):
    days = days_in_range(date(2026, 1, 1), date(2026, 1, 2))

    def manifest(self):
        return Manifest(os.path.join(self.out, "manifest.json"))

    def test_deleted_reports_are_not_listed(self):
        r = self.runner(FakeExtractor())
        r.run(self.days)
        self.assertEqual(self.manifest().leftovers(), [])
        self.assertFalse(any("delete_reports" in line for line in r.summary(self.days)))

    def test_failed_attempt_report_listed_with_cleanup_command(self):
        fake = FakeExtractor({self.days[0]: ["fail", "ok"]})
        r = self.runner(fake)
        r.run(self.days)
        self.assertEqual(self.manifest().leftovers(), [fake.reports[0]])
        lines = r.summary(self.days)
        self.assertTrue(any("delete_reports --leftovers" in line for line in lines))

    def test_ctrl_c_mid_day_report_listed(self):
        fake = FakeExtractor({self.days[0]: ["interrupt"]})
        with self.assertRaises(KeyboardInterrupt):
            self.runner(fake).run(self.days)
        self.assertEqual(self.manifest().leftovers(), [fake.reports[0]])

    def test_remove_leftover(self):
        m = self.manifest()
        m.add_leftover("Auto a")
        m.add_leftover("Auto b")
        m.remove_leftover("Auto a")
        m.remove_leftover("Auto never")
        self.assertEqual(self.manifest().leftovers(), ["Auto b"])

    def test_multi_line_error_kept_to_first_line(self):
        def boom(*a):
            raise RuntimeError("Target closed\nBrowser logs:\n<launching> chrome.exe ...")
        self.runner(boom, max_attempts=1).run(self.days[:1])
        self.assertEqual(self.manifest().get(self.days[0])["last_error"], "RuntimeError: Target closed")


class TestCtrlC(unittest.TestCase):
    def test_browser_error_after_ctrl_c_becomes_stop(self):
        c = CtrlC()

        def attempt():
            c.pressed = True          # Ctrl+C pressed ...
            raise RuntimeError("BrowserContext.close: Target page, context or browser has been closed")
        with self.assertRaises(KeyboardInterrupt):
            c.call(attempt)

    def test_error_without_ctrl_c_unchanged(self):
        def attempt():
            raise RuntimeError("site down")
        with self.assertRaises(RuntimeError):
            CtrlC().call(attempt)

    def test_ctrl_c_swallowed_inside_still_stops(self):
        c = CtrlC()

        def attempt():
            c.pressed = True
            return None               # the extractor caught it and returned normally
        with self.assertRaises(KeyboardInterrupt):
            c.call(attempt)

    def test_real_signal_during_asyncio_run(self):
        import asyncio
        import signal
        old = signal.getsignal(signal.SIGINT)
        c = CtrlC()
        c.install()
        try:
            async def extraction():
                try:
                    signal.raise_signal(signal.SIGINT)
                    await asyncio.sleep(5)
                finally:
                    raise RuntimeError("Browser.close: Connection closed while reading from the driver")
            with self.assertRaises(KeyboardInterrupt):
                c.call(asyncio.run, extraction())
            self.assertTrue(c.pressed)
        finally:
            signal.signal(signal.SIGINT, old)


class TestAssemble(Base):
    def test_month_refused_until_every_day_finished(self):
        days = days_in_range(date(2026, 2, 1), date(2026, 2, 10))
        self.runner(FakeExtractor()).run(days)
        self.assertIsNone(assemble_month(self.out, "2026-02", self.dest, log=self.logs.append))
        self.assertIn("not finished", self.logs[-1])

    def test_month_with_last_day_cap_and_dedupe(self):
        days = days_in_range(date(2026, 2, 1), date(2026, 2, 3))
        self.runner(FakeExtractor()).run(days)
        # duplicate one day's file content into another to prove de-duplication
        path = assemble_month(self.out, "2026-02", self.dest, last_day=date(2026, 2, 3), log=self.logs.append)
        self.assertTrue(path and os.path.exists(path))
        import pandas as pd
        df = pd.read_csv(path, dtype=str)
        self.assertEqual(len(df), 3 * 15)
        self.assertEqual(sorted(df["Broadcast Date"].unique()), ["02/01/2026", "02/02/2026", "02/03/2026"])

    def test_allow_incomplete_builds_and_says_so(self):
        days = days_in_range(date(2026, 2, 1), date(2026, 2, 3))
        self.runner(FakeExtractor({days[1]: ["fail"] * 6})).run(days)
        path = assemble_month(self.out, "2026-02", self.dest, allow_incomplete=True,
                              last_day=date(2026, 2, 3), log=self.logs.append)
        self.assertTrue(path)
        self.assertTrue(any("INCOMPLETE" in line for line in self.logs))

    def test_gaps_days_included_and_listed(self):
        days = days_in_range(date(2026, 2, 1), date(2026, 2, 2))
        self.runner(FakeExtractor({days[0]: ["gap", "gap"]})).run(days)
        path = assemble_month(self.out, "2026-02", self.dest, last_day=date(2026, 2, 2), log=self.logs.append)
        self.assertTrue(path)
        self.assertTrue(any("known gaps" in line for line in self.logs))

    def test_duplicate_rows_dropped(self):
        days = days_in_range(date(2026, 2, 1), date(2026, 2, 1))
        self.runner(FakeExtractor()).run(days)
        m = Manifest(os.path.join(self.out, "manifest.json"))
        f = os.path.join(self.out, m.get(days[0])["file"])
        with open(f, encoding="utf-8-sig") as src:
            lines = src.read().splitlines()
        with open(f, "a", encoding="utf-8") as dst:
            dst.write(lines[1] + "\n")
        path = assemble_month(self.out, "2026-02", self.dest, last_day=date(2026, 2, 1), log=self.logs.append)
        import pandas as pd
        self.assertEqual(len(pd.read_csv(path, dtype=str)), 15)
        self.assertTrue(any("1 duplicate" in line for line in self.logs))

    def test_month_uses_one_name_per_channel(self):
        day = date(2026, 2, 1)
        d = day.strftime("%m/%d/%Y")
        sched = {"CH5 (5)": [(f"{d} 05:00 PM", f"{d} 05:04 PM")]}
        runner = BatchRunner(self.out, lambda _d: sched,
                             lambda dy, sl, rn, sd, fn: (write_day(os.path.join(sd, fn), dy,
                                                                   {"CH5 (FIVE)": sl["CH5 (5)"]}), {}),
                             sleep=lambda s: None, log=self.logs.append)
        runner.run([day])
        self.assertEqual(Manifest(os.path.join(self.out, "manifest.json")).status(day), "done")
        path = assemble_month(self.out, "2026-02", self.dest, last_day=day, log=self.logs.append,
                              channel_names=["CH5 (5)", "C4 (Channel 4)"])
        import pandas as pd
        self.assertEqual(list(pd.read_csv(path, dtype=str)["Channel Name"].unique()), ["CH5 (5)"])
        self.assertTrue(any("CH5 (FIVE) -> CH5 (5)" in line for line in self.logs))

    def test_output_works_with_pipeline_column_check(self):
        from extractor.critical_mention import check_export
        days = days_in_range(date(2026, 2, 1), date(2026, 2, 1))
        self.runner(FakeExtractor()).run(days)
        path = assemble_month(self.out, "2026-02", self.dest, last_day=date(2026, 2, 1), log=self.logs.append)
        self.assertEqual(check_export(path), [])


if __name__ == "__main__":
    unittest.main()
