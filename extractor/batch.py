"""Day-by-day extraction over a long range (e.g. all of 2026), built to survive failures.

Each day is one unit of work: one Critical Mention report, one CSV, checked before it
counts. Progress lives in a manifest (manifest.json), so a stopped run resumes where it
left off. This module has no browser code: the extractor is passed in as a function,
which lets the tests drive it with fakes.

Day statuses in the manifest:
    pending  not done yet (or interrupted mid-day)
    done     file saved and checked: coverage >= DONE_COVERAGE, no empty window
    gaps     file saved and checked, but some minutes are missing, the same on two
             attempts in a row: treated as Critical Mention simply not having them
    failed   no usable file after every attempt (retried in the second pass)
    no_schedule   nothing scheduled that day
"""
import json
import os
import re
import shutil
import signal
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Dict, Iterable, List, Optional

import pandas as pd

from utils.csv_loader import REQUIRED_COLUMNS

DONE_COVERAGE = 0.95        # share of scheduled minutes needed for "done"
STABLE_DELTA = 0.005        # two attempts within this coverage of each other = stable answer
FINISHED = ("done", "gaps", "no_schedule")
DATE_FORMAT = "%m/%d/%Y %I:%M %p"
_TIME_RE = re.compile(r"(\d{1,2}:\d{2}\s(?:AM|PM))\s*([A-Z]{2,4})?")


# ── Days ──────────────────────────────────────────────────────────────────────

def days_in_range(first: date, last: date) -> List[date]:
    if last < first:
        raise ValueError("--to is before --from")
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def day_bounds(day: date):
    """00:00 -> 23:59 of that day, UK time (as extract.py uses)."""
    return datetime(day.year, day.month, day.day, 0, 0), datetime(day.year, day.month, day.day, 23, 59)


def day_filename(day: date) -> str:
    return f"critical_mention_{day:%Y-%m-%d}.csv"


def month_filename(month: str) -> str:
    return f"critical_mention_{month}.csv"


# ── Manifest ──────────────────────────────────────────────────────────────────

class Manifest:
    """manifest.json: the status of every day. Saved after every change, atomically
    (written to a temporary file, then swapped in), so a crash never leaves it half-written."""

    def __init__(self, path: str):
        self.path = path
        self.data = {"version": 1, "days": {}}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    def get(self, day: date) -> dict:
        return self.data["days"].get(day.isoformat(), {"status": "pending", "attempts": 0})

    def status(self, day: date) -> str:
        return self.get(day)["status"]

    def update(self, day: date, **fields):
        entry = self.get(day)
        entry.update(fields, updated=datetime.now().isoformat(timespec="seconds"))
        self.data["days"][day.isoformat()] = entry
        self.save()

    # Reports created in Critical Mention but not (yet) confirmed deleted.
    def leftovers(self) -> List[str]:
        return list(self.data.get("leftover_reports", []))

    def add_leftover(self, name: str):
        self.data.setdefault("leftover_reports", []).append(name)
        self.save()

    def remove_leftover(self, name: str):
        names = self.data.get("leftover_reports", [])
        if name in names:
            names.remove(name)
            self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)


# ── Checking one day's CSV ────────────────────────────────────────────────────

@dataclass
class DayCheck:
    ok: bool                      # file is usable (columns present, rows are that day's)
    rows: int = 0
    expected_minutes: int = 0
    found_minutes: int = 0
    empty_windows: List[str] = field(default_factory=list)
    duplicates: int = 0
    zones: List[str] = field(default_factory=list)   # time-zone labels seen, e.g. ["GMT"]
    problems: List[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        return self.found_minutes / self.expected_minutes if self.expected_minutes else 1.0

    @property
    def complete(self) -> bool:
        return self.ok and self.coverage >= DONE_COVERAGE and not self.empty_windows


def read_export(path: str) -> pd.DataFrame:
    # Everything as text, so nothing is reformatted when days are merged later.
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def call_sign(channel: str) -> str:
    """'CH5 (FIVE)' -> 'CH5'. The part before the brackets is the station's code."""
    return channel.split(" (")[0].strip()


def channel_renames(found: Iterable[str], known: Iterable[str]) -> Dict[str, str]:
    """{name in the export: schedule name} for channels Critical Mention labels differently.

    Critical Mention's display names change over time (Channel 5 was 'CH5 (FIVE)' in
    January 2026 and 'CH5 (5)' by December), but the code before the brackets stays.
    A name is mapped only when exactly one scheduled channel has its code.
    """
    known = set(known)
    by_sign: Dict[str, List[str]] = {}
    for name in known:
        by_sign.setdefault(call_sign(name), []).append(name)
    renames = {}
    for name in set(found) - known:
        match = by_sign.get(call_sign(name), [])
        if len(match) == 1:
            renames[name] = match[0]
    return renames


def check_day(path: str, day: date, slots: Dict[str, list]) -> DayCheck:
    """Check one day's CSV against that day's search slots."""
    try:
        df = read_export(path)
    except Exception as e:
        return DayCheck(ok=False, problems=[f"cannot read CSV: {e}"])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return DayCheck(ok=False, rows=len(df), problems=[f"missing columns: {missing}"])

    result = DayCheck(ok=True, rows=len(df), duplicates=int(df.duplicated().sum()))

    dates = pd.to_datetime(df["Broadcast Date"], format="%m/%d/%Y", errors="coerce")
    wrong = int((dates.dt.date != day).sum())
    if wrong:
        result.ok = False
        result.problems.append(f"{wrong} row(s) not dated {day:%m/%d/%Y}")

    times = df["Broadcast Time"].str.extract(_TIME_RE)
    result.zones = sorted(z for z in times[1].dropna().unique() if z)
    stamps = pd.to_datetime(df["Broadcast Date"] + " " + times[0], format=DATE_FORMAT, errors="coerce")

    renames = channel_renames(df["Channel Name"], slots)
    channels = df["Channel Name"].replace(renames)
    unexpected = sorted(set(channels) - set(slots))
    if unexpected:
        result.problems.append(f"unexpected channel(s): {unexpected}")

    have = {}
    for channel, stamp in zip(channels, stamps):
        if pd.notna(stamp):
            have.setdefault(channel, set()).add(stamp)
    for channel, ch_slots in slots.items():
        for s, e in ch_slots:
            want = pd.date_range(datetime.strptime(s, DATE_FORMAT), datetime.strptime(e, DATE_FORMAT), freq="min")
            got = sum(1 for m in want if m in have.get(channel, ()))
            result.expected_minutes += len(want)
            result.found_minutes += got
            if got == 0:
                result.empty_windows.append(f"{channel} {want[0]:%H:%M}-{want[-1]:%H:%M}")
    return result


# ── Running the days ──────────────────────────────────────────────────────────

class CtrlC:
    """Makes one Ctrl+C stop the run cleanly.

    On Windows, Ctrl+C also closes the browser, and the browser's "target closed" error can
    arrive before Python's KeyboardInterrupt. That looked like a site failure: the attempt
    was retried after a 60 s wait and a second Ctrl+C was needed. This remembers the press
    and turns whatever error follows into a KeyboardInterrupt.
    """

    def __init__(self):
        self.pressed = False

    def install(self):
        signal.signal(signal.SIGINT, self._handler)

    def _handler(self, signum, frame):
        self.pressed = True
        raise KeyboardInterrupt

    def call(self, fn, *args, **kwargs):
        try:
            result = fn(*args, **kwargs)
        except BaseException:
            if self.pressed:
                raise KeyboardInterrupt from None
            raise
        if self.pressed:
            raise KeyboardInterrupt
        return result


class StopRun(Exception):
    """Raised to stop the whole run (e.g. too many failed days in a row)."""


# extract_fn(day, slots, report_name, save_dir, filename) -> (csv_path or None, info dict)
ExtractFn = Callable[[date, Dict[str, list], str, str, str], tuple]


class BatchRunner:
    def __init__(self, out_dir: str, schedule_slots: Callable[[date], Dict[str, list]],
                 extract_fn: ExtractFn, max_attempts: int = 3,
                 retry_waits=(60, 300, 900), stop_after_failures: int = 3,
                 sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print):
        self.out_dir = out_dir
        self.days_dir = os.path.join(out_dir, "days")
        self.staging_dir = os.path.join(out_dir, "days", ".staging")
        self.manifest = Manifest(os.path.join(out_dir, "manifest.json"))
        self.schedule_slots = schedule_slots
        self.extract_fn = extract_fn
        self.max_attempts = max_attempts
        self.retry_waits = list(retry_waits)
        self.stop_after_failures = stop_after_failures
        self.sleep = sleep
        self.log = log
        self.consecutive_failures = 0

    # one attempt ----------------------------------------------------------
    def _attempt(self, day: date, slots, attempt_no: int):
        """Extract once into a clean staging folder. Returns (path, check, info) or raises."""
        if os.path.isdir(self.staging_dir):
            shutil.rmtree(self.staging_dir)
        os.makedirs(self.staging_dir)
        report_name = f"Auto {day:%Y-%m-%d} {datetime.now():%H%M%S}-{attempt_no}"
        # Recorded first, so a report survives in the list even if the run is killed mid-day.
        self.manifest.add_leftover(report_name)
        path, info = self.extract_fn(day, slots, report_name, self.staging_dir, day_filename(day))
        info = info or {}
        info["report_name"] = report_name
        if info.get("report_deleted"):
            self.manifest.remove_leftover(report_name)
        if not path or not os.path.exists(path):
            return None, None, info
        return path, check_day(path, day, slots), info

    def _keep(self, day: date, staged: str) -> str:
        """Move a checked file into days/, replacing any earlier attempt."""
        os.makedirs(self.days_dir, exist_ok=True)
        final = os.path.join(self.days_dir, day_filename(day))
        os.replace(staged, final)
        return final

    # one day --------------------------------------------------------------
    def run_day(self, day: date, reuse_kept: bool = True) -> str:
        slots = self.schedule_slots(day)
        if not slots:
            self.manifest.update(day, status="no_schedule")
            return "no_schedule"

        entry = self.manifest.get(day)
        previous_coverage = entry.get("coverage")
        attempts = entry.get("attempts", 0)

        # A file kept from an earlier, stopped run may pass now (e.g. after a checker fix):
        # if so, use it instead of downloading the day again.
        kept = os.path.join(self.out_dir, entry["file"]) if entry.get("file") else None
        if reuse_kept and kept and os.path.exists(kept):
            check = check_day(kept, day, slots)
            if check.complete:
                self.manifest.update(day, status="done", rows=check.rows, coverage=round(check.coverage, 4),
                                     expected_minutes=check.expected_minutes, found_minutes=check.found_minutes,
                                     empty_windows=check.empty_windows, duplicates=check.duplicates,
                                     zones=check.zones, problems=check.problems)
                self.log(f"[DAY] {day} done: file from an earlier run passes the check "
                         f"({check.rows} rows, coverage {check.coverage:.1%}); not downloaded again")
                self.consecutive_failures = 0
                return "done"

        self.manifest.update(day, status="pending")

        for i in range(self.max_attempts):
            attempts += 1
            started = time.time()
            self.log(f"[DAY] {day} attempt {i + 1}/{self.max_attempts}")
            try:
                path, check, info = self._attempt(day, slots, attempts)
            except Exception as e:   # counted and retried; the circuit breaker catches persistent ones
                first_line = (str(e).strip().splitlines() or [""])[0]   # drop multi-line browser logs
                path, check, info = None, None, {"error": f"{type(e).__name__}: {first_line}"}
            minutes = round((time.time() - started) / 60, 1)

            if check is not None and check.ok:
                fields = dict(attempts=attempts, rows=check.rows, coverage=round(check.coverage, 4),
                              expected_minutes=check.expected_minutes, found_minutes=check.found_minutes,
                              empty_windows=check.empty_windows, duplicates=check.duplicates,
                              zones=check.zones, problems=check.problems, minutes=minutes,
                              report_deleted=info.get("report_deleted"),
                              failed_windows=len(info.get("failed_windows") or []))
                stable = (previous_coverage is not None
                          and abs(check.coverage - previous_coverage) <= STABLE_DELTA)
                if check.complete or stable:
                    status = "done" if check.complete else "gaps"
                    fields["file"] = os.path.relpath(self._keep(day, path), self.out_dir)
                    self.manifest.update(day, status=status, **fields)
                    self.log(f"[DAY] {day} {status}: {check.rows} rows, coverage {check.coverage:.1%}"
                             + (f", empty: {check.empty_windows}" if check.empty_windows else ""))
                    self.consecutive_failures = 0
                    return status
                # Usable but incomplete: keep it if it is the best so far, then try again to
                # see whether more arrives (or the same gaps come back, which settles it).
                best = self.manifest.get(day).get("coverage")
                if best is None or not self.manifest.get(day).get("file") or check.coverage >= best:
                    fields["file"] = os.path.relpath(self._keep(day, path), self.out_dir)
                    self.manifest.update(day, status="pending", **fields)
                else:
                    os.remove(path)
                    self.manifest.update(day, status="pending", attempts=attempts)
                previous_coverage = check.coverage
                self.log(f"[DAY] {day} incomplete: coverage {check.coverage:.1%}, "
                         f"empty windows {len(check.empty_windows)}; retrying to confirm")
            else:
                reason = (check.problems if check is not None else None) or info.get("error") or "no file downloaded"
                self.manifest.update(day, attempts=attempts, last_error=str(reason), minutes=minutes)
                self.log(f"[DAY] {day} attempt failed: {reason}")

            if i + 1 < self.max_attempts:
                wait = self.retry_waits[min(i, len(self.retry_waits) - 1)]
                self.log(f"[DAY] waiting {wait}s before retrying {day}")
                self.sleep(wait)

        # Out of attempts. A usable-but-incomplete file still counts, as gaps.
        entry = self.manifest.get(day)
        if entry.get("file") and os.path.exists(os.path.join(self.out_dir, entry["file"])):
            self.manifest.update(day, status="gaps")
            self.consecutive_failures = 0
            return "gaps"
        self.manifest.update(day, status="failed")
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.stop_after_failures:
            raise StopRun(f"{self.consecutive_failures} days in a row failed (last: {day}). This usually "
                          "means a problem affecting every day: login, a Critical Mention site change, "
                          "or access being blocked. Fix it, then rerun the same command to resume.")
        return "failed"

    # many days ------------------------------------------------------------
    def run(self, days: List[date], redo: bool = False) -> Dict[str, str]:
        results = {}
        todo = [d for d in days if redo or self.manifest.status(d) not in FINISHED]
        self.log(f"[RUN] {len(days)} day(s) in range, {len(days) - len(todo)} already finished, {len(todo)} to do")
        try:
            for day in todo:
                results[day.isoformat()] = self.run_day(day, reuse_kept=not redo)
            retry = [d for d in todo if self.manifest.status(d) == "failed"]
            if retry:
                self.log(f"[RUN] Second pass over {len(retry)} failed day(s)")
                for day in retry:
                    results[day.isoformat()] = self.run_day(day)
        finally:
            if os.path.isdir(self.staging_dir):
                shutil.rmtree(self.staging_dir, ignore_errors=True)
        return results

    def summary(self, days: List[date]) -> List[str]:
        by_month: Dict[str, Dict[str, int]] = {}
        rows: Dict[str, int] = {}
        for d in days:
            m = f"{d:%Y-%m}"
            e = self.manifest.get(d)
            by_month.setdefault(m, {})
            by_month[m][e["status"]] = by_month[m].get(e["status"], 0) + 1
            rows[m] = rows.get(m, 0) + int(e.get("rows") or 0)
        lines = ["Month     done gaps failed pending no_sched     rows"]
        for m, c in by_month.items():
            lines.append(f"{m}  {c.get('done', 0):5} {c.get('gaps', 0):4} {c.get('failed', 0):6} "
                         f"{c.get('pending', 0):7} {c.get('no_schedule', 0):8} {rows[m]:8}")
        problem_days = [(d, self.manifest.get(d)) for d in days
                        if self.manifest.status(d) in ("gaps", "failed", "pending")]
        if problem_days:
            lines.append("Days needing attention:")
            for d, e in problem_days:
                detail = e.get("last_error") or (f"coverage {e.get('coverage', 0):.1%}, empty: {e.get('empty_windows')}"
                                                 if e.get("coverage") is not None else "")
                detail = (str(detail).splitlines() or [""])[0]
                lines.append(f"  {d}  {e['status']:<7} {detail}")
        leftovers = self.manifest.leftovers()
        if leftovers:
            lines.append(f"Reports possibly left in Critical Mention ({len(leftovers)}, e.g. from a stopped "
                         "attempt). To delete them:")
            lines.append(f'  python -m extractor.delete_reports --leftovers --dir "{self.out_dir}"')
        return lines


# ── Monthly files ─────────────────────────────────────────────────────────────

def assemble_month(out_dir: str, month: str, dest_dir: str, allow_incomplete: bool = False,
                   last_day: Optional[date] = None, log: Callable[[str], None] = print,
                   channel_names: Optional[Iterable[str]] = None) -> Optional[str]:
    """Merge a month's day files into dest_dir/critical_mention_<month>.csv.

    Refuses (returns None) while any day of the month is not finished, unless
    allow_incomplete. last_day caps the month (e.g. the current month, up to yesterday).
    channel_names (the schedule's channels): a channel Critical Mention labels differently
    (e.g. 'CH5 (FIVE)') is written under its schedule name ('CH5 (5)'), so the same
    channel has one name across the year.
    """
    manifest = Manifest(os.path.join(out_dir, "manifest.json"))
    first = datetime.strptime(month, "%Y-%m").date()
    end = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    if last_day and last_day < end:
        end = last_day
    days = days_in_range(first, end)

    unfinished = [d for d in days if manifest.status(d) not in FINISHED]
    gaps = [d for d in days if manifest.status(d) == "gaps"]
    if unfinished and not allow_incomplete:
        log(f"[ASSEMBLE] {month}: {len(unfinished)} day(s) not finished, not assembling: "
            + ", ".join(f"{d:%d}({manifest.status(d)})" for d in unfinished))
        return None

    frames = []
    for d in days:
        entry = manifest.get(d)
        if entry["status"] in ("done", "gaps") and entry.get("file"):
            frames.append(read_export(os.path.join(out_dir, entry["file"])))
    if not frames:
        log(f"[ASSEMBLE] {month}: no day files to merge.")
        return None
    merged = pd.concat(frames, ignore_index=True)
    if channel_names and "Channel Name" in merged.columns:
        renames = channel_renames(merged["Channel Name"], channel_names)
        if renames:
            merged["Channel Name"] = merged["Channel Name"].replace(renames)
            log(f"[ASSEMBLE] {month}: renamed channel(s) to their schedule names: "
                + ", ".join(f"{a} -> {b}" for a, b in sorted(renames.items())))
    before = len(merged)
    merged = merged.drop_duplicates()

    missing = [c for c in REQUIRED_COLUMNS if c not in merged.columns]
    if missing:
        log(f"[ASSEMBLE] {month}: merged file is missing columns {missing}; not written.")
        return None

    os.makedirs(dest_dir, exist_ok=True)
    final = os.path.join(dest_dir, month_filename(month))
    tmp = final + ".part"
    merged.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, final)
    log(f"[ASSEMBLE] {month}: {len(frames)} day(s), {len(merged)} rows "
        f"({before - len(merged)} duplicate(s) dropped) -> {final}")
    if gaps:
        log(f"[ASSEMBLE] {month}: days with known gaps: " + ", ".join(f"{d:%d}" for d in gaps))
    if unfinished:
        log(f"[ASSEMBLE] {month}: INCOMPLETE, missing day(s): " + ", ".join(f"{d:%d}" for d in unfinished))
    return final
