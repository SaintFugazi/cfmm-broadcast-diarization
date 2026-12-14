"""Extract a long date range (e.g. all of 2026) one day at a time, safely and resumably.

    python extract_range.py --from 2026-01-01 --to 2026-12-31 --dry_run   # plan only, no login
    python extract_range.py --from 2026-01-01 --to 2026-12-31             # run (resume = same command)
    python -m extractor.assemble --month 2026-01                          # build a monthly CSV

Each day becomes data/input/<year>/days/critical_mention_YYYY-MM-DD.csv, checked against
the schedule before it counts. Progress is kept in data/input/<year>/manifest.json:
rerunning the same command skips finished days. When every day of a month is finished,
the monthly file data/input/critical_mention_YYYY-MM.csv is built automatically.
"""
import argparse
import asyncio
import ctypes
import os
import sys
import time
from datetime import date, datetime, timedelta

from dotenv import load_dotenv

from extract import _Tee, warn_if_schedule_stale
from extractor.batch import (BatchRunner, CtrlC, FINISHED, Manifest, StopRun, assemble_month, day_bounds,
                             days_in_range)
from extractor.critical_mention import (BRITISH_TZ, INPUT_DIR, REPO_ROOT, build_slots, load_credentials,
                                        load_schedule, resolve_channels, run, scheduled_channels,
                                        search_label)

load_dotenv()


def parse_args():
    p = argparse.ArgumentParser(description="Day-by-day Critical Mention extraction over a long range")
    p.add_argument("--from", dest="first", required=True, help="First day, YYYY-MM-DD")
    p.add_argument("--to", dest="last", required=True,
                   help="Last day, YYYY-MM-DD (capped at yesterday, UK time)")
    p.add_argument("--out", help="Folder for day files and manifest (default data/input/<year of --from>)")
    p.add_argument("--channels", nargs="+", metavar="NAME", help="Only these channels (default: all scheduled)")
    p.add_argument("--headless", default="True", choices=["True", "False"])
    p.add_argument("--max_parallel", type=int, default=6, help="Channel tabs at once (default 6)")
    p.add_argument("--max_attempts", type=int, default=3, help="Attempts per day before moving on (default 3)")
    p.add_argument("--stop_after_failures", type=int, default=3,
                   help="Stop the run after this many failed days in a row (default 3)")
    p.add_argument("--keep_reports", action="store_true",
                   help="Leave each day's report in Critical Mention (default: delete it after download)")
    p.add_argument("--redo", action="store_true", help="Re-extract days even if already finished")
    p.add_argument("--no_assemble", action="store_true", help="Don't build monthly files at the end")
    p.add_argument("--dry_run", action="store_true", help="Show the plan; no login, nothing written")
    a = p.parse_args()
    try:
        a.first = datetime.strptime(a.first, "%Y-%m-%d").date()
        a.last = datetime.strptime(a.last, "%Y-%m-%d").date()
    except ValueError:
        p.error("dates must look like YYYY-MM-DD, e.g. 2026-01-01")
    if a.last < a.first:
        p.error("--to is before --from")
    a.out = a.out or os.path.join(INPUT_DIR, str(a.first.year))
    return a


class KeepAwake:
    """Ask Windows not to sleep while the run is going; released when it ends. Changes no settings."""
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __enter__(self):
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)


def main() -> int:
    os.makedirs(os.path.join(REPO_ROOT, "logs"), exist_ok=True)
    log_path = os.path.join(REPO_ROOT, "logs", f"extract_range_{datetime.now():%Y%m%d_%H%M%S}.log")
    sys.stdout = _Tee(sys.stdout, log_path)
    args = parse_args()
    print(f"[INFO] Log: {log_path}")

    yesterday = datetime.now(BRITISH_TZ).date() - timedelta(days=1)
    if args.last > yesterday:
        print(f"[INFO] --to {args.last} is not over yet (UK time); stopping at {yesterday}. "
              f"Rerun later with the same --from to add the remaining days.")
        args.last = yesterday
    if args.last < args.first:
        print("[ERROR] Nothing to do: every day in the range is today or later.")
        return 1
    days = days_in_range(args.first, args.last)

    warn_if_schedule_stale()
    schedule = load_schedule()
    try:
        channels = resolve_channels(args.channels) if args.channels else None
    except ValueError as e:
        print(f"[ERROR] {e}")
        return 2

    def slots_for(day: date):
        start, end = day_bounds(day)
        return build_slots(schedule, start, end, "schedule", channels)

    manifest = Manifest(os.path.join(args.out, "manifest.json"))
    if args.dry_run:
        months = {}
        for d in days:
            s = slots_for(d)
            mins = sum(int((datetime.strptime(e, "%m/%d/%Y %I:%M %p") - datetime.strptime(b, "%m/%d/%Y %I:%M %p"))
                           .total_seconds() // 60) + 1 for ch in s.values() for b, e in ch)
            m = months.setdefault(f"{d:%Y-%m}", [0, 0, 0, 0])
            m[0] += 1
            m[1] += sum(len(v) for v in s.values())
            m[2] += mins
            m[3] += manifest.status(d) in FINISHED
        print(f"[DRY RUN] {len(days)} day(s), {args.first} -> {args.last}, output folder {args.out}")
        print("Month    days  windows  scheduled minutes  already finished")
        for m, (n, w, mins, fin) in months.items():
            print(f"{m}  {n:5} {w:8} {mins:18,} {fin:17}")
        print(f"Total   {len(days):5} {sum(v[1] for v in months.values()):8} "
              f"{sum(v[2] for v in months.values()):18,}")
        print(f"First day's searches ({days[0]}):")
        for ch, ch_slots in slots_for(days[0]).items():
            for b, e in ch_slots:
                print(f"         {search_label(ch):<16} {b} -> {e}")
        return 0

    try:
        load_credentials()
    except EnvironmentError as e:
        print(f"[ERROR] {e}")
        return 1

    headless = args.headless == "True"

    ctrl_c = CtrlC()

    def extract_fn(day, slots, report_name, save_dir, filename):
        start, end = day_bounds(day)
        info = {}
        path = ctrl_c.call(asyncio.run, run(start, end, slots, report_name, headless=headless, save_dir=save_dir,
                                            filename=filename, max_parallel=args.max_parallel,
                                            delete_after=not args.keep_reports, info=info))
        return path, info

    runner = BatchRunner(args.out, slots_for, extract_fn, max_attempts=args.max_attempts,
                         stop_after_failures=args.stop_after_failures)
    print(f"[INFO] {args.first} -> {args.last}: {len(days)} day(s); files in {args.out}; "
          f"reports {'kept' if args.keep_reports else 'deleted after download'}")
    t0 = time.time()
    code = 0
    ctrl_c.install()
    with KeepAwake():
        try:
            runner.run(days, redo=args.redo)
        except KeyboardInterrupt:
            print("\n[STOPPED] Interrupted. Finished days are saved; rerun the same command to resume.")
            code = 130
        except StopRun as e:
            print(f"[STOPPED] {e}")
            code = 3
        except EnvironmentError as e:
            print(f"[ERROR] {e}")
            code = 1

    hours = (time.time() - t0) / 3600
    print(f"[INFO] Time this run: {hours:.1f} h")
    for line in runner.summary(days):
        print(line)

    if not args.no_assemble and code in (0, 3):
        for month in sorted({f"{d:%Y-%m}" for d in days}):
            assemble_month(args.out, month, INPUT_DIR, last_day=args.last,
                           channel_names=scheduled_channels(schedule))
    return code


if __name__ == "__main__":
    sys.exit(main())
