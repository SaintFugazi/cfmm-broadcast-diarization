"""Download a Critical Mention CSV into data/input/ (and optionally diarize it).

    python extract.py                                   # yesterday (UK), full day, all scheduled channels
    python extract.py --date_start "06/29/2026 12:00 AM" --date_end "06/29/2026 11:59 PM"
    python extract.py --slots schedule                  # only the news windows in config/news_sched.csv
    python extract.py --diarize --limit 50 --test group # extract, then run main.py on the download
    python extract.py --check data/input/some_export.csv  # offline: check columns/channels, no login
"""

import argparse
import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime

from dotenv import load_dotenv

from extractor.critical_mention import (
    DATE_FORMAT,
    INPUT_DIR,
    REPO_ROOT,
    SCHEDULE_PATH,
    SLOT_MODES,
    build_slots,
    check_export,
    export_filename,
    list_channels,
    default_range,
    load_schedule,
    resolve_channels,
    run,
    scheduled_channels,
    search_label,
)

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(description="Critical Mention extractor -> data/input/ CSV")
    parser.add_argument("--date_start", type=str, help='Start, UK time: "MM/DD/YYYY HH:MM AM/PM"')
    parser.add_argument("--date_end", type=str, help='End, UK time:   "MM/DD/YYYY HH:MM AM/PM"')
    parser.add_argument("--headless", type=str, default="True", choices=["True", "False"],
                        help="Run the browser without a window (default True)")
    parser.add_argument("--slots", type=str, default="schedule", choices=SLOT_MODES,
                        help="schedule (default): only each channel's windows in config/news_sched.csv; "
                             "full: the whole range for every channel")
    parser.add_argument("--max_parallel", type=int, default=6,
                        help="Channels searched at the same time, one browser tab each (default 6)")
    parser.add_argument("--channels", nargs="+", metavar="NAME",
                        help="Only these channels, by call sign (e.g. BBC2 BBCR4FM LBC). Default: every "
                             "channel in config/news_sched.csv. Channels outside the schedule need --slots full")
    parser.add_argument("--diarize", action="store_true",
                        help="After a successful download, run main.py on it")
    parser.add_argument("--limit", type=int, default=None, help="Passed to main.py with --diarize")
    parser.add_argument("--test", type=str, default=None, metavar="STEP",
                        help="Passed to main.py with --diarize (see main.py --help for steps)")
    parser.add_argument("--check", type=str, metavar="CSV",
                        help="Only check an existing CSV against the pipeline's required columns and schedule")
    parser.add_argument("--list_channels", action="store_true",
                        help="Log in and save the TV and Radio channel lists (UK) to logs/cm_channels/; "
                             "read-only, creates no report")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the channels and search slots, then exit without logging in")
    args = parser.parse_args()

    if bool(args.date_start) != bool(args.date_end):
        parser.error("--date_start and --date_end must be provided together.")
    if args.date_start:
        try:
            start = datetime.strptime(args.date_start, DATE_FORMAT)
            end = datetime.strptime(args.date_end, DATE_FORMAT)
        except ValueError:
            parser.error('dates must look like "MM/DD/YYYY HH:MM AM/PM"')
        if end <= start:
            parser.error("--date_end must be after --date_start")
        args.start, args.end = start, end
    else:
        args.start, args.end = default_range()
    return args


def check(path: str, schedule) -> int:
    import pandas as pd

    missing = check_export(path)
    if missing:
        print(f"[ERROR] {path} is missing required columns: {missing}")
        return 1
    channels = set(pd.read_csv(path, usecols=["Channel Name"], encoding="utf-8")["Channel Name"].dropna())
    known = set(scheduled_channels(schedule))
    print(f"[OK] {path} has all required columns.")
    print(f"[INFO] Channels in file: {sorted(channels)}")
    times = pd.read_csv(path, usecols=["Broadcast Time"], dtype=str, encoding="utf-8")["Broadcast Time"]
    zones = sorted(times.dropna().str.extract(r"\b(GMT|BST|UTC)\b", expand=False).dropna().unique())
    if zones:
        print(f"[INFO] Time zone(s) in file: {', '.join(zones)} (BST = British Summer Time, 29 Mar - 25 Oct 2026)")
    unscheduled = sorted(channels - known)
    if unscheduled:
        print(f"[WARNING] Not in news_sched.csv (rows kept unfiltered at ingest): {unscheduled}")
    return 0


def diarize(csv_path: str, limit, test) -> int:
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    cmd = [sys.executable, "main.py", "--filename", stem]
    if limit:
        cmd += ["--limit", str(limit)]
    if test:
        cmd += ["--test", test]
    print(f"[INFO] Running: {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO_ROOT)


class _Tee:
    """Copy console output to a log file (logs/extract_<time>.log)."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def coverage_report(csv_path: str, slots) -> int:
    """Minutes found in the CSV for every searched window. Returns the number of empty windows."""
    import pandas as pd

    df = pd.read_csv(csv_path, usecols=["Broadcast Date", "Broadcast Time", "Channel Name"], encoding="utf-8")
    t = df["Broadcast Time"].str.extract(r"(\d{1,2}:\d{2}\s(?:AM|PM))", expand=False)
    df["dt"] = pd.to_datetime(df["Broadcast Date"] + " " + t, format="%m/%d/%Y %I:%M %p", errors="coerce")
    have = {ch: set(g["dt"].dropna()) for ch, g in df.groupby("Channel Name")}

    print("[INFO] Coverage (minutes in file / minutes in window):")
    empty = 0
    for channel, ch_slots in slots.items():
        parts = []
        for s, e in ch_slots:
            s_dt, e_dt = datetime.strptime(s, DATE_FORMAT), datetime.strptime(e, DATE_FORMAT)
            want = pd.date_range(s_dt, e_dt, freq="min")
            got = sum(1 for m in want if m in have.get(channel, ()))
            flag = "" if got == len(want) else (" EMPTY" if got == 0 else " PARTIAL")
            empty += got == 0
            parts.append(f"{s_dt:%H:%M}-{e_dt:%H:%M} {got}/{len(want)}{flag}")
        print(f"         {search_label(channel):<20} " + " | ".join(parts))
    if empty:
        print(f"[WARNING] {empty} window(s) have no clips. Rerun them with --channels and "
              f"--date_start/--date_end, or check the channel was on air.")
    return empty


def warn_if_schedule_stale():
    """news_sched.csv is generated from the xlsx; say so if they no longer match."""
    try:
        from extractor.build_schedule import XLSX_PATH, build
        import pandas as pd
        if not os.path.exists(XLSX_PATH):
            return
        rows, _ = build(XLSX_PATH)
        csv_rows = pd.read_csv(SCHEDULE_PATH, dtype=str)[["day", "channel", "start", "end"]]
        fresh = [(r["day"], r["channel"], r["start"].strftime("%H:%M:%S"), r["end"].strftime("%H:%M:%S")) for r in rows]
        if sorted(fresh) != sorted(map(tuple, csv_rows.values.tolist())):
            print("[WARNING] config/news_sched.csv does not match Broadcast_Monitoring_Schedule_Merged.xlsx. "
                  "Run: python -m extractor.build_schedule")
    except Exception as e:  # never block an extraction on this check
        print(f"[WARNING] Could not compare news_sched.csv with the xlsx: {e}")


def main() -> int:
    os.makedirs(os.path.join(REPO_ROOT, "logs"), exist_ok=True)
    log_path = os.path.join(REPO_ROOT, "logs", f"extract_{datetime.now():%Y%m%d_%H%M%S}.log")
    sys.stdout = _Tee(sys.stdout, log_path)
    args = parse_args()
    print(f"[INFO] Log: {log_path}")
    warn_if_schedule_stale()
    schedule = load_schedule()

    if args.check:
        return check(args.check, schedule)
    if args.list_channels:
        try:
            return 0 if asyncio.run(list_channels(headless=args.headless == "True")) else 1
        except EnvironmentError as e:
            print(f"[ERROR] {e}")
            return 1

    try:
        channels = resolve_channels(args.channels) if args.channels else None
    except ValueError as e:
        print(f"[ERROR] {e}")
        return 2
    slots = build_slots(schedule, args.start, args.end, args.slots, channels)
    start_str, end_str = args.start.strftime(DATE_FORMAT), args.end.strftime(DATE_FORMAT)
    report_name = f"Auto {start_str}-{end_str}" + (" full" if args.slots == "full" else "")

    print(f"[INFO] Range: {start_str} -> {end_str} (UK time), slots={args.slots}, headless={args.headless}")
    print(f"[INFO] Will save as: {os.path.join(INPUT_DIR, export_filename(args.start, args.end, args.slots))}")
    for channel, ch_slots in slots.items():
        print(f"[INFO]   {search_label(channel):<16} {len(ch_slots)} slot(s)")
    if not slots:
        print("[ERROR] No channels/slots to search in this range (check config/news_sched.csv; channels outside it need --slots full).")
        return 1
    if args.dry_run:
        for channel, ch_slots in slots.items():
            for s, e in ch_slots:
                print(f"         {search_label(channel):<16} {s} -> {e}")
        return 0

    t0 = time.time()
    try:
        csv_path = asyncio.run(run(args.start, args.end, slots, report_name,
                                   headless=args.headless == "True", save_dir=INPUT_DIR,
                                   max_parallel=args.max_parallel,
                                   filename=export_filename(args.start, args.end, args.slots)))
    except EnvironmentError as e:
        print(f"[ERROR] {e}")
        return 1
    elapsed = time.time() - t0
    print(f"[INFO] Total extraction time: {int(elapsed // 60)}m {int(elapsed % 60)}s")

    if not csv_path:
        print("[ERROR] Extraction failed; see logs/extractor_debug/ for screenshots.")
        return 1
    if check(csv_path, schedule):
        return 1
    empty = coverage_report(csv_path, slots)

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    if args.diarize:
        if empty:
            print("[WARNING] Not diarizing automatically because some windows are empty; "
                  f'run python main.py --filename "{stem}" once you are happy with the file.')
            return 1
        return diarize(csv_path, args.limit, args.test)
    print(f'[INFO] Next: python main.py --filename "{stem}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
