"""Build config/news_sched.csv from config/Broadcast_Monitoring_Schedule_Merged.xlsx.

    python -m extractor.build_schedule            # write config/news_sched.csv
    python -m extractor.build_schedule --check    # print what would be written, change nothing

The xlsx (columns Channel, Programme, Day, Start, End, ...) is the schedule people edit.
news_sched.csv (day, channel, start, end, programme) is what the extractor searches and
what the ingest step filters on. Rerun this after every xlsx edit.

Rules:
  * Day: blank = every day; "Mon-Fri" style ranges, single days ("Thu", "Friday"),
    "Weeknights"/"Weekdays" = Mon-Fri, "Weekend(s)" = Sat-Sun.
  * Channel codes (BBC1LDN, GB News, LBC, ...) become the "Channel Name" used in
    Critical Mention exports, via extractor.critical_mention.resolve_channels.
  * A slot ending after midnight (22:00-01:00) is split: start-23:59 on its day and
    00:00-end on the next day. An end of 00:00 just means "until 23:59".
  * Rows without times use DEFAULT_TIMES below if listed there, else are skipped with
    a warning. Times filled in the xlsx always take priority.
"""

import argparse
import os
import re
import sys
from datetime import time
from typing import List, Optional, Tuple

import openpyxl

from extractor.critical_mention import REPO_ROOT, SCHEDULE_PATH, resolve_channels

XLSX_PATH = os.path.join(REPO_ROOT, "config", "Broadcast_Monitoring_Schedule_Merged.xlsx")

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
END_OF_DAY = time(23, 59)

# Times for xlsx rows that have none yet (agreed 2026-12-13). (channel, programme prefix) ->
# (days, start, end); days=None keeps the xlsx Day value.
DEFAULT_TIMES = {
    ("SKYNEWS", "Politics Hub"): (None, time(18, 0), END_OF_DAY),  # Day says "Weeknights"
    ("GB News", "Other opinion shows"): ("Sat-Sun", time(18, 0), END_OF_DAY),
}


def parse_days(value) -> List[str]:
    """xlsx Day cell -> list of full weekday names."""
    if value is None or not str(value).strip():
        return list(DAYS)
    text = str(value).strip().lower()
    if text in ("weeknights", "weekdays", "weeknight", "weekday"):
        return DAYS[:5]
    if text in ("weekend", "weekends"):
        return DAYS[5:]

    def day_index(token: str) -> int:
        for i, d in enumerate(DAYS):
            if d.lower().startswith(token[:3]):
                return i
        raise ValueError(f"Unrecognised day {token!r} in {value!r}")

    tokens = re.findall(r"[a-z]+", text)
    # "Mon-Fri" (any dash, including a mis-encoded one): two day names joined by a non-comma.
    if len(tokens) == 2 and "," not in text and "&" not in text and " and " not in text:
        a, b = day_index(tokens[0]), day_index(tokens[1])
        return [DAYS[(a + k) % 7] for k in range((b - a) % 7 + 1)]
    return [DAYS[day_index(t)] for t in tokens]


def _as_time(v) -> Optional[time]:
    if v is None or v == "":
        return None
    if isinstance(v, time):
        return v
    if hasattr(v, "time"):  # datetime
        return v.time()
    return time.fromisoformat(str(v).strip())


def _default_for(channel: str, programme: str):
    for (ch, prefix), value in DEFAULT_TIMES.items():
        if ch == channel and programme.startswith(prefix):
            return value
    return None


def build(xlsx_path: str = XLSX_PATH) -> Tuple[List[dict], List[str]]:
    """Return (rows for news_sched.csv, notes about defaults used / rows skipped)."""
    ws = openpyxl.load_workbook(xlsx_path, data_only=True).active
    header = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    col = {name: header.index(name) for name in ("Channel", "Programme", "Day", "Start", "End")}

    rows, notes = [], []
    for n, cells in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        code = cells[col["Channel"]]
        if code is None or not str(code).strip():
            continue
        code = str(code).strip()
        programme = str(cells[col["Programme"]] or "").strip()
        day_cell = cells[col["Day"]]
        start, end = _as_time(cells[col["Start"]]), _as_time(cells[col["End"]])

        if start is None or end is None:
            default = _default_for(code, programme)
            if not default:
                notes.append(f"SKIPPED row {n} ({code} / {programme}): no start/end time")
                continue
            days_override, start, end = default
            if days_override:
                day_cell = days_override
            notes.append(f"DEFAULT row {n} ({code} / {programme}): {', '.join(parse_days(day_cell))} "
                         f"{start:%H:%M}-{end:%H:%M}")

        channel = resolve_channels([code])[0]
        for day in parse_days(day_cell):
            if end > start or end == time(0, 0) or end == END_OF_DAY:
                rows.append(dict(day=day, channel=channel, start=start,
                                 end=END_OF_DAY if end == time(0, 0) else end, programme=programme))
            else:  # runs past midnight
                rows.append(dict(day=day, channel=channel, start=start, end=END_OF_DAY, programme=programme))
                nxt = DAYS[(DAYS.index(day) + 1) % 7]
                rows.append(dict(day=nxt, channel=channel, start=time(0, 0), end=end,
                                 programme=f"{programme} (from {day})"))

    rows.sort(key=lambda r: (DAYS.index(r["day"]), r["channel"], r["start"]))
    return rows, notes


def write_csv(rows: List[dict], path: str = SCHEDULE_PATH):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["day", "channel", "start", "end", "programme"])
        for r in rows:
            w.writerow([r["day"], r["channel"], r["start"].strftime("%H:%M:%S"),
                        r["end"].strftime("%H:%M:%S"), r["programme"]])


def main() -> int:
    parser = argparse.ArgumentParser(description="Build config/news_sched.csv from the monitoring schedule xlsx")
    parser.add_argument("--xlsx", default=XLSX_PATH)
    parser.add_argument("--out", default=SCHEDULE_PATH)
    parser.add_argument("--check", action="store_true", help="Print the result without writing it")
    args = parser.parse_args()

    try:
        rows, notes = build(args.xlsx)
    except ValueError as e:
        print(f"[ERROR] {e}")
        return 1
    for note in notes:
        print(f"[{'WARNING' if note.startswith('SKIPPED') else 'INFO'}] {note}")

    per_channel = {}
    for r in rows:
        per_channel[r["channel"]] = per_channel.get(r["channel"], 0) + 1
    print(f"[INFO] {len(rows)} windows across {len(per_channel)} channels:")
    for ch, k in per_channel.items():
        print(f"         {ch:<28} {k}")

    if args.check:
        for r in rows:
            print(f"         {r['day']:<10} {r['channel']:<26} {r['start']:%H:%M}-{r['end']:%H:%M}  {r['programme']}")
        return 0
    write_csv(rows, args.out)
    print(f"[INFO] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
