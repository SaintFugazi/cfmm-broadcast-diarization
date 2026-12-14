"""Build monthly CSVs from the day files that extract_range.py saved.

    python -m extractor.assemble --month 2026-01             # one month
    python -m extractor.assemble --all                        # every month in the manifest
    python -m extractor.assemble --month 2026-12 --allow_incomplete   # build even with days missing

Writes data/input/critical_mention_YYYY-MM.csv (ready for: python main.py --filename critical_mention_YYYY-MM).
A month is only built when every day in it is finished, unless --allow_incomplete.
"""
import argparse
import os
import sys
from datetime import datetime, timedelta

from extractor.batch import Manifest, assemble_month
from extractor.critical_mention import BRITISH_TZ, INPUT_DIR, load_schedule, scheduled_channels


def main() -> int:
    p = argparse.ArgumentParser(description="Merge day files into monthly CSVs")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--month", help="YYYY-MM")
    group.add_argument("--all", action="store_true", help="Every month that has days in the manifest")
    p.add_argument("--dir", default=None, help="Folder with manifest.json (default data/input/<year>)")
    p.add_argument("--allow_incomplete", action="store_true", help="Build even if some days are not finished")
    a = p.parse_args()

    yesterday = datetime.now(BRITISH_TZ).date() - timedelta(days=1)
    if a.month:
        try:
            datetime.strptime(a.month, "%Y-%m")
        except ValueError:
            p.error("--month must look like YYYY-MM, e.g. 2026-01")
        months = [a.month]
        folder = a.dir or os.path.join(INPUT_DIR, a.month[:4])
    else:
        folder = a.dir or os.path.join(INPUT_DIR, str(yesterday.year))
        manifest = Manifest(os.path.join(folder, "manifest.json"))
        months = sorted({d[:7] for d in manifest.data["days"]})
        if not months:
            print(f"[ASSEMBLE] No days recorded in {folder}\\manifest.json")
            return 1

    names = scheduled_channels(load_schedule())
    built = [assemble_month(folder, m, INPUT_DIR, a.allow_incomplete, last_day=yesterday, channel_names=names)
             for m in months]
    return 0 if all(built) else 1


if __name__ == "__main__":
    sys.exit(main())
