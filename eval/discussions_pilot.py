"""Pilot sets for the discussion finder (pipeline/discussions.py).

Runs the pipeline's own finder on fixed December programmes and writes only a review workbook:
it never touches the results file's `discussions` table.

    python -m eval.discussions_pilot                    # the first set
    python -m eval.discussions_pilot --set grooming     # programmes the keywords miss
    python -m eval.discussions_pilot --set grooming --batch

Each set caches its model answers in eval/out/discussions_pilot/<set>/cache/ and writes
review.xlsx beside it. The pilot runs of 2026-12-22 used an earlier copy of this code; their
results stay in eval/out/discussions_pilot/ as review*.xlsx and step1*/step2* folders.
"""

import argparse
import sqlite3
from pathlib import Path

from config.paths import OUTPUT_DIR, REPO_ROOT
from pipeline.discussions import DiscussionFinder

RESULTS = Path(OUTPUT_DIR) / "critical_mention_2026-12.sqlite"
OUT_ROOT = Path(REPO_ROOT) / "eval" / "out" / "discussions_pilot"

SETS = {
    # Keyword hits, many to few, then none: anything related in the last four is what the
    # keywords miss.
    "first": [
        "2026-12-07 19:00:00 GBNUK (GB News)",
        "2026-12-13 06:00:00 BBCR4FM (BBC)",
        "2026-12-05 18:00:00 GBNUK (GB News)",          # 6 hours: the long-input test
        "2026-12-02 06:00:00 GBNUK (GB News)",
        "2026-12-02 18:00:00 ITV1LON (ITV)",
        "2026-12-08 22:00:00 BBCR4FM (BBC)",
        "2026-12-13 10:00:00 LBC FM (LBC)",
        "2026-12-03 06:00:00 SKYNEWS (Sky News)",
        "2026-12-03 00:00:00 LBC FM (LBC)",
        "2026-12-10 06:00:00 GBNUK (GB News)",
    ],
    # Grooming, Southport, Rotherham, Bradford or "Pakistani" in turns without any keyword hit.
    # Southport also tests false positives: that attacker was not Muslim.
    "grooming": [
        "2026-12-13 09:30:00 GBNUK (GB News)",
        "2026-12-09 09:30:00 GBNUK (GB News)",
        "2026-12-02 07:00:00 LBC FM (LBC)",
        "2026-12-02 13:00:00 BBCWS (BBC)",
        "2026-12-04 17:51:00 BBCR5L (BBC)",
        "2026-12-08 06:00:00 LBC AM (LBC News)",
        "2026-12-08 06:00:00 ITV1LON (ITV)",
        "2026-12-08 19:00:00 C4 (Channel 4)",
        "2026-12-13 18:00:00 GBNUK (GB News)",           # these two have keyword hits elsewhere
        "2026-12-10 19:00:00 C4 (Channel 4)",
    ],
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", choices=list(SETS), default="first")
    p.add_argument("--batch", action="store_true", help="Gemini Batch API (half price)")
    p.add_argument("--review_only", action="store_true", help="rebuild the workbook; no model calls")
    a = p.parse_args()

    out = OUT_ROOT / a.set
    finder = DiscussionFinder(str(RESULTS), str(out / "cache"), batch=a.batch,
                              window_ids=SETS[a.set])
    if not a.review_only:
        print(finder.run())
    with sqlite3.connect(RESULTS) as conn:
        segs, progs = finder.rows(conn)
    finder.write_workbook(str(out / "review.xlsx"), segs, progs)


if __name__ == "__main__":
    main()
