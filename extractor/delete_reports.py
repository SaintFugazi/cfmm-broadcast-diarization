"""Delete reports from Critical Mention by exact name (for leftovers from stopped runs).

    python -m extractor.delete_reports --leftovers           # every report the year run left behind
    python -m extractor.delete_reports "Auto 2026-01-02 220825-1" "Auto 2026-01-02 220923-2"
    python -m extractor.delete_reports --check "Auto 2026-01-02 220825-1"   # only look, delete nothing
    python -m extractor.delete_reports --headless False "Auto ..."          # watch the browser

Uses the same delete step as extract_range.py, so it is also a quick test of that step.
Safety: a name is deleted only when exactly one report has that exact name, and only
names starting with "Auto " (the ones the extractor creates) are accepted.

--leftovers reads the list extract_range.py keeps in manifest.json (reports it created but
could not confirm deleted, e.g. after Ctrl+C). Names deleted, or no longer in the account,
are taken off the list.
"""
import argparse
import asyncio
import os
import sys
from datetime import datetime, timedelta

from dotenv import load_dotenv
from playwright.async_api import async_playwright

from extractor.batch import Manifest
from extractor.critical_mention import (BRITISH_TZ, INPUT_DIR, _delete_report, _exact_report_cards, _login,
                                        _new_browser, _open_files_page, load_credentials)

load_dotenv()


async def delete_reports(names, headless: bool, check_only: bool) -> dict:
    """{name: "deleted" | "found" | "absent" | "failed" | "several"}"""
    username, password = load_credentials()
    results = {}
    async with async_playwright() as p:
        browser, context = await _new_browser(p, headless)
        page = await context.new_page()
        try:
            print("[INFO] Logging in...")
            await _login(page, username, password)
            for name in names:
                await _open_files_page(page)
                count = await _exact_report_cards(page, name).count()
                if count == 0:
                    print(f"[INFO] '{name}': not in the account")
                    results[name] = "absent"
                elif count > 1:
                    print(f"[WARNING] '{name}': {count} reports have this exact name; not touched")
                    results[name] = "several"
                elif check_only:
                    print(f"[CHECK] '{name}': found")
                    results[name] = "found"
                else:
                    results[name] = "deleted" if await _delete_report(page, name) else "failed"
        finally:
            await context.close()
            await browser.close()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Delete Critical Mention reports by exact name")
    ap.add_argument("names", nargs="*", help='Exact report names, each in quotes, e.g. "Auto 2026-01-02 220825-1"')
    ap.add_argument("--leftovers", action="store_true", help="Delete the reports listed in manifest.json")
    ap.add_argument("--dir", default=None, help="Folder with manifest.json (default data/input/<year>)")
    ap.add_argument("--headless", default="True", choices=["True", "False"])
    ap.add_argument("--check", action="store_true", help="Only show whether each report is there; delete nothing")
    a = ap.parse_args()

    manifest = None
    names = list(a.names)
    if a.leftovers:
        year = (datetime.now(BRITISH_TZ).date() - timedelta(days=1)).year
        manifest = Manifest(os.path.join(a.dir or os.path.join(INPUT_DIR, str(year)), "manifest.json"))
        names += [n for n in manifest.leftovers() if n not in names]
        if not names:
            print(f"[INFO] No leftover reports listed in {manifest.path}")
            return 0
    if not names:
        ap.error("give report names, or --leftovers")

    bad = [n for n in names if not n.startswith("Auto ")]
    if bad:
        print(f"[ERROR] Only reports the extractor made (names starting with 'Auto ') can be deleted here: {bad}")
        return 2
    try:
        results = asyncio.run(delete_reports(names, a.headless == "True", a.check))
    except EnvironmentError as e:
        print(f"[ERROR] {e}")
        return 1

    if manifest is not None and not a.check:
        for name, outcome in results.items():
            if outcome in ("deleted", "absent"):
                manifest.remove_leftover(name)

    goal = "found" if a.check else "deleted"
    good = sum(1 for o in results.values() if o == goal)
    print(f"\n[SUMMARY] {good} of {len(names)} {goal}")
    for name, outcome in results.items():
        print(f"  {outcome:<8} {name}")
    return 0 if all(o in (goal, "absent") for o in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
