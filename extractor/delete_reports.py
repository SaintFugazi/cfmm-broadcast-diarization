"""Delete reports from Critical Mention by exact name (for leftovers from stopped runs).

    python -m extractor.delete_reports "Auto 2026-01-02 220825-1" "Auto 2026-01-02 220923-2"
    python -m extractor.delete_reports --check "Auto 2026-01-02 220825-1"   # only look, delete nothing
    python -m extractor.delete_reports --headless False "Auto ..."          # watch the browser

Uses the same delete step as extract_range.py, so it is also a quick test of that step.
Safety: a name is deleted only when exactly one report has that exact name, and only
names starting with "Auto " (the ones the extractor creates) are accepted.
"""
import argparse
import asyncio
import sys

from dotenv import load_dotenv
from playwright.async_api import async_playwright

from extractor.critical_mention import (_delete_report, _exact_report_cards, _login, _new_browser,
                                        _open_files_page, load_credentials)

load_dotenv()


async def delete_reports(names, headless: bool, check_only: bool) -> dict:
    username, password = load_credentials()
    results = {}
    async with async_playwright() as p:
        browser, context = await _new_browser(p, headless)
        page = await context.new_page()
        try:
            print("[INFO] Logging in...")
            await _login(page, username, password)
            for name in names:
                if check_only:
                    await _open_files_page(page)
                    count = await _exact_report_cards(page, name).count()
                    print(f"[CHECK] '{name}': {count} report(s) with this exact name")
                    results[name] = count == 1
                else:
                    results[name] = await _delete_report(page, name)
        finally:
            await context.close()
            await browser.close()
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Delete Critical Mention reports by exact name")
    ap.add_argument("names", nargs="+", help='Exact report names, each in quotes, e.g. "Auto 2026-01-02 220825-1"')
    ap.add_argument("--headless", default="True", choices=["True", "False"])
    ap.add_argument("--check", action="store_true", help="Only show whether each report is there; delete nothing")
    a = ap.parse_args()

    bad = [n for n in a.names if not n.startswith("Auto ")]
    if bad:
        print(f"[ERROR] Only reports the extractor made (names starting with 'Auto ') can be deleted here: {bad}")
        return 2
    try:
        results = asyncio.run(delete_reports(a.names, a.headless == "True", a.check))
    except EnvironmentError as e:
        print(f"[ERROR] {e}")
        return 1

    word = "found" if a.check else "deleted"
    print(f"\n[SUMMARY] {sum(results.values())} of {len(a.names)} {word}")
    for name, ok in results.items():
        print(f"  {'OK  ' if ok else 'NO  '} {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
