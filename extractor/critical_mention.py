"""Critical Mention auto-extractor.

Drives the Critical Mention web app with Playwright: logs in, creates a report,
searches each scheduled channel and adds every result page to the report, then
downloads the report as CSV into data/input/ so `python main.py --filename <stem>`
can diarize it straight away.

Ported from BroadcastPromptReviewer/scripts/auto_extraction.py. Differences:
  * credentials come from CM_USERNAME / CM_PASSWORD (.env), never USERNAME / PASSWORD
    (on Windows USERNAME is already the OS account name);
  * channels (and optionally time slots) come from config/news_sched.csv, the same
    file utils/csv_loader.py filters on;
  * the CSV is saved to data/input/ and its columns are checked after download.

This automates Critical Mention's website, not an official API: a change to their
UI (CSS classes, menu labels) can break it. Debug screenshots and HTML are written
to logs/extractor_debug/ when a step fails.
"""

import asyncio
import os
import random
import re
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError

# Windows consoles use cp1252, and browser error messages can hold characters it cannot
# show (e.g. "\u21b5"). Show those as "?" instead of crashing on print().
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from config.paths import INPUT_DIR  # noqa: E402  data/input, or DIARIZATION_DATA_DIR/input (see config/paths.py)
DEBUG_DIR = os.path.join(REPO_ROOT, "logs", "extractor_debug")

# utils.logger opens a file under logs/ at import time, so the folder must exist first.
os.makedirs(os.path.join(REPO_ROOT, "logs"), exist_ok=True)
from utils.csv_loader import CSVLoader, NEWS_SCHEDULE_PATH, REQUIRED_COLUMNS  # noqa: E402

SCHEDULE_PATH = os.path.join(REPO_ROOT, NEWS_SCHEDULE_PATH)

CM_APP_URL = "https://app.criticalmention.com/"
CM_SEARCH_URL = "https://app.criticalmention.com/app/#/search"

DATE_FORMAT = "%m/%d/%Y %I:%M %p"
BRITISH_TZ = ZoneInfo("Europe/London")

# Channel -> (media type, label in Critical Mention's channel tree under Europe -> United Kingdom).
# Keys are the "Channel Name" values in exported CSVs, which news_sched.csv also uses.
# TV labels are matched as substrings (as in the original script); radio labels exactly.
# Labels come from `extract.py --list_channels`.
CHANNEL_TARGETS = {
    "BBC1LDN (BBC One London)": ("TV", "BBC1LDN"),
    "ITV1LON (ITV)": ("TV", "ITV1LON"),
    "C4 (Channel 4)": ("TV", "C4 (Channel 4)"),
    "CH5 (5)": ("TV", "CH5"),
    "SKYNEWS (Sky News)": ("TV", "SKYNEWS"),
    "GBNUK (GB News)": ("TV", "GBNUK"),
    # Full label: "BBC2" alone also matches BBC2NI and BBC2WALES.
    "BBC2 (BBC Two)": ("TV", "BBC2 (BBC Two)"),
    # Radio: keys are the "Channel Name" values confirmed by a live radio export (12/12/2026).
    "BBCR4FM (BBC)": ("Radio", "BBCR4FM (BBC) 'BBC RADIO 4'"),
    "BBCR5L (BBC)": ("Radio", "BBCR5L (BBC) 'BBC RADIO 5 LIVE'"),
    "BBCWS (BBC)": ("Radio", "BBCWS (BBC) 'BBC World Service'"),
    "LBC FM (LBC)": ("Radio", "LBC FM (LBC)"),
    "LBC AM (LBC News)": ("Radio", "LBC AM (LBC News)"),
    "Times Radio": ("Radio", "Times Radio"),
}

# Extra names accepted by --channels (e.g. the channel codes used in the monitoring schedule xlsx).
CHANNEL_ALIASES = {
    "lbc": "LBC FM (LBC)",
    "lbc news": "LBC AM (LBC News)",
    "gb news": "GBNUK (GB News)",
}

# jstree root node of each media type's channel tree on the search page.
TREE_ROOTS = {"TV": "tv-channels-root-node", "Radio": "radio-channels-root-node"}

SLOT_MODES = ("full", "schedule")

Slot = Tuple[str, str]  # (start, end) formatted with DATE_FORMAT


# ── Config helpers (no browser) ───────────────────────────────────────────────

def load_credentials() -> Tuple[str, str]:
    """Read CM_USERNAME / CM_PASSWORD from the environment (.env is loaded by extract.py)."""
    username = os.getenv("CM_USERNAME")
    password = os.getenv("CM_PASSWORD")
    if not username or not password:
        raise EnvironmentError(
            "CM_USERNAME and CM_PASSWORD must be set in .env (see README: Critical Mention extraction)."
        )
    return username, password


def load_schedule(path: str = SCHEDULE_PATH) -> Dict[Tuple[str, str], list]:
    """{(day, channel): [(start_time, end_time), ...]} - same parser the ingest step uses."""
    return CSVLoader._load_news_schedule(path)


def scheduled_channels(schedule: Dict[Tuple[str, str], list]) -> List[str]:
    """Channels in the order they first appear in the schedule."""
    return list(dict.fromkeys(channel for _, channel in schedule))


def search_target(channel: str) -> Tuple[str, str]:
    """(media type, tree label); unknown channels fall back to TV + call sign."""
    return CHANNEL_TARGETS.get(channel, ("TV", channel.split(" (")[0]))


def search_label(channel: str) -> str:
    return search_target(channel)[1]


def resolve_channels(names: List[str]) -> List[str]:
    """Map --channels arguments to CHANNEL_TARGETS keys.

    Accepts the full key ("BBC2 (BBC Two)"), its call sign ("BBC2"), or the tree label,
    case-insensitively.
    """
    resolved = []
    for name in names:
        n = name.strip().lower()
        match = CHANNEL_ALIASES.get(n) or next((k for k, (_, label) in CHANNEL_TARGETS.items()
                      if n in (k.lower(), k.split(" (")[0].lower(), label.lower())), None)
        if not match:
            known = ", ".join(k.split(" (")[0] for k in CHANNEL_TARGETS)
            raise ValueError(f"Unknown channel {name!r}. Known: {known}")
        resolved.append(match)
    return list(dict.fromkeys(resolved))


def default_range() -> Tuple[datetime, datetime]:
    """Yesterday, British time, 00:00 -> 23:59."""
    y = datetime.now(BRITISH_TZ) - timedelta(days=1)
    return datetime(y.year, y.month, y.day, 0, 0), datetime(y.year, y.month, y.day, 23, 59)


def _merge_windows(windows):
    merged = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def build_slots(schedule, start: datetime, end: datetime, mode: str = "full",
                channels: Optional[List[str]] = None) -> Dict[str, List[Slot]]:
    """Search slots per channel.

    schedule: (default) only the windows from news_sched.csv that fall inside [start, end],
              per weekday; overlapping windows are merged.
    full:     one slot covering [start, end] for every channel; the ingest step still
              filters to the schedule windows afterwards.
    """
    channels = channels or scheduled_channels(schedule)
    if mode == "full":
        slot = (start.strftime(DATE_FORMAT), end.strftime(DATE_FORMAT))
        return {ch: [slot] for ch in channels}
    if mode != "schedule":
        raise ValueError(f"Unknown slot mode: {mode!r} (expected one of {SLOT_MODES})")

    slots: Dict[str, List[Slot]] = {}
    for ch in channels:
        ch_slots = []
        day = start.date()
        while day <= end.date():
            windows = schedule.get((day.strftime("%A"), ch), [])
            for w_start, w_end in _merge_windows(windows):
                s = max(datetime.combine(day, w_start), start)
                e = min(datetime.combine(day, w_end), end)
                if s < e:
                    ch_slots.append((s.strftime(DATE_FORMAT), e.strftime(DATE_FORMAT)))
            day += timedelta(days=1)
        if ch_slots:
            slots[ch] = ch_slots
    return slots


def check_export(path: str) -> List[str]:
    """Return the required diarization columns missing from a CSV (empty list = OK)."""
    columns = pd.read_csv(path, nrows=0, encoding="utf-8").columns
    return [c for c in REQUIRED_COLUMNS if c not in columns]


def export_filename(start: datetime, end: datetime, slot_mode: str = "full") -> str:
    """CSV name from the broadcast range (Critical Mention's own name uses the download date).

    Whole single day     -> critical_mention_2026-12-12.csv
    Part of one day      -> critical_mention_2026-12-12_1300-1400.csv
    Several whole days   -> critical_mention_2026-12-10_to_2026-12-12.csv
    Otherwise            -> critical_mention_2026-12-10_1800_to_2026-12-12_0600.csv
    --slots full adds _full before .csv (schedule windows are the default).
    """
    whole_days = start.strftime("%H:%M") == "00:00" and end.strftime("%H:%M") == "23:59"
    if start.date() == end.date():
        name = start.strftime("%Y-%m-%d")
        if not whole_days:
            name += f"_{start:%H%M}-{end:%H%M}"
    elif whole_days:
        name = f"{start:%Y-%m-%d}_to_{end:%Y-%m-%d}"
    else:
        name = f"{start:%Y-%m-%d_%H%M}_to_{end:%Y-%m-%d_%H%M}"
    suffix = "_full" if slot_mode == "full" else ""
    return f"critical_mention_{name}{suffix}.csv"


def unique_path(directory: str, filename: str) -> str:
    """Path in directory for filename, adding _2, _3, ... rather than overwriting."""
    stem, ext = os.path.splitext(filename)
    path = os.path.join(directory, filename)
    n = 2
    while os.path.exists(path):
        path = os.path.join(directory, f"{stem}_{n}{ext}")
        n += 1
    return path


# ── Async browser helpers ─────────────────────────────────────────────────────

async def human_delay(min_ms: int = 300, max_ms: int = 900):
    await asyncio.sleep(random.uniform(min_ms / 1000, max_ms / 1000))


async def _save_debug_artifacts(page, channel: str = ""):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{channel}" if channel else ""
    os.makedirs(DEBUG_DIR, exist_ok=True)
    screenshot_path = os.path.join(DEBUG_DIR, f"screenshot{suffix}_{ts}.png")
    log_path = os.path.join(DEBUG_DIR, f"log{suffix}_{ts}.txt")
    try:
        await page.screenshot(path=screenshot_path, full_page=True)
        print(f"[DEBUG] Screenshot saved: {screenshot_path}")
    except Exception as ex:
        print(f"[DEBUG] Could not save screenshot: {ex}")
    try:
        content = await page.content()
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[DEBUG] HTML log saved: {log_path}")
    except Exception as ex:
        print(f"[DEBUG] Could not save HTML log: {ex}")


async def _set_500_per_page(page):
    await page.click(".search-result-mention-nav.top-navigation .el-select.el-select--mini")
    await human_delay()
    clicked = await page.evaluate("""
        () => {
            const items = document.querySelectorAll('.el-select-dropdown li.el-select-dropdown__item');
            for (const item of items) {
                if (item.textContent.trim() === '500 per page') {
                    item.click();
                    return true;
                }
            }
            return false;
        }
    """)
    if not clicked:
        print("[WARNING] '500 per page' option not found in dropdown")


async def _open_files_page(page):
    await page.click("a.nav-link[href='#/files']")
    await asyncio.sleep(3)
    await page.wait_for_selector(".report-list__wrapper", timeout=15000)
    await human_delay()


def _report_card(page, report_name: str):
    return page.locator(
        ".report-list__wrapper .report-card__metadata",
        has=page.locator(".report-card__name-wrapper", has_text=report_name),
    ).first


async def _create_report(page, report_name: str):
    """Pre-create the named report on the Files page before the channel tasks start."""
    await _open_files_page(page)

    await page.click("button.create-report__button")
    await human_delay(500, 1000)

    await page.wait_for_selector("form.create-new-report-input-section input.el-input__inner", timeout=10000)
    await human_delay()
    await page.type("form.create-new-report-input-section input.el-input__inner", report_name, delay=0)
    await human_delay()

    await page.click("div.create-new-report-button-section button.add-to-report__action-add")
    await human_delay(800, 1500)

    await _open_files_page(page)
    await _report_card(page, report_name).wait_for(timeout=15000)
    print(f"[INFO] Report '{report_name}' created and confirmed.")


async def _add_to_report(page, report_name: str, tag: str):
    """Add every search-result page to the pre-existing report."""
    page_num = 1
    duplicate_texts = (
        "Adding them again would create duplicates within the report.",
        "Adding it again would create a duplicate within the report.",
    )

    while True:
        print(f"[INFO] [{tag}] Processing page {page_num}...")

        await page.wait_for_selector(".toolbar__wrapper span.el-checkbox__inner", timeout=10000)
        await human_delay()
        await page.click(".toolbar__wrapper span.el-checkbox__inner")
        await human_delay()

        await page.wait_for_selector(".toolbar__wrapper .toolbar-options__buttons.add-to-report", timeout=10000)
        await page.click(".toolbar__wrapper .toolbar-options__buttons.add-to-report")
        await asyncio.sleep(2)

        await page.wait_for_selector("div.el-dialog[aria-modal='true']", timeout=10000)
        await human_delay(500, 1000)
        dialog = page.locator("div.el-dialog[aria-modal='true']")

        await dialog.locator(".multiselect__input").click()
        await human_delay()
        await dialog.locator(".multiselect__input").type(report_name, delay=0)
        await human_delay(500, 1000)

        await page.wait_for_selector(".multiselect__option--highlight", timeout=10000)
        await human_delay()
        await page.click(".multiselect__option--highlight")
        await human_delay()

        await dialog.locator("button.add-to-report__action-add").wait_for(timeout=10000)
        await human_delay()
        await dialog.locator("button.add-to-report__action-add").click()
        await human_delay(800, 1500)
        await asyncio.sleep(15)

        for text in duplicate_texts:
            if await page.query_selector(f"div[data-v-cadbb9ac] .message-line:has-text('{text}')"):
                print(f"[INFO] [{tag}] Duplicate warning detected, skipping...")
                await page.locator("div[data-v-cadbb9ac] .button-bar button.cancel").click()
                await human_delay()
                await asyncio.sleep(4)
                break

        next_btn = page.locator(".search-result-mention-nav.top-navigation button.btn-next")
        await next_btn.wait_for(timeout=10000)
        if await next_btn.is_disabled():
            print(f"[INFO] [{tag}] Reached last page ({page_num}). Done.")
            break

        await next_btn.click()
        await asyncio.sleep(5)
        page_num += 1


async def _login(page, username: str, password: str):
    await page.goto(CM_APP_URL, wait_until="domcontentloaded", timeout=30000)
    await human_delay()

    await page.wait_for_selector("#username", timeout=15000)
    await page.focus("#username")
    await human_delay()
    await page.type("#username", username, delay=0)
    await human_delay()
    await page.click("[name='action']")
    await human_delay(500, 1200)

    await page.wait_for_selector("#password", timeout=15000)
    await page.focus("#password")
    await human_delay()
    await page.type("#password", password, delay=0)
    await human_delay()
    await page.click("[name='action']")

    await page.wait_for_load_state("load", timeout=30000)
    await human_delay(800, 1500)

    if page.url != CM_SEARCH_URL:
        await page.click("a.nav-link[href='#/search']")
        await page.wait_for_load_state("load", timeout=30000)
        await human_delay(800, 1500)


async def _download_report(page, report_name: str, save_dir: str, filename: Optional[str] = None) -> str:
    await _open_files_page(page)

    report_card = _report_card(page, report_name)
    await report_card.wait_for(timeout=10000)
    await human_delay()

    download_btn = report_card.locator(".report-actions__button.action__download")
    await download_btn.wait_for(timeout=10000)
    await human_delay()
    await download_btn.click()

    await page.wait_for_selector("div.el-dialog[aria-modal='true']", timeout=10000)
    await human_delay(500, 1000)
    dl_dialog = page.locator("div.el-dialog[aria-modal='true']")

    csv_radio = dl_dialog.locator("span.el-radio__input:has(input.el-radio__original[value='csv'])")
    await csv_radio.wait_for(timeout=10000)
    await human_delay()
    await csv_radio.click()
    await human_delay()

    async with page.expect_download() as download_info:
        await dl_dialog.locator("button.download-report__send").click()

    download = await download_info.value
    os.makedirs(save_dir, exist_ok=True)
    save_path = unique_path(save_dir, filename or download.suggested_filename)
    await download.save_as(save_path)
    print(f"[INFO] Downloaded to: {save_path}")
    return save_path


def _exact_report_cards(page, report_name: str):
    """Every report card whose name is exactly report_name (not merely containing it)."""
    exact = re.compile(r"^\s*" + re.escape(report_name) + r"\s*$")
    return page.locator(".report-list__wrapper .report-card__metadata").filter(
        has=page.locator(".report-card__name-wrapper", has_text=exact))


# Candidate selectors, tried in order: the delete control on a report card, then the
# confirm button of the "are you sure?" dialog that follows (Element UI).
_DELETE_BUTTONS = (
    ".report-actions__button.action__delete",
    ".report-actions__button[class*='delete']",
    "[class*='action__delete']",
    "[title*='Delete' i]",
    "[aria-label*='Delete' i]",
)
# The delete dialog (seen 14/12/2026): an el-dialog whose title names the report, a text box
# (placeholder "Confirm deletion") that must hold the word "Delete", and a "Delete Report"
# button (button.delete-send) that stays disabled until it does.
_DELETE_DIALOG = "div.el-dialog[aria-modal='true']"
_CONFIRM_INPUT = "input[placeholder='Confirm deletion']"
_CONFIRM_BUTTONS = (
    "button.delete-send",
    "button:has-text('Delete Report')",
)


async def _delete_report(page, report_name: str) -> bool:
    """Delete the one report named exactly report_name. Returns True once it is gone.

    Deliberately cautious: it acts only when exactly one card has that name, and on any
    surprise it saves a screenshot and the page HTML, deletes nothing more and returns False.
    """
    try:
        await _open_files_page(page)
        cards = _exact_report_cards(page, report_name)
        count = await cards.count()
        if count != 1:
            print(f"[WARNING] Not deleting '{report_name}': {count} reports have that exact name.")
            await _save_debug_artifacts(page, "delete_report")
            return False
        card = cards.first

        button = None
        for selector in _DELETE_BUTTONS:
            candidate = card.locator(selector)
            if await candidate.count() == 1:
                button = candidate
                break
        if button is None:
            print(f"[WARNING] Could not find the delete button for '{report_name}'; report left in place.")
            await _save_debug_artifacts(page, "delete_report")
            return False
        await human_delay()
        await button.click()

        # Only the dialog that names this report: never confirm a deletion of anything else.
        dialog = page.locator(f"{_DELETE_DIALOG}:visible").filter(has_text=report_name)
        await dialog.first.wait_for(state="visible", timeout=10000)
        if await dialog.count() != 1:
            print(f"[WARNING] Delete dialog for '{report_name}' not found as expected; report left in place.")
            await _save_debug_artifacts(page, "delete_report")
            await _close_delete_dialog(page)
            return False
        dialog = dialog.first
        await human_delay(500, 1000)

        box = dialog.locator(_CONFIRM_INPUT)
        if await box.count() == 1:
            await box.fill("Delete")
            await human_delay(300, 700)

        confirm = None
        for selector in _CONFIRM_BUTTONS:
            candidate = dialog.locator(selector)
            if await candidate.count() == 1:
                confirm = candidate
                break
        if confirm is None or not await confirm.is_enabled():
            print(f"[WARNING] The 'Delete Report' button did not become clickable for '{report_name}'; "
                  "report left in place.")
            await _save_debug_artifacts(page, "delete_report")
            await _close_delete_dialog(page)
            return False
        await confirm.click()
        await dialog.wait_for(state="hidden", timeout=15000)
        await human_delay(1000, 2000)

        await _open_files_page(page)
        if await _exact_report_cards(page, report_name).count() == 0:
            print(f"[INFO] Deleted report '{report_name}' from Critical Mention.")
            return True
        print(f"[WARNING] Report '{report_name}' is still listed after deleting; left in place.")
        await _save_debug_artifacts(page, "delete_report")
        return False
    except Exception as e:
        print(f"[WARNING] Could not delete report '{report_name}': {e}")
        await _save_debug_artifacts(page, "delete_report")
        await _close_delete_dialog(page)
        return False


async def _delete_failed_report(page, report_name: str, wanted: bool, info: Optional[dict]):
    """After a failed attempt, delete its half-built report too, so failures don't pile up
    in the account. Skipped when the browser is gone (e.g. Ctrl+C); the runner lists those."""
    if not wanted or page.is_closed():
        return
    print(f"[INFO] Attempt failed; deleting its report '{report_name}'.")
    deleted = await _delete_report(page, report_name)
    if info is not None:
        info["report_deleted"] = deleted


async def _close_delete_dialog(page):
    """Press Cancel on a delete dialog left open, so nothing is half-confirmed."""
    try:
        cancel = page.locator(f"{_DELETE_DIALOG} button.delete-dialog-close")
        if await cancel.count() and await cancel.first.is_visible():
            await cancel.first.click()
    except Exception:
        pass


# ── Per-channel worker ────────────────────────────────────────────────────────

async def _search_slot(page, channel: str, slot_start: str, slot_end: str, report_name: str):
    """Filter one channel to one time slot and add all results to the report."""
    media, label = search_target(channel)
    # Force a full page load. After a search the tab shows the results list, and going to
    # the same #/search URL is then only an in-page hash change: the filter panel stays
    # collapsed with no channel trees in the page, so every later window timed out.
    await page.goto("about:blank")
    await page.goto(CM_SEARCH_URL, wait_until="domcontentloaded", timeout=30000)
    await human_delay(800, 1500)

    # Open the media type's section (this only expands the panel; it does not change selection).
    await page.click(f".media-type-forms__inner span.font--bold:text-is('{media}')")

    if await page.query_selector("span.collapse-button-text:has-text('Collapse All')"):
        await page.click("span.collapse-button-text:has-text('Collapse All')")

    if media == "TV":
        # Unchanged from the original script: Europe -> United Kingdom by node id.
        await page.click("li#channelSetId-498_Europe i.jstree-icon.jstree-ocl")
        await page.click("li#None-United_Kingdom i.jstree-icon.jstree-ocl")
        locator = page.locator("#None-United_Kingdom a.jstree-anchor", has_text=label)
        await locator.wait_for(timeout=500)
    else:
        # Radio has its own tree (ids differ), so find the nodes by label inside it,
        # after waiting for the tree to load: Radio -> Europe -> United Kingdom -> station.
        root = TREE_ROOTS[media]
        await page.wait_for_selector(f"#{root}", state="visible", timeout=20000)
        await asyncio.sleep(2)  # let "Collapse All" finish before opening nodes
        for node in ("Europe", "United Kingdom"):
            await _expand_node(page, node, root)
        exact = re.compile(rf"^\s*{re.escape(label)}\s*$")
        locator = page.locator(f"#{root} a.jstree-anchor").filter(has_text=exact).first
        await locator.wait_for(timeout=10000)
    await locator.click()
    await human_delay()

    print(f"[INFO] [{label}] Filtering: {slot_start} -> {slot_end}")

    await page.fill("input[data-label='start']", slot_start)
    await page.fill("input[data-label='end']", slot_end)
    await page.click("button.search-button")
    await asyncio.sleep(2)

    try:
        await _set_500_per_page(page)
        await asyncio.sleep(5)
        await _add_to_report(page, report_name, label)
    except PlaywrightTimeoutError:
        print(f"[WARNING] [{label}] No results or timeout for {slot_start}-{slot_end}, skipping.")


async def _process_channel(page, channel: str, slots: List[Slot], report_name: str,
                           attempts: int = 2) -> List[Slot]:
    """Search every slot of one channel. A failed slot is retried once and then skipped,
    so one bad window no longer abandons the channel's later windows. Returns failed slots."""
    label = search_label(channel)
    failed = []
    for slot_start, slot_end in slots:
        for attempt in range(1, attempts + 1):
            try:
                await _search_slot(page, channel, slot_start, slot_end, report_name)
                break
            except Exception as e:
                kind = "Timed out" if isinstance(e, PlaywrightTimeoutError) else "Error"
                first_line = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
                print(f"[ERROR] [{label}] {slot_start} -> {slot_end}, attempt {attempt}/{attempts}: "
                      f"{kind}: {first_line}")
                await _save_debug_artifacts(page, f"{label}_{slot_start[11:].replace(':', '')}")
                if attempt == attempts:
                    failed.append((slot_start, slot_end))
    return failed


async def _new_browser(p, headless: bool):
    browser = await p.chromium.launch(
        headless=headless,
        args=["--disable-blink-features=AutomationControlled", "--start-fullscreen"],
    )
    # Kept from the original script. The sample exports show Critical Mention reads the
    # start/end inputs as UK broadcast time regardless of this browser timezone.
    context = await browser.new_context(
        user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0.0.0 Safari/537.36"
        ),
        viewport={"width": 1280, "height": 800},
        locale="en-US",
        timezone_id="America/New_York",
    )
    await context.add_init_script(
        "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    )
    return browser, context


# ── Channel listing (read-only: no reports, no station checkboxes) ────────────

CHANNELS_DIR = os.path.join(REPO_ROOT, "logs", "cm_channels")
LIST_MEDIA_TYPES = ("TV", "Radio")

# Every visible jstree node: id, depth, label, open/closed/leaf, selected.
_DUMP_TREE_JS = r"""
(root) => [...(root ? (document.getElementById(root) || document) : document).querySelectorAll('li.jstree-node')]
  .filter(li => li.offsetParent !== null)
  .map(li => {
    const a = li.querySelector(':scope > a.jstree-anchor');
    let depth = 0, el = li.parentElement;
    while (el) { if (el.matches && el.matches('li.jstree-node')) depth++; el = el.parentElement; }
    return {
      id: li.id,
      depth,
      label: a ? a.textContent.replace(/\s+/g, ' ').trim() : '',
      state: li.classList.contains('jstree-open') ? 'open'
           : li.classList.contains('jstree-closed') ? 'closed' : 'leaf',
      selected: !!(a && (a.classList.contains('jstree-clicked') || a.getAttribute('aria-selected') === 'true')),
    };
  })
"""

# First visible node labelled `text` (inside tree `root` if given): its id and open/closed state,
# clicking its open/close toggle when `toggle` is true.
_NODE_JS = r"""
([root, text, toggle]) => {
  const scope = root ? document.getElementById(root) : document;
  if (!scope) return null;
  for (const li of scope.querySelectorAll('li.jstree-node')) {
    if (li.offsetParent === null) continue;
    const a = li.querySelector(':scope > a.jstree-anchor');
    if (!a || !a.textContent.replace(/\s+/g, ' ').trim().startsWith(text)) continue;
    const state = li.classList.contains('jstree-open') ? 'open'
                : li.classList.contains('jstree-closed') ? 'closed' : 'other';
    if (toggle) li.querySelector(':scope > i.jstree-ocl').click();
    return {id: li.id, state};
  }
  return null;
}
"""


async def _expand_node(page, text: str, root: Optional[str] = None, timeout: float = 20) -> str:
    """Open the first visible node labelled `text` (inside tree `root` if given) and wait until it is open.

    The radio tree is still loading right after its section opens, and a node's children
    can load lazily, so this waits for the node, clicks its toggle, and re-clicks only if it
    is still closed a few seconds later. Raises RuntimeError if it never opens.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last_click = None
    while loop.time() < deadline:
        node = await page.evaluate(_NODE_JS, [root, text, False])
        if node and node["state"] == "open":
            await asyncio.sleep(1.5)  # let the children render
            return node["id"]
        if node and node["state"] == "closed" and (last_click is None or loop.time() - last_click > 5):
            await page.evaluate(_NODE_JS, [root, text, True])
            last_click = loop.time()
        await asyncio.sleep(0.5)
    raise RuntimeError(f"Could not open '{text}' in the channel tree ({root or 'page'})")


async def _dump_media_type(page, media_type: str, ts: str) -> dict:
    """Show one media type's channel tree, expand Europe -> United Kingdom, save what is there."""
    await page.goto(CM_SEARCH_URL, wait_until="domcontentloaded", timeout=30000)
    await asyncio.sleep(5)

    labels = await page.eval_on_selector_all(
        ".media-type-forms__inner span.font--bold", "els => els.map(e => e.textContent.trim())"
    )
    match = next((l for l in labels if l.lower() == media_type.lower()), None) \
        or next((l for l in labels if media_type.lower() in l.lower()), None)
    result = {"media_type_labels": labels, "clicked": match, "expanded": {}, "nodes": []}
    if not match:
        print(f"[WARNING] No media type matching {media_type!r} in {labels}")
        return result

    await page.click(f".media-type-forms__inner span.font--bold:text-is('{match}')")
    await asyncio.sleep(3)
    if await page.query_selector("span.collapse-button-text:has-text('Collapse All')"):
        await page.click("span.collapse-button-text:has-text('Collapse All')")
        await asyncio.sleep(2)

    root = TREE_ROOTS.get(media_type)
    for node in ("Europe", "United Kingdom"):
        try:
            result["expanded"][node] = await _expand_node(page, node, root)
        except RuntimeError as e:
            print(f"[WARNING] {e}")
            result["expanded"][node] = None

    result["nodes"] = await page.evaluate(_DUMP_TREE_JS, root)

    stem = os.path.join(CHANNELS_DIR, f"{media_type.lower()}_{ts}")
    try:
        await page.screenshot(path=f"{stem}.png", full_page=True)
    except Exception as ex:
        print(f"[DEBUG] Could not save screenshot: {ex}")
    with open(f"{stem}.html", "w", encoding="utf-8") as f:
        f.write(await page.content())
    return result


async def list_channels(headless: bool = True) -> Optional[str]:
    """Log in and record the TV and Radio channel trees (Europe -> United Kingdom).

    Read-only: expands tree nodes and switches media type, but creates no report,
    ticks no station and runs no search. Writes logs/cm_channels/channels_<ts>.json
    plus a screenshot and page HTML per media type. Returns the JSON path.
    """
    import json

    username, password = load_credentials()
    os.makedirs(CHANNELS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = {"generated": ts, "media_types": {}}
    json_path = os.path.join(CHANNELS_DIR, f"channels_{ts}.json")

    async with async_playwright() as p:
        browser, context = await _new_browser(p, headless)
        page = await context.new_page()
        try:
            print("[INFO] Logging in...")
            await _login(page, username, password)
            for media_type in LIST_MEDIA_TYPES:
                print(f"[INFO] Reading the {media_type} channel tree...")
                try:
                    out["media_types"][media_type] = await _dump_media_type(page, media_type, ts)
                except Exception as e:
                    print(f"[ERROR] {media_type}: {e}")
                    out["media_types"][media_type] = {"error": str(e)}
                    await _save_debug_artifacts(page, f"list_{media_type}")
        except Exception as e:
            print(f"[ERROR] {e}")
            await _save_debug_artifacts(page, "list_channels")
        finally:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
            await context.close()
            await browser.close()

    for media_type, res in out["media_types"].items():
        nodes = res.get("nodes", [])
        print(f"[INFO] {media_type}: {len(nodes)} visible tree nodes "
              f"(media types on page: {res.get('media_type_labels')}, expanded: {res.get('expanded')})")
    print(f"[INFO] Saved: {json_path}")
    return json_path


# ── Orchestrator ──────────────────────────────────────────────────────────────

async def run(
    start: datetime,
    end: datetime,
    slots: Dict[str, List[Slot]],
    report_name: str,
    headless: bool = True,
    save_dir: str = INPUT_DIR,
    filename: Optional[str] = None,
    max_parallel: int = 6,
    delete_after: bool = False,
    info: Optional[dict] = None,
) -> Optional[str]:
    """Log in, build the report, download it as CSV. Returns the saved path, or None on failure.

    delete_after: delete the report from Critical Mention once the CSV is saved (a failed
    delete is reported but does not fail the run). info, if given, is filled with
    failed_windows (channel, (start, end)) and report_deleted.
    """
    if info is not None:
        info.update(failed_windows=[], report_deleted=False)
    username, password = load_credentials()

    async with async_playwright() as p:
        browser, context = await _new_browser(p, headless)

        login_page = await context.new_page()
        save_path = None
        created = False
        try:
            print("[INFO] Logging in...")
            await _login(login_page, username, password)

            print(f"[INFO] Creating report: {report_name}")
            await _create_report(login_page, report_name)
            created = True

            channels = list(slots)
            print(f"[INFO] Processing channels: {[search_label(c) for c in channels]}")
            # At most max_parallel channel tabs at once (13 channels would otherwise open 13 tabs).
            sem = asyncio.Semaphore(max(1, max_parallel))

            async def worker(channel):
                async with sem:
                    page = await context.new_page()
                    try:
                        return await _process_channel(page, channel, slots[channel], report_name)
                    finally:
                        await page.close()

            tasks = [worker(channel) for channel in channels]

            results = await asyncio.gather(*tasks, return_exceptions=True)
            failures = []
            for channel, result in zip(channels, results):
                if isinstance(result, Exception):
                    print(f"[ERROR] Channel '{channel}' task failed: {result}")
                    failures += [(channel, s) for s in slots[channel]]
                elif result:
                    failures += [(channel, s) for s in result]
            if info is not None:
                info["failed_windows"] = failures
            if failures:
                print(f"[WARNING] {len(failures)} window(s) could not be added to the report:")
                for channel, (s, e) in failures:
                    print(f"           {search_label(channel):<20} {s} -> {e}")
            else:
                print("[INFO] Every window was searched and added to the report.")

            print("[INFO] All channels done. Waiting 25 seconds before download...")
            await asyncio.sleep(25)

            print("[INFO] Refreshing main tab before download...")
            await login_page.reload(wait_until="domcontentloaded", timeout=30000)
            await asyncio.sleep(5)

            print("[INFO] Downloading report...")
            save_path = await _download_report(login_page, report_name, save_dir, filename)

            if delete_after:
                deleted = await _delete_report(login_page, report_name)
                if info is not None:
                    info["report_deleted"] = deleted

        except PlaywrightTimeoutError as e:
            print(f"[ERROR] Timed out: {e}")
            await _save_debug_artifacts(login_page)
            await _delete_failed_report(login_page, report_name, created and delete_after, info)
        except Exception as e:
            print(f"[ERROR] Unexpected error: {e}")
            await _save_debug_artifacts(login_page)
            await _delete_failed_report(login_page, report_name, created and delete_after, info)
        finally:
            await context.close()
            await browser.close()

    return save_path
