# CFMM Broadcast Diarization

## Description

This pipeline downloads (optionally) and processes raw broadcast transcript exports from Critical Mention and produces a structured, speaker-attributed dialogue dataset in Excel format. Given that Critical Mention transcripts are unpunctuated, unstructured, and lack speaker labels, the pipeline cleans, filters, segments, and diarizes them using a combination of local ML models and Gemini LLM agents.

The output is a windowed Excel file where each row represents a contiguous broadcast window — consecutive transcript groups merged within a configurable time threshold — enriched with stitched dialogue and a speaker-labelled diarized version.

---

## Pipeline Workflow

The pipeline executes the following steps in order:

| Step | Name | Description |
|------|------|-------------|
| 1 | **Ingest** | Loads the Critical Mention CSV export and filters rows to known news broadcast windows |
| 2 | **Group** | Consolidates consecutive 1-minute transcript fragments from the same channel and date into unified blocks (up to `GROUP_MAX_MINUTES`) |
| 3 | **Relevance Filtering** | Uses a Gemini LLM to discard non-news content (ads, weather, sport, etc.), keeping only groups relevant to the research focus |
| 4 | **Punctuation Restoration** | Uses a Gemini LLM to restore punctuation and casing to raw unpunctuated transcripts; falls back to a local model on safety blocks |
| 5 | **Token Count** | Classifies each group as `OVER` or `UNDER` a token threshold; `OVER` groups are routed to an indexed variant of the segmenter and attributor |
| 6 | **Segmentation** | Uses a Gemini LLM to split each group at speaker-change boundaries, producing ordered verbatim segments with no attribution yet |
| 7 | **Attribution** | Uses a Gemini LLM to assign each segment a speaker name, role, speaker type, confidence score, and a cleaned dialogue text |
| 8 | **Verification** | Re-checks attributions below the confidence threshold using a Gemini LLM; corrects speaker and role where needed |
| 9 | **Boundary Stitching** | Merges the last dialogue of one group with the first of the next when the speaker is the same, eliminating artificial cross-group splits |
| 10 | **Export** | Merges consecutive groups into broadcast windows, builds the `final` table, and writes it to Excel |

Progress is persisted to a local SQLite database after each step, so interrupted runs resume where they left off rather than restarting from scratch.

---

## Project Structure

```
cfmm-broadcast-diarization/
│
├── main.py                     # Entry point — parses CLI args and runs the pipeline
├── extract.py                  # Downloads a Critical Mention CSV into data/input/ (optional --diarize)
│
├── extractor/
│   └── critical_mention.py     # Playwright automation of the Critical Mention web app
│
├── pipeline/
│   ├── orchestrator.py         # Coordinates all steps end-to-end
│   ├── group.py                # Step 2: transcript grouping logic
│   ├── punctuation.py          # Step 4: punctuation restoration agent
│   ├── relevance.py            # Step 3: relevance filtering agent
│   ├── count.py                # Step 5: transcript size classification
│   ├── segmentation.py         # Step 6: speaker-change segmentation agent
│   ├── attribution.py          # Step 7: speaker attribution agent
│   └── verify.py               # Step 8: low-confidence verification agent
│
├── utils/
│   ├── db_manager.py           # SQLite persistence layer (including final table builder)
│   ├── csv_loader.py           # Critical Mention CSV ingestion and news-window filtering
│   ├── prompt_loader.py        # Loads YAML prompt templates
│   ├── progress.py             # Async progress bar utility
│   └── logger.py               # Coloured console + file logger
│
├── config/
│   ├── constants.py            # All tunable settings (concurrency, costs, thresholds, etc.)
│   └── news_sched.csv          # News broadcast schedule: filters input rows and lists the channels to extract
│
├── prompts/                    # YAML prompt templates for each Gemini agent
├── model/                      # DeBERTa checkpoint (not tracked in git)
├── data/
│   ├── input/                  # Place Critical Mention CSV exports here
│   └── output/                 # Excel output written here
└── logs/                       # Per-run log files (not tracked in git)
```

---

## Setup Instructions

### 1. Prerequisites

- Python 3.11 or higher
- A Google Gemini API key
- A Critical Mention account (only if you use `extract.py` to download exports)

### 2. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium   # browser used by extract.py
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite

# Critical Mention login, used only by extract.py
CM_USERNAME=your_critical_mention_login
CM_PASSWORD=your_critical_mention_password
```

The Critical Mention keys are `CM_USERNAME` / `CM_PASSWORD`, not `USERNAME` / `PASSWORD`: on Windows `USERNAME` is already set to your OS account name. `.env` is git-ignored; never commit it.

### 4. Add your input data

Either download it with the extractor (next section) or export it from the Critical Mention web app by hand and place it in the `data/input/` folder. The CSV must contain these columns:

```
Broadcast Date, Broadcast Time, Program Title, Channel Name, Plain Text
```

---

## Extracting from Critical Mention

`extract.py` logs in to the Critical Mention web app with Playwright, creates a report, searches each channel in `config/news_sched.csv` (TV → Europe → United Kingdom), adds every result page to the report, and downloads it as CSV into `data/input/`. It then checks the file has the required columns and prints the `main.py` command to run.

```bash
# Yesterday (UK time), 12:00 AM → 11:59 PM, every scheduled channel
python extract.py

# A specific range (UK time)
python extract.py --date_start "06/29/2026 12:00 AM" --date_end "06/29/2026 11:59 PM"

# Extract, then diarize the download in one go (--limit / --test are passed to main.py)
python extract.py --diarize
python extract.py --diarize --limit 50 --test relevance
```

| Flag | Description |
|------|-------------|
| `--date_start`, `--date_end` | Range to search, `"MM/DD/YYYY HH:MM AM/PM"`, UK time. Give both or neither (default: yesterday) |
| `--slots full\|schedule` | `full` (default): search the whole range for each channel; the ingest step filters to news windows later. `schedule`: search only the news windows from `news_sched.csv` (fewer clips, more searches) |
| `--headless True\|False` | `False` opens a visible browser window, useful when something breaks |
| `--diarize` | After a successful download, run `main.py` on it |
| `--channels <name> …` | Only these channels, by call sign (e.g. `--channels BBC2 BBCR4FM LBC`). Default: every channel in `news_sched.csv`. Channels not in the schedule need `--slots full` |
| `--dry_run` | Print the channels and search slots, then exit without logging in |
| `--list_channels` | Log in and save the TV and Radio channel lists (Europe → United Kingdom) to `logs/cm_channels/`. Read-only: creates no report, ticks no station, runs no search |
| `--check <csv>` | Check an existing CSV's columns and channels against the pipeline; no login |

The downloaded file is named after the broadcast range, not the download date: `critical_mention_2026-12-12.csv` for a whole day, `critical_mention_2026-12-12_1300-1400.csv` for part of one, `critical_mention_2026-12-10_to_2026-12-12.csv` for several days, with `_schedule` added for `--slots schedule`. `--dry_run` prints the name. If it already exists in `data/input/`, `_2`, `_3`… is appended instead of overwriting. Diarize it with `python main.py --filename critical_mention_2026-12-12`.

**Channels.** By default the channel list comes from `config/news_sched.csv`, the same file the ingest step filters on, so adding or removing a channel there changes both. `CHANNEL_TARGETS` in `extractor/critical_mention.py` maps each channel to its media type (TV or Radio) and its label in Critical Mention's channel tree; `--list_channels` shows the labels available. Supported so far: the six original TV channels, BBC Two, and radio stations BBC Radio 4 (`BBCR4FM`), 5 Live (`BBCR5L`), World Service (`BBCWS`), LBC (`LBC FM`), LBC News (`LBC AM`) and Times Radio. Radio is not in `news_sched.csv` yet, so extract it with `--channels` (e.g. `--channels BBCR4FM BBCR5L BBCWS LBC "LBC News" "Times Radio"`); until it is, the ingest step keeps every radio row rather than filtering it to news windows.

**Caveats.**
- The extractor automates Critical Mention's website, not an official API. When their UI changes (menus, CSS classes), steps can time out; screenshots and page HTML are saved to `logs/extractor_debug/`. Check that automated access is allowed under your account's terms before using it.
- A full day for six channels takes a while: each result page is added to the report with deliberate pauses.

---

## Running the Pipeline

```bash
python main.py --filename "your_filename"
```

The `--filename` argument should be the name of your CSV file **without** the `.csv` extension.

### Optional flags

| Flag | Description |
|------|-------------|
| `--limit [n]` | Process only the first `n` rows — useful for testing on a small sample |
| `--test [step]` | Stop the pipeline after a specific step — useful for debugging a single stage |

### `--test` step options

```
group | relevance | punctuation | count | segmentation | attribution
```

**Example — run only through the relevance filter on 50 rows:**

```bash
python main.py --filename "my_export" --limit 50 --test relevance
```

---

## Output

A `.xlsx` file is written to `data/output/` with one row per broadcast window. A window is formed by merging consecutive grouped transcript blocks whose broadcast times are within `GROUP_MAX_MINUTES` of each other.

| Column | Description |
|--------|-------------|
| `window_id` | Auto-incremented unique identifier for the window |
| `program_title` | Most frequent program title among all groups in the window |
| `channel_name` | Broadcast channel |
| `broadcast_date` | Date of the broadcast |
| `broadcast_time` | Time range of the window (`HH:MM:SS - HH:MM:SS`) |
| `duration_min` | Duration of the window in minutes |
| `n_segments` | Total number of attributed dialogue turns in the window |
| `speakers` | Unique speakers in order of first appearance, comma-separated |
| `stitched_dialogue` | Full dialogue text, grouped by transcript block with timestamps |
| `diarized_dialogue` | Speaker-labelled dialogue; consecutive turns from the same speaker are merged under one heading |

If `--limit` was used, the output filename will include the limit value (e.g. `my_export_limit_50_dialogues.xlsx`) so test runs do not overwrite full runs.

---

## Notes

- The pipeline is resumable. If a run is interrupted, re-running with the same `--filename` will pick up from where it left off using the SQLite database.
- LLM cost is tracked per stage and printed in full at the end of each run. See `config/constants.py` to update pricing if Gemini rates change.
- All configurable settings (concurrency, batch sizes, confidence thresholds, relevance keywords, window size) are centralised in `config/constants.py`.
- `GROUP_MAX_MINUTES` controls both how many 1-minute clips are merged into a single group (Step 2) and the maximum gap allowed when merging groups into export windows (Step 10).
