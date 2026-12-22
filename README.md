# CFMM Broadcast Diarization

> **New here, or not a programmer?** Read **[GUIDE.md](GUIDE.md)**: a step-by-step, plain-language walkthrough of setup, downloading transcripts and producing the "who said what" spreadsheet. This README is the shorter technical reference.

**In one sentence:** this project downloads transcripts of UK TV and radio news from Critical Mention and turns them into an Excel file showing who said what, turn by turn.

## Description

This pipeline downloads (optionally) and processes raw broadcast transcript exports from Critical Mention and produces a structured, speaker-attributed dialogue dataset in Excel format. Critical Mention transcripts arrive as one unpunctuated stream of words with no speaker names, so the pipeline cleans, filters, segments and **diarizes** them (splits the text into turns and labels each turn with its speaker), mainly using Google's Gemini AI, with a local punctuation model as a fallback.

The output is a windowed Excel file where each row represents a contiguous broadcast window — consecutive transcript groups merged within a configurable time threshold — enriched with stitched dialogue and a speaker-labelled diarized version.

---

## Pipeline Workflow

There are two engines. The **window engine** is the default (see [below](#window-engine-default---engine-window)). The table here describes the older **legacy engine**, still available with `--engine legacy`:

| Step | Name | Description |
|------|------|-------------|
| 1 | **Ingest** | Loads the Critical Mention CSV export and filters rows to known news broadcast windows |
| 2 | **Group** | Consolidates consecutive 1-minute transcript fragments from the same channel and date into unified blocks (up to `GROUP_MAX_MINUTES`) |
| 3 | **Relevance Filtering** | Uses a Gemini LLM to discard non-news content (ads, weather, sport, etc.), keeping only groups relevant to the research focus |
| 4 | **Punctuation Restoration** | Uses a Gemini LLM to restore punctuation and casing to raw unpunctuated transcripts; falls back to a local model on safety blocks |
| 5 | **Token Count** | Classifies each group as `OVER` or `UNDER` a token threshold; `OVER` groups are routed to an indexed variant of the segmenter and attributor |
| 6 | **Segmentation** | Uses a Gemini LLM to split each group at speaker-change boundaries, producing ordered verbatim segments with no attribution yet |
| 7 | **Attribution** | Uses a Gemini LLM to assign each segment a speaker name, role, speaker type, confidence score, and a cleaned dialogue text |
| 8 | **Verification** | Re-checks attributions below the confidence threshold using a Gemini LLM; corrects speaker and role where needed. It never replaces a name or clip label with a bare role ("Host / Dawn" stays, not "News Anchor"), unless the name is only addressed in that line ("And actually, Stefan, ...") |
| 9 | **Boundary Stitching** | Merges the last dialogue of one group with the first of the next when the speaker (and, in the window engine, the content label) is the same, eliminating artificial cross-group splits. Groups more than `GROUP_MAX_MINUTES` apart are a break in the broadcast and are never merged |
| 10 | **Export** | Merges consecutive groups into broadcast windows, builds the `final` table, and writes it to Excel |

Progress is persisted to a local SQLite database after each step, so interrupted runs resume where they left off rather than restarting from scratch.

### Window engine (default, `--engine window`)

Built for the recent exports, which arrive **already punctuated** (97% of December 2026 rows). It makes one Gemini call per 5-minute chunk instead of five calls per 5-minute group. On the December bake-off sample it beat the legacy engine on speaker changes, speaker grouping and names, at a lower cost (see [the bake-off](#choosing-a-model-the-bake-off)):

| Step | Name | Description |
|------|------|-------------|
| 1–2 | **Ingest, Group** | As above |
| 3 | **Punctuation gate** | A code check sends only groups that arrived without punctuation to the punctuation agent; the rest are used as they are (`punctuation_source = source`). Groups with no text at all get the status `EMPTY`: they are never sent to a model, have no turns, and are not counted as failures |
| 4 | **Window diarization** | Each run of one programme is cut into chunks of up to `WINDOW_MAX_MINUTES` (5), with the previous `WINDOW_CONTEXT_MINUTES` (30) shown read-only so names introduced earlier carry over. The model sees numbered sentence units and returns a speaker roster plus, per turn, a unit range, speaker, confidence and a **content label** (`news`, `advert`, `promo`, `weather`, `sport`, `other`). Turn text is rebuilt **verbatim** from the units (only `>>` markers removed), so quotes match Critical Mention exactly and output tokens stay small |
| 5 | **Verification** | Only with `--verify` |
| 6–7 | **Stitching, Export** | As above |

Differences from the legacy engine:

- **Nothing is filtered out.** Non-news turns are kept and tagged; the export shows them as `**Speaker ( Voiceover )** [advert] : ...` and the `content_mix` column gives each window's share of words per label.
- **Text is not rewritten.** Filler words and ASR misspellings stay as broadcast.
- **Safety blocks cost at most one 5-minute group.** A refused chunk is retried group by group; a group that is still refused gets one `UNKNOWN` turn flagged `BLOCKED_WINDOW`.
- **`--batch`** sends every chunk as one [Gemini Batch API](https://ai.google.dev/gemini-api/docs/batch-mode) job at half price. Results take minutes to hours; the job name is saved next to the database, so rerunning the same command resumes the job instead of paying twice, also when the run stopped while it was storing the results. Chunks the batch could not finish are retried in realtime. If the whole job fails, expires or is cancelled, the run stops rather than sending everything at the realtime price: rerun the command to submit a new job, or drop `--batch`.
- **Thinking is set to `LOW`** (`WINDOW_THINKING_LEVEL`, or `GEMINI_THINKING_LEVEL` in `.env`). Thinking tokens are billed as output; the window engine counts them in its cost, the legacy stages do not.

```powershell
python main.py --filename critical_mention_2026-12 --limit 300   # realtime test
python main.py --filename critical_mention_2026-12 --batch        # full month, half price
```

Which model to use is decided by the bake-off below, not by price tables.

---

## Project Structure

```
cfmm-broadcast-diarization/
│
├── GUIDE.md                    # Plain-language, step-by-step guide for new users
├── setup.bat                   # One-time setup: .venv, packages, Chromium, folders, .env
├── .env.example                # Sample settings file; copy to .env and fill in (never commit .env)
├── main.py                     # Entry point — parses CLI args and runs the pipeline
├── extract.py                  # Downloads a Critical Mention CSV into data/input/ (optional --diarize)
├── extract_range.py            # Long ranges (e.g. a year) one day at a time: resumable, checked, monthly files
│
├── extractor/
│   ├── critical_mention.py     # Playwright automation of the Critical Mention web app
│   ├── build_schedule.py       # Builds config/news_sched.csv from the monitoring schedule xlsx
│   ├── batch.py                # Day-by-day runner, daily checks, manifest, monthly assembly
│   └── assemble.py             # python -m extractor.assemble: monthly CSVs from day files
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
│   ├── speaker_labels.py       # Reads speaker labels: named, generic role or clip; merges same-person labels
│   ├── csv_loader.py           # Critical Mention CSV ingestion and news-window filtering
│   ├── prompt_loader.py        # Loads YAML prompt templates
│   ├── progress.py             # Async progress bar utility
│   └── logger.py               # Coloured console + file logger
│
├── config/
│   ├── constants.py            # All tunable settings (concurrency, costs, thresholds, etc.)
│   ├── Broadcast_Monitoring_Schedule_Merged.xlsx  # Monitoring schedule (edit this)
│   └── news_sched.csv          # Generated from the xlsx: what extract.py searches and ingest filters on
│
├── prompts/                    # YAML prompt templates for each Gemini agent
├── tests/                      # Offline tests: python -m unittest discover -s tests -v
├── model/                      # Old DeBERTa checkpoint, used only by archive/ (not tracked; not needed to run)
├── data/
│   ├── input/                  # Place Critical Mention CSV exports here
│   └── output/                 # Excel output written here
└── logs/                       # Per-run log files (not tracked in git)
```

---

## Setup Instructions

Full beginner walkthrough: [GUIDE.md, Part 1](GUIDE.md#part-1-one-time-setup-about-1530-minutes-mostly-waiting).

### 1. Prerequisites

- Windows, with **Python 3.11, 3.12 or 3.13** (torch 2.7.1 has no wheels for 3.14+). Install with `winget install --id Python.Python.3.13` if needed.
- A **Google Gemini API key** (the password that lets the pipeline use Gemini): https://aistudio.google.com/apikey
- A **Critical Mention** login (only for `extract.py`, which downloads the transcripts)

### 2. Run the setup script

Double-click **`setup.bat`** in the project folder, or run it from a terminal there:

```powershell
.\setup.bat
```

It is safe to run again; it reuses whatever is already installed. It:

1. finds Python 3.11–3.13;
2. creates a **virtual environment** in `.venv` (a private folder of packages for this project only);
3. installs `requirements.txt` into it (about 1 GB the first time, mostly torch);
4. installs Chromium for `extract.py` (`playwright install chromium`);
5. creates `data\input`, `data\output` and `logs`;
6. creates `.env` from `.env.example` if there is no `.env` yet (an existing `.env` is never touched);
7. checks that every package imports, and lists any `.env` keys that are still empty.

Manual alternative: `python -m venv .venv`, activate it, `pip install -r requirements.txt`, `playwright install chromium`, and copy `.env.example` to `.env`.

### 3. Fill in `.env`

`.env` is the private settings file. `.env.example` is the sample to copy, with every key explained. Fill in:

| Key | Needed by | What it is |
|---|---|---|
| `GOOGLE_API_KEY` | `main.py` | Gemini API key |
| `GEMINI_MODEL` | `main.py` | Gemini model name; keep `gemini-3.1-flash-lite` |
| `CM_USERNAME`, `CM_PASSWORD` | `extract.py` | Critical Mention login |

The Critical Mention keys are `CM_USERNAME` / `CM_PASSWORD`, not `USERNAME` / `PASSWORD`, because on Windows `USERNAME` is already set to your PC account name. `.env` is git-ignored; never commit or share it.

### 4. Activate the environment (every new terminal)

```powershell
.venv\Scripts\Activate.ps1          # PowerShell; the prompt then starts with (.venv)
.venv\Scripts\activate.bat          # Command Prompt
```

If PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 5. Add your input data

Either download it with the extractor (next section), or export it from the Critical Mention web app by hand and place it in the `data/input/` folder (or the input folder you set, see below). The CSV must contain these columns:

```
Broadcast Date, Broadcast Time, Program Title, Channel Name, Plain Text
```

### Where files are kept

Inputs go in `data/input/` and results in `data/output/` inside this project, unless `DIARIZATION_DATA_DIR` is set in `.env`; then they go in `<that folder>/input/` and `<that folder>/output/`. A relative path is taken from the project folder. In the CFMM workspace, where this project is a submodule, set it so that data stays outside the submodule:

```
DIARIZATION_DATA_DIR=../../data/broadcast-diarization
```

The paths are resolved in [config/paths.py](config/paths.py). Working databases (`<filename>.db`), logs and `eval/out/` stay in the project folder.

### Quick start

```powershell
.venv\Scripts\Activate.ps1
python extract.py --date_start "12/11/2026 12:00 AM" --date_end "12/11/2026 11:59 PM"   # download 11 Dec 2026 (dates are MM/DD/YYYY, UK time)
python main.py --filename critical_mention_2026-12-11 --limit 50                          # cheap test on 50 rows
python main.py --filename critical_mention_2026-12-11                                     # full run -> data/output/critical_mention_2026-12-11_dialogues.xlsx
```

Rough cost (window engine, `gemini-3.1-flash-lite`, December 2026 bake-off): about $0.07 of Gemini usage per broadcast hour in realtime, or $0.035 with `--batch`. A full day of all 13 channels (about 67 broadcast hours) is roughly $4.60 realtime or $2.30 batch; a full month is roughly $135 or $67. The legacy engine cost at least $0.08 per hour. The exact cost is printed at the end of every run.

---

## Extracting from Critical Mention

`extract.py` logs in to the Critical Mention web app with Playwright, creates a report, searches each channel's scheduled time windows from `config/news_sched.csv` (TV or Radio → Europe → United Kingdom → channel), adds every result page to the report, and downloads it as CSV into `data/input/`. It then checks the file has the required columns and prints the `main.py` command to run.

```bash
# Yesterday (UK time): every scheduled channel, only its scheduled windows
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
| `--slots schedule\|full` | `schedule` (default): search only each channel's windows from `news_sched.csv` that fall in the range. `full`: search the whole range for every channel; the ingest step still filters to the windows |
| `--max_parallel <n>` | Channels searched at the same time, one browser tab each (default 6) |
| `--headless True\|False` | `False` opens a visible browser window, useful when something breaks |
| `--diarize` | After a successful download, run `main.py` on it |
| `--channels <name> …` | Only these channels, by call sign (e.g. `--channels BBC2 BBCR4FM LBC`). Default: every channel in `news_sched.csv`. Channels not in the schedule need `--slots full` |
| `--dry_run` | Print the channels and search slots, then exit without logging in |
| `--list_channels` | Log in and save the TV and Radio channel lists (Europe → United Kingdom) to `logs/cm_channels/`. Read-only: creates no report, ticks no station, runs no search |
| `--check <csv>` | Check an existing CSV's columns and channels against the pipeline; no login |

The downloaded file is named after the broadcast range, not the download date: `critical_mention_2026-12-12.csv` for a whole day, `critical_mention_2026-12-12_1300-1400.csv` for part of one, `critical_mention_2026-12-10_to_2026-12-12.csv` for several days, with `_full` added for `--slots full`. `--dry_run` prints the name. If it already exists in `data/input/`, `_2`, `_3`… is appended instead of overwriting. Diarize it with `python main.py --filename critical_mention_2026-12-12`.

**Schedule.** `config/Broadcast_Monitoring_Schedule_Merged.xlsx` is the schedule to edit (one row per programme: Channel, Programme, Day, Start, End). `config/news_sched.csv` is generated from it, and both the extractor (which windows to search) and the ingest step (which rows to keep) read the CSV. After editing the xlsx, regenerate it:

```bash
python -m extractor.build_schedule --check   # preview
python -m extractor.build_schedule           # write config/news_sched.csv
```

`extract.py` warns when the CSV no longer matches the xlsx. Conversion rules: a blank Day means every day; `Mon–Fri` style ranges, single days, `Weeknights` (Mon–Fri) and `Weekend` (Sat–Sun) are understood; a slot that runs past midnight (e.g. 22:00–01:00) is split across the two days; channel codes (`BBC1LDN`, `GB News`, `LBC`, …) become the channel names Critical Mention exports use. Rows without times are skipped with a warning unless `DEFAULT_TIMES` in `extractor/build_schedule.py` covers them: Sky News *Politics Hub* (Mon–Fri 18:00–23:59) and GB News *Other opinion shows* (Sat–Sun 18:00–23:59) until real times are filled in the xlsx. At ingest, rows from a channel the schedule doesn't list at all are kept; rows from a listed channel outside its windows (including days it has none) are dropped.

**Channels.** `CHANNEL_TARGETS` in `extractor/critical_mention.py` maps each channel to its media type (TV or Radio) and its label in Critical Mention's channel tree; `--list_channels` shows the labels available. Supported: BBC One London, BBC Two, ITV London, Channel 4, Channel 5, Sky News, GB News, and radio stations BBC Radio 4 (`BBCR4FM`), 5 Live (`BBCR5L`), World Service (`BBCWS`), LBC (`LBC FM`), LBC News (`LBC AM`) and Times Radio. A new channel needs a `CHANNEL_TARGETS` entry before it can go in the xlsx.

**Caveats.**
- The extractor automates Critical Mention's website, not an official API. When their UI changes (menus, CSS classes), steps can time out; screenshots and page HTML are saved to `logs/extractor_debug/`. Check that automated access is allowed under your account's terms before using it.
- A full day for six channels takes a while: each result page is added to the report with deliberate pauses.

---

## Extracting a long range (e.g. all of 2026)

`extract_range.py` runs the extractor **one day at a time**, so a failure costs at most one day. Each day gets its own Critical Mention report and its own CSV, which is checked against the schedule before it counts. Progress is kept in a manifest, so an interrupted run resumes where it stopped.

```powershell
python extract_range.py --from 2026-01-01 --to 2026-12-31 --dry_run   # plan only: days, windows, minutes per month
python extract_range.py --from 2026-01-01 --to 2026-12-31             # run; rerun the same command to resume
python -m extractor.assemble --month 2026-01                          # build one monthly CSV by hand
```

```
data/input/2026/manifest.json                     status of every day
data/input/2026/days/critical_mention_2026-01-01.csv   one checked CSV per day (kept)
data/input/critical_mention_2026-01.csv           monthly file, built when every day of the month is finished
```

- **Days not yet over are skipped:** `--to` is capped at yesterday (UK time); rerun later with the same `--from` to add the rest.
- **Checks per day:** required columns; every row dated that day; only expected channels; duplicates counted; coverage = minutes found / minutes scheduled. `done` needs >= 95% coverage and no empty window. If the same minutes are missing on two attempts in a row, the day is accepted as `gaps` (Critical Mention doesn't have them, e.g. a programme off air on a bank holiday). The time-zone label in the file (`GMT`/`BST`) is recorded per day.
- **Retries:** each search window is retried once; each day up to `--max_attempts` (default 3) times, waiting 1, 5 then 15 minutes; failed days get a second pass at the end. A worse retry never replaces a better file.
- **Circuit breaker:** after `--stop_after_failures` (default 3) failed days in a row, the run stops: that pattern means login, a site change or access being blocked, not a bad day. Fix it and rerun the same command.
- **Safe writes:** downloads land in a staging folder and are moved into `days/` only after passing the checks; the manifest is replaced atomically, so a crash never leaves a half-written file.
- **Reports:** each day's report is deleted from Critical Mention after its CSV is saved (`--keep_reports` to keep them). The delete acts only on the report with that day's exact, unique name; if it can't confirm the delete it leaves the report and saves a screenshot to `logs/extractor_debug/`. A failed attempt deletes its own report too. Reports it could not confirm deleted (e.g. after Ctrl+C) are listed in the manifest and in the end-of-run summary; `python -m extractor.delete_reports --leftovers` deletes them (only exact `Auto ...` names it created).
- **Stopping:** one Ctrl+C stops the run; rerun the same command to resume.
- **Sleep:** Windows is asked not to sleep while the run is going (released when it ends; no settings changed).
- **Monthly files:** built automatically at the end of a run for every month whose days are all `done`/`gaps`; `python -m extractor.assemble --all` rebuilds them, `--allow_incomplete` builds a month with days missing and lists them. Diarize with `python main.py --filename critical_mention_2026-01`.
- **Tests:** `python -m unittest discover -s tests -v` runs the offline tests (no login, no cost).

Full year 2026 (to 13 Dec): 347 days, 9,756 search windows, about 1.32 million scheduled minutes; roughly 6 minutes per weekday and 3–4 per weekend day, so about 33 hours of extraction.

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
| `--engine window\|legacy` | `window` (default): see [Window engine](#window-engine-default---engine-window). `legacy`: the five-stage pipeline |
| `--batch` | Window engine: one Gemini Batch API job at half price; rerun to resume |
| `--verify` | Window engine: also re-check turns below `VERIFICATION_CONFIDENCE_THRESHOLD` |
| `--export_only` | Rebuild the windows and write the outputs again from the existing working database, without calling Gemini |
| `--no_xlsx` | Write only the SQLite results file, not the Excel workbooks |
| `--no_discussions` | Skip the [discussion finder](#discussions), which otherwise runs after export |
| `--discussions_only` | Run only the discussion finder, on the results an earlier run wrote (add `--batch` for half price) |
| `--discussions_scope keywords\|all` | Programmes the discussion finder reads: `keywords` (default) = those with a search-term match; `all` = every programme |

### `--test` step options

```
group | relevance | punctuation | count | segmentation | attribution
```

With the window engine only `group`, `punctuation` and `attribution` apply (`attribution` stops after diarization, before the export).

**Example — run only through the relevance filter of the legacy engine on 50 rows:**

```bash
python main.py --filename "my_export" --limit 50 --engine legacy --test relevance
```

---

## Output

Two files are written to `data/output/`:

- **`<filename>.sqlite`: the results.** Full text with nothing cut off, stable IDs, and a record of how the data was made. Use this for analysis and for combining months.
- **`<filename>_dialogues.xlsx`: a copy for reading** (skip it with `--no_xlsx`). Excel cuts any cell off at 32,767 characters, and most whole-programme windows are longer than that, so `diarized_dialogue` and `stitched_dialogue` on its `windows` sheet are often truncated; its `turns` sheet is complete. A sheet also stops at 1,048,576 rows, about four months of turns.

The working database in the project folder (`<filename>.db`) is pipeline state, not a deliverable: its layout changes with the pipeline and every rerun writes to it.

A window is formed by merging consecutive grouped transcript blocks whose broadcast times are within `GROUP_MAX_MINUTES` of each other.

### The SQLite results file

Open it from Python (`sqlite3`, `pandas.read_sql`), R, DuckDB, or the free [DB Browser for SQLite](https://sqlitebrowser.org/) app. Tables (layout version in `meta.schema_version`, currently 2; see [utils/results_db.py](utils/results_db.py)):

| Table | One row per | Key columns |
|---|---|---|
| `windows` | broadcast window | `window_id` (`"<date> <start time> <channel>"`), `broadcast_date`, `start_time`, `end_time`, `channel_name`, `program_title`, `duration_min`, `n_turns`, `speakers`, `content_mix`, `stitched_dialogue`, `diarized_dialogue`, `keyword_hits`, `keyword_turns`, `keyword_terms` |
| `turns` | speaker turn | `turn_id`, `window_id`, `turn_index` (reading order in the window), `broadcast_date`, `broadcast_time`, `channel_name`, `program_title`, `speaker` (as the window shows it), `speaker_raw` (as the model labelled the turn), `role`, `speaker_type`, `content`, `confidence`, `verification_score`, `block_status`, `note`, `text`, `group_id`, `keyword_hits`, `keyword_terms` |
| `runs` | pipeline run that paid for model calls | `model`, `thinking_level`, `batch`, `chunk_minutes`, `lead_in_minutes`, `prompt_file`, `prompt_sha256`, `input_tokens`, `output_tokens` (incl. thinking), `cost_usd`, `finished_at` |
| `discussions` | discussion (or headlines / filler segment) in a programme the finder read | `discussion_id`, `window_id`, `seg_index`, `kind`, `start_turn`, `end_turn` (turns.turn_index, inclusive), `start_time`, `words`, `est_minutes`, `title`, `trigger`, `continues`, `relation`, `model_relation`, `via_proxy`, `stands_in_for`, `adjacent_topic`, `confidence`, `review_flag`, `naming_test`, `quotes_verified`, `evidence`, `reasoning`, `keyword_hits`, `keyword_terms`. Present once the [discussion finder](#discussions) has run |
| `meta` | setting | `schema_version`, `source_file`, `written_at`, `pipeline_commit`, `keyword_file`, `keyword_file_sha256`, `keyword_terms`, and after the discussion finder `discussions_model`, `discussions_definitions_sha256`, `discussions_scope`, `discussions_programmes`, `discussions_cost_usd` |

#### Keyword columns

Every turn and window records how often the Muslim/Islam search terms occur in it. The terms are in
[config/muslim_filters.txt](config/muslim_filters.txt), kept in Critical Mention's own search form
(`"Islam" OR "Muslim" OR ...`), so the same file can be pasted into a Critical Mention search. Matching
is whole-word and case-insensitive; straight and curly apostrophes count as the same; at any position
the longest term wins (`Shia's` counts once). See [utils/keywords.py](utils/keywords.py).

- `keyword_hits`: occurrences; `keyword_turns` (windows only): turns with at least one;
  `keyword_terms`: which terms, most frequent first, e.g. `Muslim (4), Mosque`.
- Counted when the results are written, so after editing the list run `--export_only`: no Gemini calls.
  Set `DIARIZATION_KEYWORDS_FILE` in `.env` to use another list. With no list the columns are empty
  (NULL), never 0.
- They find what is **said**. A passage about Muslims that names none of the terms (a crime
  attributed to a religion without naming it) has `keyword_hits = 0`.

#### Discussions

The keyword columns find words; the **discussion finder** ([pipeline/discussions.py](pipeline/discussions.py))
finds the **discussions** about Muslims or Islam, including ones that never use a listed term. It runs
after export, by default only on programmes with a keyword match (`--discussions_scope all` reads
every programme):

1. **Boundaries:** one call reads a whole programme and returns where each discussion starts. A
   discussion runs from where its topic is raised (the host's set-up, the newsreader's lead-in) to
   where the programme moves on, so it keeps the context of why it happened.
2. **Relation:** one call per discussion classifies it as `direct`, `passing`, `reference` or `none`
   under [config/discussion_definitions.md](config/discussion_definitions.md), with verbatim evidence.
3. **Checks in code:** `direct` and `passing` need Muslims or Islam **named** in an evidence quote.
   A `passing` verdict without that becomes `none`, unless it rests on a stand-in for the group
   ("passing by proxy"). Every `reference` and every passing-by-proxy verdict gets a `review_flag`
   for a person to check: in the pilot about 1 in 60 segments, and 3 of 7 flagged were wrong.

The results file gets the `discussions` table (turn ranges, not text: join on `turns`), and
`<name>_discussions.xlsx` is written beside it with `related`, `flagged`, `programmes` and
`all_segments` sheets. Model answers are cached under `<data folder>/cache/discussions/<name>/`, each
tagged with the definitions section it used: after editing the definitions, `--discussions_only`
redoes only the step that depends on the changed section. In the December pilot it cost about
$0.03–0.06 per programme in realtime; `--batch` halves that.

```sql
-- Discussions about Muslims or Islam, with their text
SELECT d.window_id, d.title, d.relation, d.review_flag, group_concat(t.text, ' ') AS text
FROM discussions d JOIN turns t
  ON t.window_id = d.window_id AND t.turn_index BETWEEN d.start_turn AND d.end_turn
WHERE d.relation IN ('direct', 'passing', 'reference')
GROUP BY d.discussion_id ORDER BY d.window_id, d.seg_index;
```

```sql
-- Programmes that mention the terms, most mentions first
SELECT window_id, program_title, keyword_hits, keyword_terms
FROM windows WHERE keyword_hits > 0 ORDER BY keyword_hits DESC;
```

```sql
-- Who spoke most in news, by channel
SELECT channel_name, speaker, count(*) AS turns
FROM turns WHERE content = 'news'
GROUP BY 1, 2 ORDER BY turns DESC LIMIT 20;

-- One programme in reading order
SELECT speaker, content, text FROM turns
WHERE window_id = '2026-12-11 06:00:00 BBCR5L (BBC)' ORDER BY turn_index;
```

IDs never depend on row order, so monthly files combine into one without clashes:

```sql
-- start the year file as a copy of its first month's file, then once per further month:
ATTACH 'critical_mention_2026-12.sqlite' AS m;
INSERT INTO windows SELECT * FROM m.windows;
INSERT INTO turns   SELECT * FROM m.turns;
INSERT INTO runs (finished_at, engine, model, thinking_level, batch, chunk_minutes, lead_in_minutes,
                  prompt_file, prompt_sha256, input_tokens, output_tokens, cost_usd, note)
  SELECT finished_at, engine, model, thinking_level, batch, chunk_minutes, lead_in_minutes,
         prompt_file, prompt_sha256, input_tokens, output_tokens, cost_usd, note FROM m.runs;
DETACH m;
```

### Excel columns (`windows` sheet)

| Column | Description |
|--------|-------------|
| `window_id` | Row number for the window in this workbook (the SQLite file has stable IDs) |
| `program_title` | Most frequent program title among all groups in the window |
| `channel_name` | Broadcast channel |
| `broadcast_date` | Date of the broadcast |
| `broadcast_time` | Time range of the window, first to last 1-minute clip (`HH:MM:SS - HH:MM:SS`, e.g. `07:40:00 - 07:49:00`) |
| `duration_min` | Minutes the window spans, counting both ends (`07:40`–`07:49` is 10) |
| `n_segments` | Total number of attributed dialogue turns in the window |
| `content_mix` | Window engine: share of the window's words per content label, e.g. `news 86%, advert 14%` |
| `speakers` | Unique speakers in order of first appearance, comma-separated. Labels for the same person within a window are merged into the fullest one ("Ali" into "Ali Fortescue", "Host / Dawn" into "Dawn Neesom"); the `dialogues` table keeps the original labels |
| `stitched_dialogue` | Full dialogue text, grouped by transcript block with timestamps |
| `diarized_dialogue` | Speaker-labelled dialogue; consecutive turns from the same speaker are merged under one heading |
| `keyword_hits`, `keyword_turns`, `keyword_terms` | Muslim/Islam search terms in the window: occurrences, turns containing them, which terms (see [Keyword columns](#keyword-columns)). The `turns` sheet has `Keyword Hits` and `Keyword Terms` per turn |

If `--limit` was used, the output filenames include the limit value (e.g. `my_export_limit_50.sqlite`, `my_export_limit_50_dialogues.xlsx`) so test runs do not overwrite full runs.

---

## Choosing a model: the bake-off

`eval/bakeoff.py` runs several Gemini models over the **same** fixed sample of chunks (3 per channel by default), scores each one against a reference model, and writes a side-by-side review sheet so a person can check the reference itself. Outputs go to `eval/out/` (git-ignored).

```powershell
python -m eval.bakeoff models                                    # model ids your key can use
python -m eval.bakeoff sample --csv data\input\critical_mention_2026-12.csv
python -m eval.bakeoff run --name ref --model <strongest model> --thinking HIGH
python -m eval.bakeoff run --name lite-low --model gemini-3.1-flash-lite --thinking LOW
python -m eval.bakeoff run --name flash-low --model gemini-3-flash-preview --thinking LOW
python -m eval.bakeoff score --reference ref --candidates lite-low flash-low
```

Scores per run: `turn_f1` (speaker changes in the same places), `who_is_who` (same speaker clusters, names ignored), `name_acc` (same person named, where the reference gives a name), `content_acc` / `news_agree` (content labels), `unknown`, `blocked`, and cost per broadcast hour in realtime and batch. To score the legacy engine on the same minutes: `python -m eval.bakeoff legacy_csv`, then `python main.py --filename eval_sample`, then add `--legacy_db eval_sample.db --legacy_cost <its TOTAL COST>` to `score`.

## Notes

- The pipeline is resumable. If a run is interrupted, re-running with the same `--filename` will pick up from where it left off using the SQLite database.
- LLM cost is tracked per stage and printed in full at the end of each run. See `config/constants.py` to update pricing if Gemini rates change.
- All configurable settings (concurrency, batch sizes, confidence thresholds, relevance keywords, window size) are centralised in `config/constants.py`.
- `GROUP_MAX_MINUTES` controls both how many 1-minute clips are merged into a single group (Step 2) and the maximum gap allowed when merging groups into export windows (Step 10).
