# Step-by-step guide: from TV and radio broadcasts to a "who said what" spreadsheet

This guide is for anyone, including people who have never used a terminal or Python before. Follow it top to bottom the first time. After that, you only need **Part 3** (getting the transcripts; **Part 3b** for a whole year) and **Part 4** (labelling the speakers) each time.

---

## What this project does, in one sentence

It downloads written transcripts of UK news broadcasts and turns them into a spreadsheet that shows **who said what**, line by line.

### The longer version

**Critical Mention** is a website that records UK TV and radio channels (BBC, ITV, Sky News, GB News, LBC, and others) and turns everything said on air into text. But that text arrives as one long stream of words, with no punctuation and no names. It looks something like this:

> `welcome back its coming up to twenty to eleven were joined now by former police officer paul birch paul what do you make of it no good morning both it doesnt sound good`

You can't tell where the presenter stops and the guest starts. This project fixes that in two stages:

1. **Extraction** (`extract.py`) logs in to the Critical Mention website for you and downloads the transcripts for the channels and times you care about.
2. **Diarization** (`main.py`) works out who is speaking. **Diarization** means splitting a recording into turns and labelling each turn with its speaker. It uses **Gemini**, Google's AI (similar to ChatGPT), to add punctuation, find where one speaker stops and the next begins, and work out each speaker's name.

The same stretch of broadcast comes out like this:

> **Dawn Neesom:** All right, welcome back. It is coming up to 20 to 11… We're joined now by former police officer Paul Birch. Paul, what do you make of it?
>
> **Paul Birch:** No. Good morning, both… Yes, it doesn't sound good.

Think of it like this: Critical Mention gives you a recording of a dinner party typed up as one huge paragraph. This project turns it into a play script, with each line labelled by who said it.

---

## Part 0: What you need before you start

| You need | What it is | Where to get it |
|---|---|---|
| A Windows computer | The setup script is for Windows. | – |
| **Python** 3.11, 3.12 or 3.13 | Python is the programming language this project is written in. You need it installed to run the project, the way you need Word installed to open a `.docx` file. Newer versions (3.14+) won't work yet, because one of the building blocks (torch) doesn't support them. | See step 1.1 |
| The project files | The folder with all the code. | From the project owner (see step 1.2) |
| A **Gemini API key** | An **API key** is a long password that lets a program use an online service. This one lets the project use Google's Gemini AI. It starts with `AIza…`. Gemini charges a small amount per use; see "How much does it cost?" in Part 4. | From the project owner, or create your own at https://aistudio.google.com/apikey |
| A **Critical Mention** login | Your username and password for the Critical Mention website. | From the project owner or your organisation. Only needed for Part 3. If someone sends you transcript files directly, you can skip it. |
| An internet connection | Setup downloads about 1 GB the first time. | – |

---

## Part 1: One-time setup (about 15–30 minutes, mostly waiting)

You only do this once per computer.

### 1.1 Install Python (skip this if you already have it)

1. Press the **Windows key**, type `PowerShell`, and press **Enter**. A window with a dark background and a blinking cursor opens. This is a **terminal**: a window where you type commands instead of clicking buttons.
2. Type this and press **Enter**:
   ```powershell
   py --version
   ```
   - If it says `Python 3.11`, `3.12` or `3.13` (e.g. `Python 3.13.5`), you're done. Go to step 1.2.
   - If it shows an error, or a different version, install Python 3.13:
     ```powershell
     winget install --id Python.Python.3.13
     ```
     Or download it from https://www.python.org/downloads/. If you use the website's installer, **tick "Add python.exe to PATH"** on its first screen.
3. Close the PowerShell window once the install finishes. A new window will know about the newly installed Python.

### 1.2 Get the project folder

Ask the project owner for access, then do one of these:

- **Easiest:** on the project's GitHub page, click the green **Code** button, then **Download ZIP**. Right-click the downloaded file, choose **Extract All**, and put the folder somewhere easy to find, such as `Documents\cfmm-broadcast-diarization`.
- **If you use git:**
  ```powershell
  git clone https://github.com/SaintFugazi/cfmm-broadcast-diarization.git
  ```

### 1.3 Run the setup script

`setup.bat` is a small script that installs everything the project needs, so you don't have to do it piece by piece.

1. Open the project folder in **File Explorer**.
2. **Double-click `setup.bat`.** A black window opens and shows its progress in 7 steps:
   - `[1/7]` finds Python on your computer.
   - `[2/7]` creates a **virtual environment**: a private folder called `.venv` inside the project that holds this project's own copy of everything it needs, so it can't clash with anything else on your computer. Think of it as a dedicated toolbox for this one project.
   - `[3/7]` downloads and installs the building blocks (about 1 GB). **This is the slow part**: expect 5–15 minutes, depending on your internet speed.
   - `[4/7]` installs a copy of the Chromium web browser (the open-source version of Google Chrome) that `extract.py` uses to visit the Critical Mention website.
   - `[5/7]` creates the folders the project uses: `data\input`, `data\output` and `logs`.
   - `[6/7]` creates your settings file, `.env` (see step 1.4).
   - `[7/7]` checks that everything works.
3. When you see `=== Setup complete ===`, press any key to close the window.

If the window shows `[ERROR]`, read the line under it: it says what went wrong. Fix it, then double-click `setup.bat` again. Running it again is safe; it reuses anything already installed.

### 1.4 Fill in your settings file (`.env`)

The project needs your Gemini key and Critical Mention login. They go in a file called **`.env`** (short for "environment"): a plain text file that holds private settings. It stays on your computer and is never uploaded with the code.

Setup created `.env` for you by copying `.env.example`, the sample file. To fill it in:

1. In the project folder, right-click **`.env`**, choose **Open with**, then **Notepad**. If you don't see `.env`, open PowerShell in the project folder (see Part 2) and type `notepad .env`.
2. Fill in the blanks after each `=` sign. **No spaces, no quotes:**
   ```env
   GOOGLE_API_KEY=AIzaSyYourKeyGoesHere
   GEMINI_MODEL=gemini-3.1-flash-lite
   CM_USERNAME=your.name@example.org
   CM_PASSWORD=YourCriticalMentionPassword
   ```
   - `GOOGLE_API_KEY`: your Gemini API key.
   - `GEMINI_MODEL`: leave it as it is.
   - `CM_USERNAME` and `CM_PASSWORD`: your Critical Mention login. Leave them blank if you won't download transcripts yourself.
3. Save the file (**Ctrl + S**) and close Notepad.

> **Keep `.env` private.** Don't email it, paste it into chats, or upload it anywhere. Anyone with your Gemini key can spend your Gemini credit.

Setup is done.

---

## Part 2: Every time you open a new terminal

Each time you want to use the project, you need a PowerShell window that's "inside" the project folder, with the project's toolbox switched on. It takes two steps.

### 2.1 Open PowerShell in the project folder

1. Open the project folder in **File Explorer**.
2. Click in the **address bar** at the top (where the folder path is shown), type `powershell`, and press **Enter**.

A PowerShell window opens, already pointing at the project folder. The line before the cursor shows the folder, e.g. `PS C:\Users\You\Documents\cfmm-broadcast-diarization>`.

### 2.2 Switch on the project's toolbox (activate the virtual environment)

Type this and press **Enter**:

```powershell
.venv\Scripts\Activate.ps1
```

The line now starts with **`(.venv)`**, which means it worked:

```
(.venv) PS C:\Users\You\Documents\cfmm-broadcast-diarization>
```

You need to do this **once per PowerShell window**. If you close the window, do it again in the new one.

**If you see an error about "running scripts is disabled on this system",** Windows is blocking it by default. Run this once (it only affects your own user account), then try the activate command again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

---

## Part 3: Get the transcripts (extraction)

`extract.py` does by itself what you would otherwise click through by hand on the Critical Mention website:

1. It opens a hidden web browser and logs in with the `CM_USERNAME` and `CM_PASSWORD` from your `.env`.
2. For each channel, it searches only the programmes you monitor. The list comes from the **monitoring schedule** (see "Changing which programmes are monitored" below). For example, it searches BBC Radio 4 only from 13:00 to 13:45 for *The World at One*, not the whole day.
3. It collects all the results into one report, downloads it as a **CSV file** (a simple spreadsheet file that Excel can open) and saves it in `data\input`.
4. It checks the download and prints a coverage report and the next command to run.

### 3.1 The most common command: yesterday

In your activated PowerShell window (Part 2), type:

```powershell
python extract.py
```

With no extra options, it downloads **yesterday** (UK time) for every channel in the schedule.

### 3.2 A specific day or time range

Use `--date_start` and `--date_end`. **The date is written month first, US style**: `12/11/2026` means **11 December** 2026, not 12 November. Times are **UK time**, with AM/PM, and the quotes are required:

```powershell
python extract.py --date_start "12/11/2026 12:00 AM" --date_end "12/11/2026 11:59 PM"
```

That downloads all of 11 December 2026.

### 3.3 Other useful options

Add these after `python extract.py`. You can combine them.

| Option | What it does | Example |
|---|---|---|
| `--dry_run` | Shows what it *would* search (channels, times, file name) without logging in. A safe way to check before a real run. | `python extract.py --dry_run` |
| `--channels` | Only these channels. Use the short channel codes in the table below. | `--channels BBCR4FM LBC` |
| `--headless False` | Shows the browser window, so you can watch it work. Useful when something goes wrong. | `--headless False` |
| `--diarize` | Runs the diarization (Part 4) straight after downloading. | `--diarize` |
| `--slots full` | Searches the whole time range instead of only the scheduled programmes. The diarization step still keeps only the scheduled programmes. | `--slots full` |

**Channel codes** for `--channels`:

| Code | Channel | | Code | Channel |
|---|---|---|---|---|
| `BBC1LDN` | BBC One London | | `BBCR4FM` | BBC Radio 4 |
| `BBC2` | BBC Two | | `BBCR5L` | BBC Radio 5 Live |
| `ITV1LON` | ITV London | | `BBCWS` | BBC World Service |
| `C4` | Channel 4 | | `LBC` | LBC |
| `CH5` | Channel 5 | | `"LBC News"` | LBC News |
| `SKYNEWS` | Sky News | | `"Times Radio"` | Times Radio |
| `"GB News"` | GB News | | | |

Codes with a space need quotes, e.g. `--channels "Times Radio" BBCR4FM`.

### 3.4 What you'll see, and how long it takes

The window prints each channel's progress. A full day for all 13 channels takes about **5–10 minutes**. At the end you'll see something like:

```
[INFO] Downloaded to: ...\data\input\critical_mention_2026-12-11.csv
[OK] ...critical_mention_2026-12-11.csv has all required columns.
[INFO] Coverage (minutes in file / minutes in window):
...
[INFO] Next: python main.py --filename "critical_mention_2026-12-11"
```

- **The file is named after the broadcast date, not the download date**:
  - a whole day: `critical_mention_2026-12-11.csv`
  - part of a day: `critical_mention_2026-12-11_1300-1400.csv`
  - several days: `critical_mention_2026-12-10_to_2026-12-12.csv`
- If a file with that name already exists, it adds `_2`, `_3` and so on instead of overwriting it.
- **The coverage report** lists each programme slot with the minutes found compared with the minutes expected. `EMPTY` or `PARTIAL` means Critical Mention had less than expected for that slot. This is usually a gap on their side, such as a missing minute, not something you did wrong.
- A record of every run is saved in the `logs` folder.

---

## Part 3b: Getting a whole year (or any long stretch)

Downloading a year in one go would be like copying a 300-page document by hand without ever saving: one problem near the end and everything is lost. `extract_range.py` works like saving after every page instead. It downloads **one day at a time**, checks each day, and writes down which days are finished. If anything goes wrong (internet drop, computer restart, Critical Mention hiccup), you run the same command again and it carries on from the first unfinished day.

### Step 1: Look before you leap (no login, nothing downloaded)

```powershell
python extract_range.py --from 2026-01-01 --to 2026-12-31 --dry_run
```

It prints a table of how many days, search windows and minutes each month has. Days that aren't over yet are skipped automatically: on 14 December it stops at 13 December.

### Step 2: Run it

```powershell
python extract_range.py --from 2026-01-01 --to 2026-12-31
```

Leave the computer plugged in. It keeps itself awake while it runs. All of 2026 takes about **33 hours**, so it's fine to run it over several evenings: stop it with **Ctrl + C** whenever you like, and start it again with the same command.

What happens to each day:
1. It downloads the day into `data\input\2026\days\critical_mention_2026-01-01.csv` (and so on).
2. It checks the file: the right columns, every row from the right date, and how many of the scheduled minutes are actually there. **Done** means at least 95% with no programme completely missing.
3. If a check fails, it waits and tries again: after 1 minute, then 5, then 15.
4. If the same minutes are missing twice in a row, it accepts the day as **gaps**. For example, a programme that wasn't on air on Christmas Day can't be downloaded no matter how often you try.
5. It deletes that day's report from your Critical Mention account, so the account doesn't fill up with 365 reports. If an attempt fails, it deletes that attempt's report as well.

If you stop the run with **Ctrl + C** in the middle of a day, that day's report can't be deleted, because the browser has already closed. The summary at the end lists any such reports and gives you one command that deletes them:

```powershell
python -m extractor.delete_reports --leftovers
```

It only ever deletes reports the extractor created itself (names starting with `Auto `), and only when exactly one report has that name.

If **three days in a row** fail completely, it stops by itself. That usually means something that affects every day, such as an expired password, the website changing, or Critical Mention blocking the downloads. There's no point trying 300 more days until that's fixed. Fix it, then run the same command again.

### Step 3: The monthly files

When every day of a month is finished, the month is joined into one file automatically: `data\input\critical_mention_2026-01.csv`, `..._2026-02.csv`, and so on. Diarize a month the usual way:

```powershell
python main.py --filename critical_mention_2026-01
```

At the end of every run you'll see a table like this, plus a list of any days that need attention:

```
Month     done gaps failed pending no_sched     rows
2026-01     30    1      0       0        0   116904
```

To rebuild the monthly files by hand: `python -m extractor.assemble --all`. To build a month even though some days are missing (they're listed on screen): `python -m extractor.assemble --month 2026-12 --allow_incomplete`.

### Before the big run: quick checks

The first time, do these small runs in order, and only start the full year once they all look right:

| # | Command | What to look for |
|---|---|---|
| 1 | `python -m unittest discover -s tests -v` | Ends with `OK`. No login, no cost. |
| 2 | `python extract_range.py --from 2026-01-01 --to 2026-12-31 --dry_run` | A table for every month. |
| 3 | `python extract.py --date_start "01/01/2026 06:00 AM" --date_end "01/01/2026 07:00 AM"` | A file is downloaded. Proves Critical Mention still has January. |
| 4 | `python extract.py --date_start "07/15/2026 06:00 AM" --date_end "07/15/2026 07:00 AM"` and the same for `"03/29/2026 …"` | Coverage close to full, and times marked **BST**. Proves the summer clock change lines up. |
| 5 | `python extract_range.py --from 2026-01-01 --to 2026-01-03 --headless False`, press **Ctrl + C** during the second day, then run it again | Day 1 is skipped, days 2 and 3 complete. Watch that each report is deleted afterwards. |
| 6 | `python -m extractor.assemble --month 2026-01` | Refuses, because January isn't finished yet. That's correct. |
| 7 | `python extract_range.py --from 2026-01-04 --to 2026-01-10` | A full week runs unattended. Shows the real time per day, and whether Critical Mention objects to many downloads. |
| 8 | `python extract.py --check data\input\2026\days\critical_mention_2026-01-04.csv` | `has all required columns`. |

---

## Part 4: Label the speakers (diarization)

`main.py` takes a downloaded CSV and produces the "who said what" spreadsheet. Behind the scenes, it runs these steps for you, in order:

1. **Load** the CSV and keep only the scheduled news programmes.
2. **Group** the transcript, which arrives in 1-minute pieces, into 5-minute blocks.
3. **Punctuate if needed**: most transcripts now arrive with full stops and capitals already. Only blocks without them are sent to Gemini to be punctuated.
4. **Split and name**: for each 5-minute block, Gemini marks every point where the speaker changes and labels each turn with a speaker (e.g. `Paul Birch`, `Host`, `Clip - Andy Burnham`), a confidence score and a content type (`news`, `advert`, `promo`, `weather`, `sport` or `other`). It is also shown the previous 30 minutes, so it can recognise people introduced earlier. The words themselves are copied exactly from the transcript, never rewritten.
5. **Join and export**: the blocks are joined back into whole programmes and saved as an Excel file.

Nothing is thrown away: adverts, weather and sport are kept and tagged, so you can filter them out in Excel. (An older version of the pipeline, which deleted non-news and had Gemini rewrite each turn, is still available with `--engine legacy`.)

### 4.1 Always do a small test run first

Before processing a whole day, try the first 50 rows. A **row** is one minute of one channel. The test is quick and costs only a few cents:

```powershell
python main.py --filename critical_mention_2026-12-11 --limit 50
```

- `--filename` is the CSV's name **without** `.csv` on the end, as printed by `extract.py`.
- `--limit 50` processes only the first 50 rows.

Open the result (see Part 5). If it looks sensible, run the whole file.

### 4.2 The full run

```powershell
python main.py --filename critical_mention_2026-12-11
```

You'll see progress bars for each step. At the end, it prints a cost summary and the path of the Excel file.

### 4.3 How much does it cost?

The pipeline pays Gemini per use. As a rough guide from a December 2026 test: **one hour of broadcast costs about $0.07**. A full day of all 13 channels is about 4,000 rows (about 67 hours of broadcast), so roughly **$4.60**. The exact cost is printed at the end of every run.

For big jobs such as a whole month, add `--batch`. Google then processes everything as one job at **half price** (about $2.30 a day, or $67 a month), but results can take from minutes to a few hours. If you close the window while it waits, run the same command again and it picks up the same job without paying twice. If Google reports that the whole job failed, the run stops with a message instead of redoing everything at full price; run the same command again to send a new job:

```powershell
python main.py --filename critical_mention_2026-12 --batch
```

### 4.4 If it stops halfway

The project saves its progress after each step into a small database file, named after your CSV (e.g. `critical_mention_2026-12-11.db` in the project folder). If the run stops (you close the window, your internet drops, the computer sleeps), **run the exact same command again**. It picks up where it left off, and you won't pay again for work that's already done.

To start completely fresh instead, delete that `.db` file first.

### 4.5 Extract and diarize in one go

Once you trust both steps, you can do them in a single command:

```powershell
python extract.py --date_start "12/11/2026 12:00 AM" --date_end "12/11/2026 11:59 PM" --diarize
```

It won't start the diarization if any programme slot came back completely empty, so you can check the download first.

---

## Part 5: Read the results

Two files are saved in **`data\output`** (or, if `DIARIZATION_DATA_DIR` is set in your `.env` file, in the `output` folder inside that folder), named after your CSV:

- `critical_mention_2026-12-11_dialogues.xlsx`: **the spreadsheet**, for reading in Excel.
- `critical_mention_2026-12-11.sqlite`: **the complete results**, for analysis. It's a database file; open it with the free app [DB Browser for SQLite](https://sqlitebrowser.org/) or from Python or R.

A test run with `--limit 50` adds `_limit_50` to both names, so tests never overwrite real runs.

**Why two files?** Excel can hold at most 32,767 characters in one cell, and most whole programmes are longer than that. Excel silently cuts the rest off, so the `diarized_dialogue` column below is often incomplete. The spreadsheet's second sheet, `turns`, has every turn in full, one row each, and so does the `.sqlite` file. Use the `.sqlite` file for anything you'll count or quote.

Open it in Excel. **Each row is one stretch of one programme** (a "window"), e.g. GB News from 10:40 to 10:49. The columns:

| Column | What it shows | Example |
|---|---|---|
| `program_title` | The programme's name | `Britain's Newsroom` |
| `channel_name` | The channel | `GBNUK (GB News)` |
| `broadcast_date` | The date | `2026-12-11` |
| `broadcast_time` | Start and end time (UK) | `10:40:00 - 10:49:00` |
| `duration_min` | Length in minutes | `10` |
| `n_segments` | How many speaker turns were found | `20` |
| `speakers` | Everyone who spoke, in order | `Dawn Neesom, Paul Birch, Host / Andrew` |
| `stitched_dialogue` | The cleaned-up text, without speaker names | – |
| `diarized_dialogue` | **The main result**: the text split into turns, each with its speaker | `**Speaker ( Paul Birch )** : No. Good morning, both…` |
| `keyword_hits` | How many times the Muslim/Islam search terms were said in this stretch | `7` |
| `keyword_turns` | How many turns contain at least one of them | `3` |
| `keyword_terms` | Which terms, most frequent first | `Muslim (4), Mosque (2), Eid` |

The text cells are long. To read one comfortably, click the cell and widen the column, or turn on **Home → Wrap Text**. You can also copy the cell into Notepad.

**How to read the speaker labels:**
- **A name** (`Paul Birch`): the person was named on air.
- **A role** (`Host`, `Guest`, `News Anchor`, `Interviewee`): Gemini could tell the speaker's role but nobody said their name within that stretch.
- **`Clip - …`** (`Clip - Andy Burnham`, `Clip - M&S Commercial`): a recording played on air, such as a quote from a speech or an advert, rather than someone speaking live.
- **`Host / Andrew`**: the presenter, with only a first name known.

Speaker labels are Gemini's best judgement, not a guarantee. For anything you'll quote or count, spot-check it against the text.

**Finding programmes about Muslims or Islam:** filter `keyword_hits` to above 0 (on the `turns` sheet, `Keyword Hits`). The terms are the list in `config\muslim_filters.txt`, the same search used on Critical Mention. These columns only find the words themselves: a story about Muslims that never uses one of the terms shows 0. If you change the list, run `python main.py --filename <name> --export_only` to recount. It takes a minute and costs nothing.

**Finding the discussions about Muslims or Islam:** after labelling the speakers, the pipeline reads every programme with a keyword match and splits it into whole discussions, from where a topic is raised to where the programme moves on. It then decides how each discussion relates to Muslims or Islam: **direct** (they are a subject), **passing** (mentioned as an aside), **reference** (not named, but the discussion is about them by implication, e.g. a crime blamed on "Pakistani men"), or **none**. The rules it follows are written out in `config\discussion_definitions.md`. Open **`<name>_discussions.xlsx`**:

- `related`: every discussion judged direct, passing or reference, with the quotes it rests on and its transcript.
- `flagged`: the ones to **check by hand** before counting them: every "reference" and every aside by proxy. Gemini is not reliable on these on its own.
- `programmes`: one row per programme, with how many discussions of each kind it had.

To run only this step on results you already have (for example after editing the definitions), use `python main.py --filename <name> --discussions_only` (add `--batch` for half price). To skip it, add `--no_discussions`.

---

## A complete example, start to finish

Say you want to know what was said on BBC Radio 4 and LBC on 11 December 2026. Setup (Part 1) is already done.

1. Open the project folder, type `powershell` in the address bar, and press Enter.
2. Activate the toolbox:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
3. Check what it will search:
   ```powershell
   python extract.py --date_start "12/11/2026 12:00 AM" --date_end "12/11/2026 11:59 PM" --channels BBCR4FM LBC --dry_run
   ```
   It lists each Radio 4 and LBC programme slot for that day (e.g. Radio 4 `01:00 PM -> 01:45 PM`) and the file name it will use: `Will save as: data/input/critical_mention_2026-12-11.csv`.
4. Download it for real (the same command without `--dry_run`):
   ```powershell
   python extract.py --date_start "12/11/2026 12:00 AM" --date_end "12/11/2026 11:59 PM" --channels BBCR4FM LBC
   ```
   A few minutes later: `[INFO] Downloaded to: …\data\input\critical_mention_2026-12-11.csv`.
5. Test on 50 rows:
   ```powershell
   python main.py --filename critical_mention_2026-12-11 --limit 50
   ```
6. Open `data\output\critical_mention_2026-12-11_limit_50_dialogues.xlsx` and read a few `diarized_dialogue` cells. They look right.
7. Run the whole file:
   ```powershell
   python main.py --filename critical_mention_2026-12-11
   ```
8. Open `data\output\critical_mention_2026-12-11_dialogues.xlsx`. Done.

---

## Changing which programmes are monitored

The list of channels and programme times lives in **`config\Broadcast_Monitoring_Schedule_Merged.xlsx`**. Each row is one programme: Channel, Programme, Day, Start, End.

The project doesn't read the xlsx directly. It reads `config\news_sched.csv`, which is generated from the xlsx. So after editing the xlsx:

1. Save and close it in Excel.
2. In your activated PowerShell window, run:
   ```powershell
   python -m extractor.build_schedule
   ```
   This rebuilds `news_sched.csv` from your changes. To preview without changing anything, add `--check` on the end.

If you forget, `extract.py` warns you that the two no longer match.

How the xlsx is read:
- A **blank Day** means every day, including weekends.
- `Mon-Fri`, `Weeknights` (Mon–Fri), `Weekend` (Sat–Sun) and single days all work.
- A programme that runs past midnight (e.g. 22:00–01:00) is split across the two days automatically.
- A row with no Start/End time is skipped with a warning.

Adding a **new channel** that isn't in the channel codes table above needs a small code change first. Ask the project maintainer.

---

## Troubleshooting

| What you see | What it means | What to do |
|---|---|---|
| `'python' is not recognized…` | The toolbox isn't switched on, or Python isn't installed. | Run `.venv\Scripts\Activate.ps1` (Part 2.2). If that fails too, rerun `setup.bat`. |
| `running scripts is disabled on this system` | Windows blocks the activate script by default. | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once (Part 2.2). |
| `can't open file '…extract.py'` | PowerShell isn't in the project folder. | Open PowerShell from the project folder's address bar (Part 2.1). |
| `[ERROR] CM_USERNAME and CM_PASSWORD must be set in .env` | The Critical Mention login is missing from `.env`. | Fill them in (Part 1.4). No spaces, no quotes. |
| An error mentioning `API key` or `GOOGLE_API_KEY` | The Gemini key is missing or wrong. | Check `GOOGLE_API_KEY` in `.env` (Part 1.4). |
| `MODULE NOT FOUND` / `No module named …` | A building block is missing, or the toolbox isn't switched on. | Activate (Part 2.2). If it still happens, rerun `setup.bat`. |
| Extraction stops with a timeout | The Critical Mention website was slow, or it changed its layout. | Run it again. To watch what happens, add `--headless False`. Screenshots of failures are saved in `logs\extractor_debug`; send them to the maintainer. |
| `EMPTY` / `PARTIAL` in the coverage report | Critical Mention had less than expected for that slot. | Usually a gap on their side. Rerun later if it matters. |
| `Permission denied` when saving the Excel file | The output file is open in Excel. | Close it in Excel and run the same command again. |
| The run stopped halfway | Internet drop, window closed, computer slept. | Run the exact same command again. It resumes (Part 4.4). |

---

## Glossary

| Term | Meaning |
|---|---|
| **API key** | A long password that lets a program use an online service (here: Gemini). |
| **CSV** | A plain spreadsheet file (comma-separated values). Excel opens it. |
| **Critical Mention** | The website that records UK TV and radio broadcasts and turns them into text. |
| **Diarization** | Splitting a recording into turns and labelling each with its speaker. |
| **`.env`** | The private settings file holding your keys and passwords. Never share it. |
| **Extraction** | Downloading transcripts from Critical Mention (`extract.py`). |
| **Gemini** | Google's AI model, which this project uses to punctuate and label the text. |
| **Headless** | A browser running invisibly in the background. `--headless False` makes it visible. |
| **Python** | The programming language this project is written in. |
| **Terminal / PowerShell** | A window where you type commands instead of clicking. |
| **Virtual environment (`.venv`)** | The project's private toolbox of installed building blocks. Switch it on with `.venv\Scripts\Activate.ps1`. |
| **Window** (in the results) | One continuous stretch of one programme, one row in the output spreadsheet. |
