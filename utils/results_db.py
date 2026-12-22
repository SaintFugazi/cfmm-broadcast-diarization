"""Write the deliverable: a clean SQLite file with every window and turn in full.

The working database (`<filename>.db` in the project folder) holds pipeline state: statuses,
retry flags, raw and punctuated text. Its layout changes with the pipeline and every rerun
writes to it. This module copies only the results into `<data folder>/output/<filename>.sqlite` (see config/paths.py), a
file with a fixed, documented layout that other tools can rely on:

    windows  one row per broadcast window (full text, never cut off as Excel does)
    turns    one row per speaker turn, linked to its window by window_id
    runs     the model, settings, prompt and cost of each run that produced the data
    meta     schema_version, source file, when the file was written, pipeline commit

IDs are stable text, not row counters, so monthly files can be combined into a year:
window_id is "<date> <start time> <channel>", turn_id is the pipeline's dialogue_id.
"""

import os
import sqlite3
import subprocess
from datetime import datetime, timezone

from utils.logger import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = "1"

SCHEMA = """
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE runs (
    run_id          INTEGER PRIMARY KEY,
    finished_at     TEXT,
    engine          TEXT,
    model           TEXT,
    thinking_level  TEXT,
    batch           INTEGER,
    chunk_minutes   INTEGER,
    lead_in_minutes INTEGER,
    prompt_file     TEXT,
    prompt_sha256   TEXT,
    input_tokens    INTEGER,
    output_tokens   INTEGER,   -- includes thinking tokens, which are billed as output
    cost_usd        REAL,
    note            TEXT
);
CREATE TABLE windows (
    window_id         TEXT PRIMARY KEY,   -- "<date> <start time> <channel>"
    broadcast_date    TEXT NOT NULL,
    start_time        TEXT NOT NULL,
    end_time          TEXT,
    channel_name      TEXT NOT NULL,
    program_title     TEXT,
    duration_min      REAL,
    n_turns           INTEGER,
    speakers          TEXT,               -- in order of first appearance
    content_mix       TEXT,               -- share of words per content label
    stitched_dialogue TEXT,               -- verbatim text, "[time] ..." per 5-minute group
    diarized_dialogue TEXT                -- "**Speaker ( X )** [label] : ..." per turn
);
CREATE TABLE turns (
    turn_id            TEXT PRIMARY KEY,
    window_id          TEXT NOT NULL REFERENCES windows(window_id),
    turn_index         INTEGER NOT NULL,  -- reading order within the window, from 0
    broadcast_date     TEXT NOT NULL,
    broadcast_time     TEXT,              -- start of the 5-minute group the turn is in
    channel_name       TEXT NOT NULL,
    program_title      TEXT,
    speaker            TEXT,              -- as the window shows it ("Ali" -> "Ali Fortescue")
    speaker_raw        TEXT,              -- as the model labelled this turn
    role               TEXT,
    speaker_type       TEXT,
    content            TEXT,              -- news, advert, promo, weather, sport, other
    confidence         REAL,
    verification_score REAL,
    block_status       TEXT,              -- set when a safety block degraded the turn
    note               TEXT,
    text               TEXT,
    group_id           TEXT
);
CREATE INDEX turns_window  ON turns (window_id, turn_index);
CREATE INDEX turns_speaker ON turns (speaker);
CREATE INDEX turns_content ON turns (content);
CREATE INDEX turns_channel ON turns (channel_name, broadcast_date);
CREATE INDEX windows_channel ON windows (channel_name, broadcast_date);
"""


def window_key(broadcast_date: str, start_time: str, channel_name: str) -> str:
    return f"{broadcast_date} {start_time} {channel_name}"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except Exception:
        return ""


def write_results_db(working_db_path: str, out_path: str, source_file: str = "") -> dict:
    """Copy windows, turns and runs from the working database into a fresh file at
    `out_path`. Call after DatabaseManager.build_final_table(). The file is written next to
    its destination and renamed into place, so a failed write never leaves half a file."""
    src = sqlite3.connect(f"file:{working_db_path}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row

    windows, key_by_id = [], {}
    for w in src.execute("""SELECT window_id, program_title, channel_name, broadcast_date,
                                   broadcast_time, duration_min, n_segments, speakers,
                                   content_mix, stitched_dialogue, diarized_dialogue
                            FROM final ORDER BY broadcast_date, channel_name, broadcast_time"""):
        start, _, end = (w["broadcast_time"] or "").partition(" - ")
        key = window_key(w["broadcast_date"], start, w["channel_name"])
        key_by_id[w["window_id"]] = key
        windows.append((key, w["broadcast_date"], start, end or None, w["channel_name"],
                        w["program_title"], w["duration_min"], w["n_segments"], w["speakers"],
                        w["content_mix"], w["stitched_dialogue"], w["diarized_dialogue"]))
    if len(set(key_by_id.values())) != len(key_by_id):
        raise RuntimeError("two windows share a date, start time and channel")

    turns = []
    for t in src.execute("""
            SELECT ft.window_id, ft.turn_index, ft.speaker AS shown, d.dialogue_id, d.speaker,
                   d.role, d.speaker_type, d.content, d.confidence_score, d.verification_score,
                   COALESCE(d.block_status, g.block_status) AS block_status, d.note, d.dialogue,
                   d.broadcast_time, d.group_id, g.broadcast_date, g.channel_name,
                   g.program_title
            FROM final_turns ft
            JOIN dialogues d ON d.dialogue_id = ft.dialogue_id
            JOIN grouped g   ON g.group_id = d.group_id
            ORDER BY ft.window_id, ft.turn_index"""):
        turns.append((t["dialogue_id"], key_by_id[t["window_id"]], t["turn_index"],
                      t["broadcast_date"], t["broadcast_time"], t["channel_name"],
                      t["program_title"], t["shown"], t["speaker"], t["role"], t["speaker_type"],
                      t["content"], t["confidence_score"], t["verification_score"],
                      t["block_status"], t["note"], t["dialogue"], t["group_id"]))

    has_runs = src.execute("SELECT 1 FROM sqlite_master WHERE name = 'runs'").fetchone()
    runs = [tuple(r) for r in src.execute(
        "SELECT run_id, finished_at, engine, model, thinking_level, batch, chunk_minutes, "
        "lead_in_minutes, prompt_file, prompt_sha256, input_tokens, output_tokens, cost_usd, "
        "note FROM runs ORDER BY run_id")] if has_runs else []
    src.close()

    if windows and not turns:
        raise RuntimeError("windows have no turns: rebuild the final table first")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    out = sqlite3.connect(tmp)
    try:
        out.executescript(SCHEMA)
        out.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("schema_version", SCHEMA_VERSION),
            ("source_file", source_file),
            ("written_at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
            ("pipeline_commit", _git_commit()),
        ])
        out.executemany(f"INSERT INTO runs VALUES ({','.join('?' * 14)})", runs)
        out.executemany(f"INSERT INTO windows VALUES ({','.join('?' * 12)})", windows)
        out.executemany(f"INSERT INTO turns VALUES ({','.join('?' * 18)})", turns)
        out.commit()
    finally:
        out.close()
    os.replace(tmp, out_path)

    cost = sum(r[12] or 0 for r in runs)
    logger.info(f"Wrote {len(windows)} window(s) and {len(turns)} turn(s) to {out_path}")
    return {"windows": len(windows), "turns": len(turns), "runs": len(runs), "cost_usd": cost}
