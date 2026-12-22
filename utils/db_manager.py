import sqlite3
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta
from itertools import groupby
from typing import List, Dict, Any

from config.constants import *

from utils.logger import get_logger
from utils.speaker_labels import merge_same_person

logger = get_logger(__name__)

# Sentinel so callers can distinguish "don't touch this column" from "set it to NULL".
_UNSET = object()


class DatabaseManager:
    """SQLite database operations"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_db()

    @contextmanager
    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    @contextmanager
    def _writer(self, conn=None):
        """A connection to write with. Opened, committed and closed here unless the caller
        passes its own `conn`: then several writes share one transaction and the caller
        commits (see DiarizationPipeline._stitch_boundaries)."""
        if conn is not None:
            yield conn
            return
        with self.get_connection() as own:
            yield own
            own.commit()

    def init_db(self) -> None:
        """Initialize database schema"""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # grouped table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS grouped (
                    group_id TEXT PRIMARY KEY,
                    broadcast_date TEXT NOT NULL,
                    broadcast_time TEXT NOT NULL,
                    program_title TEXT NOT NULL,
                    channel_name TEXT NOT NULL,
                    plain_text TEXT NOT NULL,
                    program_id TEXT,
                    status TEXT DEFAULT 'PENDING',
                    "count" TEXT,
                    broadcast_end_time TEXT
                )
            """)

            # Migration: older databases predate broadcast_end_time (start of a group's last
            # clip). It is filled in when the grouping step re-inserts existing groups.
            cursor.execute("PRAGMA table_info(grouped)")
            if "broadcast_end_time" not in {row[1] for row in cursor.fetchall()}:
                cursor.execute('ALTER TABLE grouped ADD COLUMN broadcast_end_time TEXT')

            # Migration: older databases predate the "count" column.
            cursor.execute("PRAGMA table_info(grouped)")
            columns = {row[1] for row in cursor.fetchall()}
            if "count" not in columns:
                cursor.execute('ALTER TABLE grouped ADD COLUMN "count" TEXT')
                conn.commit()
            # Migration: safety-degradation bookkeeping (NULL = normal row).
            # block_status records a core-filter safety block at some stage;
            # punctuation_source records which engine restored punctuation.
            if "block_status" not in columns:
                cursor.execute('ALTER TABLE grouped ADD COLUMN block_status TEXT')
                conn.commit()
            if "punctuation_source" not in columns:
                cursor.execute('ALTER TABLE grouped ADD COLUMN punctuation_source TEXT')
                conn.commit()
            if "n_segments" in columns:
                cursor.execute('ALTER TABLE grouped DROP COLUMN n_segments')
                conn.commit()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS person_bio (
                    row_id TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    broadcast_time TEXT NOT NULL,
                    plain_text TEXT NOT NULL,
                    person TEXT,
                    role TEXT,
                    context_of_mention TEXT
                )
            """)

            # segments table — Step 6 (segmentation) output: verbatim speaker-change
            # spans, before any attribution. One row per segment, ordered within a group.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS segments (
                    segment_id TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL,
                    program_id TEXT,
                    broadcast_time TEXT NOT NULL,
                    order_index INTEGER NOT NULL,
                    text TEXT NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS dialogues (
                    dialogue_id TEXT PRIMARY KEY,
                    group_id TEXT NOT NULL,
                    program_id TEXT NOT NULL,
                    broadcast_time TEXT NOT NULL,
                    dialogue TEXT NOT NULL,
                    speaker TEXT,
                    role TEXT,
                    confidence_score REAL,
                    verification_score REAL,
                    block_status TEXT,
                    order_index INTEGER,
                    speaker_type TEXT,
                    note TEXT
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS final (
                    window_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    program_title    TEXT NOT NULL,
                    channel_name     TEXT NOT NULL,
                    broadcast_date   TEXT NOT NULL,
                    broadcast_time   TEXT NOT NULL,
                    duration_min     REAL NOT NULL,
                    n_segments       INTEGER NOT NULL,
                    speakers         TEXT,
                    stitched_dialogue  TEXT,
                    diarized_dialogue  TEXT
                )
            """)

            # Migration: older databases predate some dialogues columns.
            cursor.execute("PRAGMA table_info(dialogues)")
            dialogue_columns = {row[1] for row in cursor.fetchall()}
            if "block_status" not in dialogue_columns:
                cursor.execute('ALTER TABLE dialogues ADD COLUMN block_status TEXT')
                conn.commit()
            # Step 7 (attribution) additions: turn order within a group, speaker type
            # (live/clip/crowd/voiceover/unison), and an editorial/overlap note.
            if "order_index" not in dialogue_columns:
                cursor.execute('ALTER TABLE dialogues ADD COLUMN order_index INTEGER')
                conn.commit()
            if "speaker_type" not in dialogue_columns:
                cursor.execute('ALTER TABLE dialogues ADD COLUMN speaker_type TEXT')
                conn.commit()
            if "note" not in dialogue_columns:
                cursor.execute('ALTER TABLE dialogues ADD COLUMN note TEXT')
                conn.commit()
            # Window engine: what the turn is (news/advert/promo/weather/sport/other).
            # NULL for turns written by the legacy stages.
            if "content" not in dialogue_columns:
                cursor.execute('ALTER TABLE dialogues ADD COLUMN content TEXT')
                conn.commit()

            # Migration: content mix per export window (NULL in legacy runs).
            cursor.execute("PRAGMA table_info(final)")
            if "content_mix" not in {row[1] for row in cursor.fetchall()}:
                cursor.execute('ALTER TABLE final ADD COLUMN content_mix TEXT')
                conn.commit()

            # Which turns make up each export window, in reading order, with the speaker
            # label as the window shows it (rebuilt with `final`).
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS final_turns (
                    window_id   INTEGER NOT NULL,
                    dialogue_id TEXT NOT NULL,
                    turn_index  INTEGER NOT NULL,
                    speaker     TEXT
                )
            """)

            # One row per pipeline run that paid for model calls: what produced the data.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    finished_at     TEXT NOT NULL,
                    engine          TEXT,
                    model           TEXT,
                    thinking_level  TEXT,
                    batch           INTEGER,
                    chunk_minutes   INTEGER,
                    lead_in_minutes INTEGER,
                    prompt_file     TEXT,
                    prompt_sha256   TEXT,
                    input_tokens    INTEGER,
                    output_tokens   INTEGER,
                    cost_usd        REAL,
                    note            TEXT
                )
            """)

            # Lookups the pipeline repeats per group: a group's turns (replace on rerun,
            # boundary stitching, export) and groups by status. Without these every lookup
            # reads the whole table, which made a month take hours of local writes.
            cursor.execute("CREATE INDEX IF NOT EXISTS dialogues_group "
                           "ON dialogues (group_id, order_index)")
            cursor.execute("CREATE INDEX IF NOT EXISTS grouped_status ON grouped (status)")
            cursor.execute("CREATE INDEX IF NOT EXISTS final_turns_window "
                           "ON final_turns (window_id, turn_index)")
            conn.commit()

    def insert_grouped(self, transcript_data: List[Dict[str, str]]) -> None:
        """Insert grouped data"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for data in transcript_data:
                try:
                    cursor.execute(
                        "INSERT INTO grouped (group_id, broadcast_date, broadcast_time, program_title, channel_name, plain_text, program_id, broadcast_end_time) VALUES (?,?,?,?,?,?,?,?)",
                        (data['group_id'], data['broadcast_date'], data['broadcast_time'], data['program_title'], data['channel_name'], data['plain_text'], data['program_id'], data.get('broadcast_end_time'))
                    )
                except sqlite3.IntegrityError:
                    logger.warning(f"Group ID already exists: {data['group_id']}")
                    # Backfill groups stored before broadcast_end_time existed.
                    if data.get('broadcast_end_time'):
                        cursor.execute(
                            "UPDATE grouped SET broadcast_end_time = ? WHERE group_id = ? AND broadcast_end_time IS NULL",
                            (data['broadcast_end_time'], data['group_id'])
                        )
            conn.commit()
    
    def insert_segments(self, rows: List[Dict[str, Any]]) -> None:
        """Insert Step 6 segmentation rows into the `segments` table."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for row in rows:
                try:
                    cursor.execute(
                        "INSERT INTO segments (segment_id, group_id, program_id, broadcast_time, order_index, text) VALUES (?,?,?,?,?,?)",
                        (row['segment_id'], row['group_id'], row.get('program_id'), row['broadcast_time'], row['order_index'], row['text'])
                    )
                except sqlite3.IntegrityError:
                    logger.warning(f"Segment ID already exists: {row['segment_id']}")
            conn.commit()

    def get_segments_by_group_id(self, group_id: str) -> List[Dict]:
        """Return a group's segments (Step 6 output) ordered by order_index."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM segments WHERE group_id = ? ORDER BY order_index",
                (group_id,)
            )
            return [dict(row) for row in cursor.fetchall()]

    def insert_person_bio(self, rows: List[Dict[str, Any]]) -> None:
        """Insert person/role/context rows into person_bio"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for row in rows:
                try:
                    cursor.execute(
                        "INSERT INTO person_bio (row_id, group_id, program_id, broadcast_time, plain_text, person, role, context_of_mention) VALUES (?,?,?,?,?,?,?,?)",
                        (row['row_id'], row['group_id'], row['program_id'], row['broadcast_time'], row['plain_text'], row['person'], row.get('role'), row.get('context_of_mention'))
                    )
                except sqlite3.IntegrityError:
                    logger.warning(f"Row ID already exists in person_bio: {row['row_id']}")
            conn.commit()

    def get_row_by_status(self, status: str, table: str) -> List[Dict]:
        """Get rows from grouped table by status"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT * FROM {table} WHERE status = ?", (status,))
            return [dict(row) for row in cursor.fetchall()]

    def get_punctuated_uncounted(self) -> List[Dict]:
        """Return PUNCTUATED rows whose token count has not yet been classified."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'SELECT * FROM grouped WHERE status = ? AND "count" IS NULL',
                (RowStatus.PUNCTUATED,)
            )
            return [dict(row) for row in cursor.fetchall()]

    def update_punctuated(self, group_id: str, punctuated_text: str, source=None) -> None:
        """Overwrite plain_text with punctuated text; optionally record which engine
        produced it (PunctuationSource.LLM / LOCAL / RAW). Status is set by the caller."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if source is None:
                cursor.execute(
                    "UPDATE grouped SET plain_text = ? WHERE group_id = ?",
                    (punctuated_text, group_id)
                )
            else:
                cursor.execute(
                    "UPDATE grouped SET plain_text = ?, punctuation_source = ? WHERE group_id = ?",
                    (punctuated_text, source, group_id)
                )
            conn.commit()

    def set_block_status(self, table: str, row_id: str, block_status) -> None:
        """Set (or clear, with None) the block_status flag for a grouped/dialogues row.

        Records that a stage degraded this row because of a non-configurable core
        safety block, so reruns can skip it (terminal) and audits can find it.
        """
        allowed = {"grouped": "group_id", "dialogues": "dialogue_id"}
        if table not in allowed:
            raise ValueError(f"Invalid table for block_status: {table}")
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"UPDATE {table} SET block_status = ? WHERE {allowed[table]} = ?",
                (block_status, row_id)
            )
            conn.commit()

    def set_dialogues_block_status_by_group(self, group_id: str, block_status) -> None:
        """Flag every dialogue of a group as blocked (used when verification is safety-blocked
        so those dialogues are excluded from future low-confidence re-checks)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE dialogues SET block_status = ? WHERE group_id = ?",
                (block_status, group_id)
            )
            conn.commit()

    def update_count(self, group_id: str, label: str) -> None:
        """Set the transcript-size classification (OVER/UNDER) for one group."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'UPDATE grouped SET "count" = ? WHERE group_id = ?',
                (label, group_id)
            )
            conn.commit()

    def get_plain_text_by_group_ids(self, group_ids: List[str]) -> Dict[str, str]:
        """Map {group_id: plain_text} for the given group_ids (the Full Text per minute)."""
        if not group_ids:
            return {}
        placeholders = ",".join("?" for _ in group_ids)
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"SELECT group_id, plain_text FROM grouped WHERE group_id IN ({placeholders})",
                tuple(group_ids)
            )
            return {row["group_id"]: row["plain_text"] for row in cursor.fetchall()}

    def get_person_bio_by_group_id(self, group_id: str) -> List[Dict]:
        """Return the person_bio candidate speakers (person/role/context) for one group."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT person, role, context_of_mention FROM person_bio WHERE group_id = ?",
                (group_id,)
            )
            return [dict(row) for row in cursor.fetchall()]

    def insert_dialogues(self, rows: List[Dict[str, Any]]) -> None:
        """Insert attributed speaker turns into the dialogues table."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for row in rows:
                try:
                    cursor.execute(
                        "INSERT INTO dialogues (dialogue_id, group_id, program_id, broadcast_time, dialogue, speaker, role, confidence_score, block_status, order_index, speaker_type, note, content) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (row['dialogue_id'], row['group_id'], row['program_id'], row['broadcast_time'], row['dialogue'], row.get('speaker'), row.get('role'), row.get('confidence_score'), row.get('block_status'), row.get('order_index'), row.get('speaker_type'), row.get('note'), row.get('content'))
                    )
                except sqlite3.IntegrityError:
                    logger.warning(f"Dialogue ID already exists: {row['dialogue_id']}")
            conn.commit()

    _INSERT_DIALOGUE = (
        "INSERT INTO dialogues (dialogue_id, group_id, program_id, broadcast_time, dialogue, "
        "speaker, role, confidence_score, block_status, order_index, speaker_type, note, content) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)")

    def _replace_dialogues(self, conn, group_ids, rows, status, block_status) -> None:
        marks = ",".join("?" for _ in group_ids)
        conn.execute(f"DELETE FROM dialogues WHERE group_id IN ({marks})", tuple(group_ids))
        conn.executemany(self._INSERT_DIALOGUE, [
            (row['dialogue_id'], row['group_id'], row['program_id'], row['broadcast_time'],
             row['dialogue'], row.get('speaker'), row.get('role'), row.get('confidence_score'),
             row.get('block_status'), row.get('order_index'), row.get('speaker_type'),
             row.get('note'), row.get('content')) for row in rows])
        if status is not None:
            conn.execute(f"UPDATE grouped SET status = ? WHERE group_id IN ({marks})",
                         (status, *group_ids))
        if block_status is not _UNSET:
            conn.execute(f"UPDATE grouped SET block_status = ? WHERE group_id IN ({marks})",
                         (block_status, *group_ids))

    def replace_dialogues(self, group_ids: List[str], rows: List[Dict[str, Any]],
                          status: str = None, block_status=_UNSET) -> None:
        """Window engine: atomically replace the dialogues of `group_ids` with `rows` and
        (optionally) set those groups' status / block_status, so a rerun never leaves a
        chunk half-written or duplicated."""
        if not group_ids:
            return
        with self._writer() as conn:
            self._replace_dialogues(conn, group_ids, rows, status, block_status)

    def replace_dialogues_many(self, items: List[tuple], status: str = None,
                               block_status=_UNSET) -> None:
        """`replace_dialogues` for many chunks in ONE transaction: `items` is
        [(group_ids, rows), ...]. Either every chunk in the call is stored or none is, so a
        crash leaves whole chunks only. Used to store batch results a few hundred chunks at
        a time instead of one commit (one disk sync) per chunk."""
        with self._writer() as conn:
            for group_ids, rows in items:
                if group_ids:
                    self._replace_dialogues(conn, group_ids, rows, status, block_status)

    def set_status_many(self, group_ids: List[str], status: str) -> None:
        """Set the status of many groups in one transaction."""
        if not group_ids:
            return
        with self._writer() as conn:
            conn.executemany("UPDATE grouped SET status = ? WHERE group_id = ?",
                             [(status, gid) for gid in group_ids])

    def mark_source_punctuated(self, group_ids: List[str]) -> None:
        """Punctuation gate: these groups arrived punctuated, so their text is kept as it is.
        Record that and move them on to PUNCTUATED, all in one transaction (all or nothing:
        after a crash they are still PENDING and the gate simply runs again)."""
        if not group_ids:
            return
        with self._writer() as conn:
            conn.executemany(
                "UPDATE grouped SET punctuation_source = ?, status = ? WHERE group_id = ?",
                [(PunctuationSource.SOURCE, RowStatus.PUNCTUATED, gid) for gid in group_ids])

    def get_groups_for_windows(self) -> List[Dict]:
        """Every group in time order, with what the window engine needs to build chunks."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT group_id, broadcast_date, broadcast_time, broadcast_end_time,
                       program_title, channel_name, plain_text, program_id, status
                FROM grouped
                ORDER BY broadcast_date, channel_name, broadcast_time
            """)
            return [dict(row) for row in cursor.fetchall()]

    def get_low_confidence_dialogues(self, threshold: float) -> List[Dict]:
        """Return dialogues needing verification — confidence below `threshold` or NULL —
        joined with their group's full plain_text for context.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    d.dialogue_id,
                    d.group_id,
                    d.dialogue,
                    d.speaker,
                    d.confidence_score,
                    g.plain_text
                FROM dialogues d
                JOIN grouped g ON d.group_id = g.group_id
                WHERE (d.confidence_score < ? OR d.confidence_score IS NULL)
                  AND d.verification_score IS NULL
                  AND d.block_status IS NULL
            """, (threshold,))
            return [dict(row) for row in cursor.fetchall()]

    def update_dialogue_verification(self, dialogue_id: str, speaker, verification_score,
                                     role=_UNSET) -> None:
        """Set the (possibly corrected) speaker and verification_score for one dialogue.

        The `role` column is only rewritten when an explicit `role` is passed (i.e. the speaker
        changed and the verifier assigned a new role). When `role` is omitted, the role populated
        earlier by diarization is left untouched.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if role is _UNSET:
                cursor.execute(
                    "UPDATE dialogues SET speaker = ?, verification_score = ? WHERE dialogue_id = ?",
                    (speaker, verification_score, dialogue_id)
                )
            else:
                cursor.execute(
                    "UPDATE dialogues SET speaker = ?, verification_score = ?, role = ? WHERE dialogue_id = ?",
                    (speaker, verification_score, role, dialogue_id)
                )
            conn.commit()

    def get_ordered_groups(self) -> List[Dict]:
        """Return all groups sorted by (broadcast_date, channel_name, broadcast_time)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT group_id, broadcast_date, broadcast_time, channel_name, program_id
                FROM grouped
                ORDER BY broadcast_date, channel_name, broadcast_time
            """)
            return [dict(row) for row in cursor.fetchall()]

    def get_boundary_dialogue(self, group_id: str, position: str, conn=None) -> Dict:
        """Return the first (position='first') or last (position='last') dialogue of a group.
        Pass `conn` to read inside the caller's transaction."""
        order = "ASC" if position == "first" else "DESC"
        with self._writer(conn) as c:
            row = c.execute(
                f"SELECT * FROM dialogues WHERE group_id = ? ORDER BY order_index {order} LIMIT 1",
                (group_id,)
            ).fetchone()
            return dict(row) if row else None

    def merge_boundary_dialogues(self, target_id: str, source_id: str, merged_text: str,
                                 conn=None) -> None:
        """Append source dialogue text into target dialogue, then delete source. With `conn`
        the two writes join the caller's transaction and the caller commits."""
        with self._writer(conn) as c:
            c.execute("UPDATE dialogues SET dialogue = ? WHERE dialogue_id = ?",
                      (merged_text, target_id))
            c.execute("DELETE FROM dialogues WHERE dialogue_id = ?", (source_id,))

    def get_dialogues_export(self) -> List[Dict]:
        """Join dialogues with grouped to produce export-ready rows.

        Returns one dict per dialogue with:
        broadcast_date, broadcast_time, program_title, channel_name,
        dialogue, speaker, role, speaker_type, note, confidence_score,
        verification_score, block_status — sorted chronologically, then by turn
        order within a group (order_index).

        Block Status surfaces any safety degradation affecting the row: the dialogue's
        own flag (e.g. BLOCKED_DIARIZATION) takes precedence, otherwise the group-level
        flag from an earlier stage (punctuation/relevance/names). NULL for normal rows.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    g.broadcast_date     AS "Broadcast Date",
                    d.broadcast_time     AS "Broadcast Time",
                    g.program_title      AS "Program Title",
                    g.channel_name       AS "Channel Name",
                    d.dialogue           AS "Dialogue",
                    d.speaker            AS "Speaker",
                    d.role               AS "Role",
                    d.speaker_type       AS "Speaker Type",
                    d.note               AS "Note",
                    d.content            AS "Content",
                    d.confidence_score   AS "Confidence Score",
                    d.verification_score AS "Verification Score",
                    COALESCE(d.block_status, g.block_status) AS "Block Status"
                FROM dialogues d
                JOIN grouped g ON d.group_id = g.group_id
                ORDER BY g.broadcast_date, g.channel_name, d.broadcast_time, d.order_index
            """)
            return [dict(row) for row in cursor.fetchall()]

    def build_final_table(self) -> None:
        """Populate the `final` table by merging consecutive grouped rows into windows.

        Windows are formed per (broadcast_date, channel_name): consecutive groups whose
        broadcast_time gap exceeds GROUP_MAX_MINUTES start a new window. Each window
        becomes one row containing pre-computed stitched and diarized dialogue fields.
        """
        with self.get_connection() as conn:
            conn.execute("DELETE FROM final")
            conn.execute("DELETE FROM final_turns")

            # A group belongs in a window if it has turns, or if it was diarized and has
            # text but no turns left: boundary stitching moved its only turn into the group
            # before it. Such a group must still bridge its neighbours, or a programme with
            # one long monologue would be cut into two windows at that point. Groups with
            # no text (status EMPTY) and groups not yet diarized stay out, so real silence
            # still ends a window.
            all_groups = [dict(g) for g in conn.execute("""
                SELECT g.group_id, g.broadcast_date, g.channel_name, g.broadcast_time,
                       g.broadcast_end_time, g.program_title, g.status,
                       EXISTS (SELECT 1 FROM dialogues d WHERE d.group_id = g.group_id) AS has_turns,
                       TRIM(g.plain_text) <> '' AS has_text
                FROM grouped g
                ORDER BY g.broadcast_date, g.channel_name, g.broadcast_time
            """)]
            groups = [g for g in all_groups if g["has_turns"]
                      or (g["status"] == RowStatus.ATTRIBUTED and g["has_text"])]

            if not any(g["has_turns"] for g in groups):
                logger.info("No groups with dialogues found; final table is empty.")
                conn.commit()
                return

            dialogues_by_group = defaultdict(list)
            for row in conn.execute("""
                SELECT dialogue_id, group_id, speaker, dialogue, order_index, content
                FROM dialogues
                ORDER BY group_id, order_index
            """):
                dialogues_by_group[row["group_id"]].append({
                    "dialogue_id": row["dialogue_id"],
                    "speaker": row["speaker"],
                    "dialogue": row["dialogue"],
                    "order_index": row["order_index"],
                    "content": row["content"],
                })

            windows = []
            key_fn = lambda g: (g["broadcast_date"], g["channel_name"])
            for _, channel_groups in groupby(groups, key=key_fn):
                channel_groups = list(channel_groups)
                current_window = [channel_groups[0]]
                for i in range(1, len(channel_groups)):
                    prev_t = datetime.strptime(channel_groups[i - 1]["broadcast_time"], "%H:%M:%S")
                    curr_t = datetime.strptime(channel_groups[i]["broadcast_time"], "%H:%M:%S")
                    gap_min = (curr_t - prev_t).total_seconds() / 60
                    if gap_min > GROUP_MAX_MINUTES:
                        windows.append(current_window)
                        current_window = [channel_groups[i]]
                    else:
                        current_window.append(channel_groups[i])
                windows.append(current_window)

            estimated_ends = 0
            built = 0
            for window in windows:
                # A window cannot start with a group whose text was stitched away: that
                # text is in the window before (databases stitched before the time-gap
                # check could merge across a gap).
                while window and not window[0]["has_turns"]:
                    window = window[1:]
                all_dialogues = []
                for g in window:
                    all_dialogues.extend(dialogues_by_group.get(g["group_id"], []))
                if not all_dialogues:
                    continue

                # Within a window, show one label per person: "Ali" -> "Ali Fortescue",
                # "Host / Dawn" -> "Dawn Neesom". The dialogues table keeps the raw labels.
                same_person = merge_same_person({d["speaker"] for d in all_dialogues if d["speaker"]})
                if same_person:
                    all_dialogues = [dict(d, speaker=same_person.get(d["speaker"], d["speaker"]))
                                     for d in all_dialogues]

                program_title = Counter(g["program_title"] for g in window).most_common(1)[0][0]
                channel_name = window[0]["channel_name"]
                broadcast_date = window[0]["broadcast_date"]
                start_time = window[0]["broadcast_time"]
                start_dt = datetime.strptime(start_time, "%H:%M:%S")

                # The window ends with the last clip of its last group. Groups stored before
                # broadcast_end_time existed fall back to a full-length group (an estimate:
                # rerun the grouping step to fill in the real end time).
                last = window[-1]
                if last.get("broadcast_end_time"):
                    end_dt = datetime.strptime(last["broadcast_end_time"], "%H:%M:%S")
                else:
                    end_dt = (datetime.strptime(last["broadcast_time"], "%H:%M:%S")
                              + timedelta(minutes=GROUP_MAX_MINUTES - 1))
                    estimated_ends += 1
                end_time = end_dt.strftime("%H:%M:%S")
                broadcast_time = f"{start_time} - {end_time}"

                # Clips are one minute long, so 07:40-07:49 covers 10 minutes.
                duration_min = (end_dt - start_dt).total_seconds() / 60 + 1

                n_segments = len(all_dialogues)

                seen = set()
                speakers_ordered = []
                for d in all_dialogues:
                    spk = (d["speaker"] or "").strip()
                    if spk and spk not in seen:
                        seen.add(spk)
                        speakers_ordered.append(spk)
                speakers = ", ".join(speakers_ordered)

                stitched_parts = []
                for g in window:
                    group_dlgs = dialogues_by_group.get(g["group_id"], [])
                    if not group_dlgs:
                        continue
                    text = " ".join(d["dialogue"] for d in group_dlgs if d["dialogue"])
                    stitched_parts.append(f"[{g['broadcast_time']}] {text}")
                stitched_dialogue = "\n\n".join(stitched_parts)

                # Consecutive turns merge under one heading when speaker AND content match.
                # Non-news turns (window engine) carry their label: "[advert]".
                def heading(speaker, content):
                    tag = f" [{content}]" if content and content != "news" else ""
                    return f"**Speaker ( {speaker} )**{tag}"

                diarized_parts = []
                current_key = (all_dialogues[0]["speaker"], all_dialogues[0].get("content"))
                current_texts = [all_dialogues[0]["dialogue"] or ""]
                for d in all_dialogues[1:]:
                    key = (d["speaker"], d.get("content"))
                    if key == current_key:
                        current_texts.append(d["dialogue"] or "")
                    else:
                        diarized_parts.append(
                            f"{heading(*current_key)} : {' '.join(t for t in current_texts if t)}"
                        )
                        current_key = key
                        current_texts = [d["dialogue"] or ""]
                diarized_parts.append(
                    f"{heading(*current_key)} : {' '.join(t for t in current_texts if t)}"
                )
                diarized_dialogue = "\n\n".join(diarized_parts)

                # Share of the window's words per content label, e.g. "news 82%, advert 18%".
                content_words = Counter()
                for d in all_dialogues:
                    if d.get("content"):
                        content_words[d["content"]] += len((d["dialogue"] or "").split())
                total_words = sum(content_words.values())
                content_mix = ", ".join(
                    f"{label} {round(100 * n / total_words)}%"
                    for label, n in content_words.most_common()
                ) if total_words else None

                cur = conn.execute("""
                    INSERT INTO final (program_title, channel_name, broadcast_date, broadcast_time,
                                       duration_min, n_segments, speakers, stitched_dialogue,
                                       diarized_dialogue, content_mix)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (program_title, channel_name, broadcast_date, broadcast_time,
                      duration_min, n_segments, speakers, stitched_dialogue, diarized_dialogue,
                      content_mix))
                conn.executemany(
                    "INSERT INTO final_turns (window_id, dialogue_id, turn_index, speaker) "
                    "VALUES (?, ?, ?, ?)",
                    [(cur.lastrowid, d["dialogue_id"], i, d["speaker"])
                     for i, d in enumerate(all_dialogues)])
                built += 1

            conn.commit()
            if estimated_ends:
                logger.warning(f"{estimated_ends} window end time(s) estimated: these groups predate "
                               f"broadcast_end_time. Rerun the grouping step (main.py --test group) "
                               f"to fill in the real end times.")
            logger.info(f"Built final table with {built} window(s).")

    def record_run(self, run: Dict[str, Any]) -> None:
        """Append one row to `runs` (keys are its column names; missing ones stay NULL)."""
        cols = [c for c in ("finished_at", "engine", "model", "thinking_level", "batch",
                            "chunk_minutes", "lead_in_minutes", "prompt_file", "prompt_sha256",
                            "input_tokens", "output_tokens", "cost_usd", "note") if c in run]
        with self.get_connection() as conn:
            conn.execute(f"INSERT INTO runs ({', '.join(cols)}) "
                         f"VALUES ({', '.join('?' * len(cols))})", [run[c] for c in cols])
            conn.commit()

    def get_final_export(self) -> List[Dict]:
        """Return all rows from the final table ordered chronologically."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT window_id, program_title, channel_name, broadcast_date,
                       broadcast_time, duration_min, n_segments, speakers, content_mix,
                       stitched_dialogue, diarized_dialogue
                FROM final
                ORDER BY broadcast_date, channel_name, broadcast_time
            """)
            return [dict(row) for row in cursor.fetchall()]

    def update_llm_classification(self, pair_id: str, label, confidence, status: str) -> None:
        """Set llm_label, llm_confidence_score, and status for a sentence_pairwise row."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE sentence_pairwise SET llm_label = ?, llm_confidence_score = ?, status = ? WHERE pair_id = ?",
                (label, confidence, status, pair_id)
            )
            conn.commit()

    def update_bert_classification(self, pair_id: str, label, confidence, status: str) -> None:
        """Set bert_label, bert_confidence_score, and status for a sentence_pairwise row."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE sentence_pairwise SET bert_label = ?, bert_confidence_score = ?, status = ? WHERE pair_id = ?",
                (label, confidence, status, pair_id)
            )
            conn.commit()

    def update_status(self, table: str, row_id: str, status: str) -> None:
        """Updates the status in a specified table"""
        allowed_tables = {"grouped", "person_bio", "sentence_pairwise", "dialogues"}
        if table not in allowed_tables:
            raise ValueError(f"Invalid table: {table}")

        pk_column = {
            "grouped": "group_id",
            "person_bio": "row_id",
            "sentence_pairwise": "pair_id",
            "dialogues": "dialogue_id"
        }[table]

        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = f"UPDATE {table} SET status = ? WHERE {pk_column} = ?"
            cursor.execute(query, (status, row_id))
            conn.commit()