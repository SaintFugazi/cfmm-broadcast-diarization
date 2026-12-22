"""Pure helpers for the window engine (no LLM, no database): punctuation gate, sentence
units, programme chunks, and the range contract between the model and the transcript.

The window engine shows the model a numbered transcript and gets back unit RANGES per
speaker turn, never text. Everything here is deterministic, so a chunk rebuilt from the same
groups always has the same unit numbers (batch results can be matched back after a restart).
"""

import re
import uuid
from datetime import datetime, timedelta

from config.constants import (
    CONTENT_LABELS,
    GROUP_MAX_MINUTES,
    PUNCTUATION_GATE_MAX_MARKS_PER_100_WORDS,
    PUNCTUATION_GATE_MIN_WORDS,
    WINDOW_CONTEXT_MINUTES,
    WINDOW_MAX_MINUTES,
    WINDOW_UNIT_MAX_WORDS,
)

_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')
_COMMA_SPLIT = re.compile(r'(?<=,)\s+')
_PUNCT_MARKS = re.compile(r'[.?!,](?:\s|$)')
_CHEVRONS = re.compile(r'\s*>>\s*')
_WS = re.compile(r'\s+')


# --------------------------------------------------------------------------------------- #
# Punctuation gate
# --------------------------------------------------------------------------------------- #
def needs_punctuation(text: str) -> bool:
    """True if a transcript is long enough to matter and has almost no punctuation.

    Critical Mention exports used to be one unpunctuated stream; recent ones (Dec 2026:
    97% of rows) arrive punctuated, so only the rest is worth an LLM rewrite.
    """
    words = len((text or "").split())
    if words < PUNCTUATION_GATE_MIN_WORDS:
        return False
    marks = len(_PUNCT_MARKS.findall(text))
    return marks / words * 100 < PUNCTUATION_GATE_MAX_MARKS_PER_100_WORDS


# --------------------------------------------------------------------------------------- #
# Sentence units
# --------------------------------------------------------------------------------------- #
def _split_long(unit: str, max_words: int) -> list:
    """Split a unit over `max_words` at commas (then by word count as a last resort), so a
    speaker change inside a long run-on sentence can still fall on a unit boundary."""
    if len(unit.split()) <= max_words:
        return [unit]
    out, current = [], []
    for piece in _COMMA_SPLIT.split(unit):
        piece_words = piece.split()
        if current and len(current) + len(piece_words) > max_words:
            out.append(" ".join(current))
            current = []
        current.extend(piece_words)
        while len(current) > max_words * 2:          # no commas to split on
            out.append(" ".join(current[:max_words]))
            current = current[max_words:]
    if current:
        out.append(" ".join(current))
    return out


def split_units(text: str, max_words: int = WINDOW_UNIT_MAX_WORDS) -> list:
    """Split one group's transcript into ordered sentence-level units.

    A ' >> ' speaker marker (GB News exports) always starts a new unit and is kept as a cue
    for the model; `clean_text` strips it from the output. Joining the units with single
    spaces reproduces the text up to whitespace.
    """
    text = (text or "").strip()
    if not text:
        return []
    units = []
    for i, part in enumerate(text.split(" >> ")):
        part = part.strip()
        if not part:
            continue
        if i > 0 and not part.startswith(">>"):
            part = ">> " + part
        for sentence in _SENTENCE_SPLIT.split(part):
            sentence = sentence.strip()
            if sentence:
                units.extend(_split_long(sentence, max_words))
    return units


def clean_text(text: str) -> str:
    """Mechanical cleanup only (the text stays verbatim): drop '>>' markers, tidy spaces."""
    return _WS.sub(" ", _CHEVRONS.sub(" ", text or "")).strip()


def is_blank(text: str) -> bool:
    """True if a group has nothing to diarize (no text, or only spaces and '>>' markers)."""
    return not clean_text(text)


# --------------------------------------------------------------------------------------- #
# Programme chunks
# --------------------------------------------------------------------------------------- #
def _t(value: str) -> datetime:
    return datetime.strptime(value, "%H:%M:%S")


def _end(group: dict) -> datetime:
    return _t(group.get("broadcast_end_time") or group["broadcast_time"])


def _runs(groups: list) -> list:
    """Split time-ordered groups into contiguous runs of one programme on one channel/day."""
    runs, current = [], []
    for g in groups:
        if current:
            prev = current[-1]
            same = (g["broadcast_date"], g["channel_name"], g.get("program_id")) == \
                   (prev["broadcast_date"], prev["channel_name"], prev.get("program_id"))
            gap = (_t(g["broadcast_time"]) - _end(prev)).total_seconds() / 60
            if not same or gap > GROUP_MAX_MINUTES:
                runs.append(current)
                current = []
        current.append(g)
    if current:
        runs.append(current)
    return runs


def _context_before(run: list, index: int, minutes: int) -> list:
    """The groups just before run[index] that cover at least `minutes` minutes."""
    picked = []
    for g in reversed(run[:index]):
        picked.insert(0, g)
        span = (_end(run[index - 1]) - _t(picked[0]["broadcast_time"])).total_seconds() / 60 + 1
        if span >= minutes:
            break
    return picked


def chunk_id(group_ids: list) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "window::" + "|".join(group_ids)))


def make_chunk(groups: list, context_groups: list) -> dict:
    """Number the units of `groups` 1..N and attach read-only context text."""
    units = []
    for g in groups:
        for text in split_units(g.get("plain_text") or ""):
            units.append({"n": len(units) + 1, "text": text,
                          "group_id": g["group_id"], "time": g["broadcast_time"]})
    first = groups[0]
    return {
        "chunk_id": chunk_id([g["group_id"] for g in groups]),
        "channel_name": first["channel_name"],
        "broadcast_date": first["broadcast_date"],
        "program_title": first.get("program_title"),
        "groups": groups,
        "units": units,
        "context": clean_text(" ".join(g.get("plain_text") or "" for g in context_groups)),
    }


def build_chunks(groups: list, pending_ids=None,
                 max_minutes: int = WINDOW_MAX_MINUTES,
                 context_minutes: int = WINDOW_CONTEXT_MINUTES) -> list:
    """Cut time-ordered groups into chunks of at most `max_minutes` per programme run.

    Only groups in `pending_ids` (all, if None) are put in chunks; the others still count
    as context, so a resumed run gives the model the same lead-in it would have had.
    """
    pending = None if pending_ids is None else set(pending_ids)
    chunks = []
    for run in _runs(groups):
        current, start_idx = [], None
        for i, g in enumerate(run):
            is_pending = pending is None or g["group_id"] in pending
            if current:
                span = (_end(g) - _t(current[0]["broadcast_time"])).total_seconds() / 60 + 1
                if not is_pending or span > max_minutes:
                    chunks.append(make_chunk(current, _context_before(run, start_idx, context_minutes)))
                    current = []
            if is_pending:
                if not current:
                    start_idx = i
                current.append(g)
        if current:
            chunks.append(make_chunk(current, _context_before(run, start_idx, context_minutes)))
    return chunks


def render_transcript(chunk: dict) -> str:
    """The user prompt body: programme header, read-only context, numbered units."""
    lines = [f"CHANNEL: {chunk['channel_name']} | DATE: {chunk['broadcast_date']}"]
    lines.append("")
    lines.append("--- CONTEXT (preceding minutes; read only, do not label) ---")
    lines.append(chunk["context"] or "(none: this is the start of the programme)")
    lines.append("")
    lines.append(f"--- TRANSCRIPT ({len(chunk['units'])} units) ---")
    last_time = None
    for u in chunk["units"]:
        if u["time"] != last_time:
            lines.append(f"== {u['time']} ==")
            last_time = u["time"]
        lines.append(f"[{u['n']}] {u['text']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------- #
# Range contract
# --------------------------------------------------------------------------------------- #
def validate_turns(data: dict, n_units: int) -> tuple:
    """Check the model's turns tile units 1..n_units exactly; repair small violations.

    Returns (turns, repairs) where every turn has start, end, speaker, role, speaker_type,
    confidence, content. Raises ValueError if nothing usable came back.
    """
    roster = {}
    for s in data.get("speakers") or []:
        try:
            roster[int(s.get("id"))] = s
        except (TypeError, ValueError):
            continue

    cleaned = []
    for t in data.get("turns") or []:
        try:
            start, end = int(t.get("start")), int(t.get("end"))
        except (TypeError, ValueError):
            continue
        if end < start:
            start, end = end, start
        cleaned.append(dict(t, start=max(1, min(start, n_units)), end=max(1, min(end, n_units))))
    if not cleaned:
        raise ValueError("no valid turn ranges in the response")
    cleaned.sort(key=lambda t: (t["start"], t["end"]))

    turns, repairs, cursor = [], 0, 1
    for t in cleaned:
        if t["end"] < cursor:
            repairs += 1                 # fully covered by an earlier turn
            continue
        if t["start"] != cursor:
            repairs += 1                 # gap or overlap: this turn takes over from cursor
            t["start"] = cursor
        turns.append(t)
        cursor = t["end"] + 1
    if cursor <= n_units:
        repairs += 1
        turns[-1]["end"] = n_units

    out = []
    for t in turns:
        try:
            spk = roster.get(int(t.get("speaker_id")))
        except (TypeError, ValueError):
            spk = None
        try:
            conf = max(0.0, min(1.0, float(t.get("confidence"))))
        except (TypeError, ValueError):
            conf = None
        if spk is None:
            repairs += 1
            conf = min(conf, 0.3) if conf is not None else 0.3
        content = t.get("content") if t.get("content") in CONTENT_LABELS else "news"
        out.append({
            "start": t["start"], "end": t["end"],
            "speaker": ((spk or {}).get("name") or "Unknown").strip() or "Unknown",
            "role": (spk or {}).get("role") or None,
            "speaker_type": (spk or {}).get("speaker_type") or None,
            "confidence": conf,
            "content": content,
        })
    return out, repairs


def turns_to_dialogues(chunk: dict, turns: list) -> list:
    """Rebuild each turn's verbatim text from its units and split it at group boundaries,
    so every dialogue row belongs to one group (the export and stitching work per group).
    Order indexes restart at 0 in each group, as in the legacy attribution stage."""
    units = chunk["units"]
    groups = {g["group_id"]: g for g in chunk["groups"]}
    order = {gid: 0 for gid in groups}
    rows = []
    for t in turns:
        span = units[t["start"] - 1:t["end"]]
        pieces = []                      # [(group_id, [texts])] in order
        for u in span:
            if pieces and pieces[-1][0] == u["group_id"]:
                pieces[-1][1].append(u["text"])
            else:
                pieces.append((u["group_id"], [u["text"]]))
        for gid, texts in pieces:
            text = clean_text(" ".join(texts))
            if not text:
                continue
            g = groups[gid]
            rows.append({
                "dialogue_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{gid}|{order[gid]}")),
                "group_id": gid,
                "program_id": g.get("program_id"),
                "broadcast_time": g["broadcast_time"],
                "dialogue": text,
                "speaker": t["speaker"],
                "role": t["role"],
                "speaker_type": t["speaker_type"],
                "confidence_score": t["confidence"],
                "content": t["content"],
                "order_index": order[gid],
                "note": None,
            })
            order[gid] += 1
    return rows
