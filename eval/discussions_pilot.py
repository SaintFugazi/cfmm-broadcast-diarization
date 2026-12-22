"""Pilot: split programmes into whole discussions, then decide how each relates to Muslims/Islam.

Reads the SQLite results file (turns in reading order) and writes nothing back to it.

    python -m eval.discussions_pilot segment     # step 1: discussions per programme
    python -m eval.discussions_pilot classify    # step 2: relation of each discussion
    python -m eval.discussions_pilot review      # eval/out/discussions_pilot/review.xlsx
    python -m eval.discussions_pilot all
    python -m eval.discussions_pilot all --set grooming   # a different programme set

Each set writes to its own folder under eval/out/discussions_pilot/.

Step 1 sees one whole programme per call and returns only where each discussion STARTS
(a turn number). Each discussion runs to the turn before the next one starts, so every
turn lands in exactly one segment by construction: no gaps or overlaps to repair.

Step 2 sees one discussion per call, with its title, what started it and its neighbours,
and classifies it under eval/discussions/definitions.md. Keyword hits are passed as a hint
the model is told can be wrong, so discussions without any are still read in full.

Results are cached per programme and per discussion; rerun with --force to redo a step.
Temperature is left at the Gemini 3 default (1.0), as Google recommends.
"""

import argparse
import asyncio
import json
import os
import re
import sqlite3
from pathlib import Path

from config.paths import OUTPUT_DIR, REPO_ROOT
from utils.gemini_calls import add_usage, cost_usd, sdk_config, sdk_usage
from utils.gemini_client import make_client
from utils.keywords import load_matcher

MODEL = os.getenv("PILOT_MODEL", "gemini-3.1-flash-lite")
THINKING = os.getenv("PILOT_THINKING", "medium")
RESULTS = Path(OUTPUT_DIR) / "critical_mention_2026-12.sqlite"
OUT_ROOT = Path(REPO_ROOT) / "eval" / "out" / "discussions_pilot"
OUT = OUT_ROOT              # the first pilot's folder; other sets use OUT_ROOT / <set>
DEFINITIONS = Path(REPO_ROOT) / "eval" / "discussions" / "definitions.md"
CONCURRENCY = 8
WPM = 160          # speaking rate used to estimate minutes from words

PROGRAMMES = [
    # many keyword hits
    "2026-12-07 19:00:00 GBNUK (GB News)",
    "2026-12-13 06:00:00 BBCR4FM (BBC)",
    "2026-12-05 18:00:00 GBNUK (GB News)",          # 6 hours: the long-input test
    # one or two hits
    "2026-12-02 06:00:00 GBNUK (GB News)",
    "2026-12-02 18:00:00 ITV1LON (ITV)",
    "2026-12-08 22:00:00 BBCR4FM (BBC)",
    # no hits: anything related found here is what keywords miss
    "2026-12-13 10:00:00 LBC FM (LBC)",
    "2026-12-03 06:00:00 SKYNEWS (Sky News)",
    "2026-12-03 00:00:00 LBC FM (LBC)",
    "2026-12-10 06:00:00 GBNUK (GB News)",
]

# Second pilot: programmes where grooming, Southport, Rotherham, Bradford or "Pakistani" come up
# in turns without any keyword hit. Most have no hits at all, so anything related found here is
# what keywords miss. Southport also tests false positives: that attacker was not Muslim.
GROOMING = [
    "2026-12-13 09:30:00 GBNUK (GB News)",
    "2026-12-09 09:30:00 GBNUK (GB News)",
    "2026-12-02 07:00:00 LBC FM (LBC)",
    "2026-12-02 13:00:00 BBCWS (BBC)",
    "2026-12-04 17:51:00 BBCR5L (BBC)",
    "2026-12-08 06:00:00 LBC AM (LBC News)",
    "2026-12-08 06:00:00 ITV1LON (ITV)",
    "2026-12-08 19:00:00 C4 (Channel 4)",
    # these two do have keyword hits elsewhere in the programme
    "2026-12-13 18:00:00 GBNUK (GB News)",
    "2026-12-10 19:00:00 C4 (Channel 4)",
]
SETS = {"first": PROGRAMMES, "grooming": GROOMING}

# Names the naming test accepts on top of the keyword list: Islamist groups and word forms the
# list does not carry (definitions.md counts a named Islamist group as naming). Pilot-only; the
# keyword list itself is the user's and stays as supplied.
NAMING_EXTRA = re.compile(r"\b(hamas|hezbollah|hizbollah|taliban|isis|isil|daesh|islamophobes?)\b", re.I)

RELATIONS = ["direct", "passing", "reference", "none"]
ADJACENT = ["none", "middle_east_conflict", "terrorism_extremism", "immigration_asylum",
            "grooming_gangs", "religion_general", "race_ethnicity", "free_speech_blasphemy",
            "other"]


def _obj(props: dict, required=None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props),
            "propertyOrdering": list(props)}


SEGMENT_SCHEMA = _obj({"discussions": {"type": "array", "items": _obj({
    "start_turn": {"type": "integer"},
    "kind": {"type": "string", "enum": ["discussion", "headlines", "filler"]},
    "title": {"type": "string"},
    "trigger": {"type": "string"},
    "continues": {"type": "integer"},
})}})

CLASSIFY_SCHEMA = _obj({
    "reasoning": {"type": "string"},
    "evidence": {"type": "array", "items": _obj({"turn": {"type": "integer"},
                                                 "quote": {"type": "string"}})},
    "relation": {"type": "string", "enum": RELATIONS},
    "via_proxy": {"type": "boolean"},
    "stands_in_for": {"type": "string"},
    "adjacent_topic": {"type": "string", "enum": ADJACENT},
    "confidence": {"type": "number"},
})


# --------------------------------------------------------------------------- #
# Definitions and prompts
# --------------------------------------------------------------------------- #
def _sections() -> dict:
    """definitions.md split on '## ' headings -> {heading number: text}."""
    text = DEFINITIONS.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.M)
    return {p.split(".", 1)[0].strip(): "## " + p for p in parts[1:] if p[:1].isdigit()}


def segment_prompt() -> str:
    return f"""You split one UK broadcast programme into its discussions.

{_sections()["1"]}

YOUR TASK
The transcript is a numbered list of speaker turns: [T<number>] <time> <speaker> (<content label>): <text>.
The content label (news, advert, promo, weather, sport, other) comes from an earlier automatic step
and is usually, not always, right.

List every segment of the programme in order. For each, give:
- start_turn: the T number of its first turn. The first segment starts at T0. A segment runs from
  its start_turn to the turn before the next segment's start_turn, so every turn is in exactly one.
- kind: discussion, headlines or filler.
- title: what it is about, in at most 12 words.
- trigger: one sentence on what raised the topic here: the news event, the caller, the guest, the
  report, or the earlier item it follows. Use what the programme itself says.
- continues: the position (0 = first segment in your list) of an earlier segment whose topic this
  one returns to, or -1.

Put the start where the topic is RAISED, including the host's set-up or the newsreader's lead-in;
that is why the discussion happens and it belongs inside it. Do not split a discussion because a
new speaker or caller joins; do split when the topic changes, even if the speakers stay the same.
Do not merge separate stories because they share a theme. On rolling news, every story in every
bulletin cycle is its own segment; never give one title to a stretch covering several stories."""


def classify_prompt() -> str:
    s = _sections()
    return f"""You decide how one discussion from a UK broadcast relates to Muslims and Islam.

{s["2"]}

{s["3"]}

YOUR TASK
Judge the discussion as a whole, from its own text. You are also given its title, what started
it and the titles of the segments around it, for context only.

Keyword hits come from an automatic word match against a list of terms. They can mislead (a
person's name containing "Allah") and they find nothing in the **reference** category, so never
decide from them alone, and never assume a discussion without hits is unrelated.

Return:
- reasoning: two or three sentences on why the relation fits.
- evidence: the turns your decision rests on, each with a short verbatim quote (at most 30 words)
  copied exactly from that turn. Empty for "none" when nothing comes close.
- relation: direct, passing, reference or none. Never infer religion from a person's name.
- via_proxy: true when the relation rests on a stand-in for Muslims or Islam rather than their
  being named: always for "reference", and for "passing by proxy". Otherwise false.
- stands_in_for: when via_proxy is true, what in the text points to Muslims or Islam and why a
  listener would read it that way. Otherwise empty.
- adjacent_topic: the nearby topic area, if any, whatever the relation.
- confidence: how sure you are of the relation, from 0 to 1."""


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def slug(window_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", window_id).strip("_")


def load_turns(conn, window_id: str) -> list:
    rows = conn.execute("""SELECT turn_index, broadcast_time, speaker, role, content, text,
                                  keyword_hits, keyword_terms
                           FROM turns WHERE window_id = ? ORDER BY turn_index""", (window_id,))
    return [dict(zip(("i", "time", "speaker", "role", "content", "text", "kw", "kw_terms"), r))
            for r in rows]


def render(turns: list, offset: int = 0) -> str:
    return "\n".join(f"[T{offset + n}] {(t['time'] or '')[:5]} {t['speaker'] or 'Unknown'} "
                     f"({t['content'] or '?'}): {t['text'] or ''}" for n, t in enumerate(turns))


def segments_from(raw: list, n_turns: int) -> tuple:
    """Model starts -> [(start, end, item)], plus problems found. Starts must increase."""
    problems, kept, last = [], [], -1
    for pos, item in enumerate(raw):
        start = item.get("start_turn")
        if not isinstance(start, int) or start <= last or start >= n_turns:
            problems.append(f"segment {pos}: start_turn {start} dropped (out of order or range)")
            continue
        kept.append(dict(item, _pos=pos))
        last = start
    if not kept:
        return [], problems + ["no usable segments"]
    if kept[0]["start_turn"] != 0:
        problems.append(f"first segment started at T{kept[0]['start_turn']}; moved to T0")
        kept[0]["start_turn"] = 0
    out = []
    for k, item in enumerate(kept):
        end = kept[k + 1]["start_turn"] - 1 if k + 1 < len(kept) else n_turns - 1
        out.append((item["start_turn"], end, item))
    return out, problems


# --------------------------------------------------------------------------- #
# Model calls
# --------------------------------------------------------------------------- #
async def call(client, sem, system: str, user: str, schema: dict, max_out: int, tries: int = 3):
    config = sdk_config(system, schema, thinking_level=THINKING, max_output_tokens=max_out)
    usage, last = {}, None
    for _ in range(tries):
        async with sem:
            try:
                resp = await client.aio.models.generate_content(model=MODEL, contents=user,
                                                                config=config)
            except Exception as exc:  # noqa: BLE001
                last = exc
                await asyncio.sleep(5)
                continue
        add_usage(usage, sdk_usage(resp))
        try:
            return json.loads(resp.text), usage
        except (TypeError, json.JSONDecodeError) as exc:
            last = exc
    raise RuntimeError(f"no usable answer after {tries} tries: {last}") from None


def _save(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


async def run_segment(force: bool) -> None:
    conn = sqlite3.connect(RESULTS)
    client, sem, system = make_client(), asyncio.Semaphore(CONCURRENCY), segment_prompt()

    async def one(wid):
        dest = OUT / "step1" / f"{slug(wid)}.json"
        if dest.exists() and not force:
            return
        turns = load_turns(conn, wid)
        user = f"PROGRAMME: {wid}\n\nTRANSCRIPT:\n{render(turns)}"
        data, usage = await call(client, sem, system, user, SEGMENT_SCHEMA, 65536)
        _save(dest, {"window_id": wid, "model": MODEL, "thinking": THINKING, "usage": usage,
                     "cost_usd": cost_usd(MODEL, usage), "discussions": data["discussions"]})
        print(f"  step 1 {wid}: {len(data['discussions'])} segment(s), "
              f"${cost_usd(MODEL, usage):.4f}")

    await asyncio.gather(*(one(w) for w in PROGRAMMES))


async def run_classify(force: bool) -> None:
    conn = sqlite3.connect(RESULTS)
    client, sem, system = make_client(), asyncio.Semaphore(CONCURRENCY), classify_prompt()
    jobs = []
    for wid in PROGRAMMES:
        step1 = OUT / "step1" / f"{slug(wid)}.json"
        if not step1.exists():
            print(f"  skip {wid}: run segment first")
            continue
        turns = load_turns(conn, wid)
        segs, _ = segments_from(json.loads(step1.read_text(encoding="utf-8"))["discussions"],
                                len(turns))
        titles = [s[2].get("title", "") for s in segs]
        for k, (start, end, item) in enumerate(segs):
            if item.get("kind") == "filler" and not any(t["kw"] for t in turns[start:end + 1]):
                continue
            jobs.append((wid, k, start, end, item, turns, titles, segs))

    async def one(wid, k, start, end, item, turns, titles, segs):
        dest = OUT / "step2" / slug(wid) / f"{k:03d}.json"
        if dest.exists() and not force:
            return
        part = turns[start:end + 1]
        kw = {}
        for t in part:
            for term in (t["kw_terms"] or "").split(", "):
                if term:
                    m = re.match(r"(.+?) \((\d+)\)$", term)
                    name, n = (m.group(1), int(m.group(2))) if m else (term, 1)
                    kw[name] = kw.get(name, 0) + n
        cont = item.get("continues", -1)
        earlier = next((s[2].get("title") for s in segs if s[2]["_pos"] == cont), None) \
            if isinstance(cont, int) and cont >= 0 else None
        user = (f"PROGRAMME: {wid}\n"
                f"DISCUSSION TITLE: {item.get('title')}\n"
                f"WHAT STARTED IT: {item.get('trigger')}\n"
                f"CONTINUES AN EARLIER DISCUSSION: {earlier or 'no'}\n"
                f"SEGMENT BEFORE: {titles[k - 1] if k else '(start of programme)'}\n"
                f"SEGMENT AFTER: {titles[k + 1] if k + 1 < len(titles) else '(end of programme)'}\n"
                f"KEYWORD HITS (automatic word match): "
                f"{', '.join(f'{a} ({b})' for a, b in kw.items()) or 'none'}\n\n"
                f"TRANSCRIPT:\n{render(part, start)}")
        try:
            data, usage = await call(client, sem, system, user, CLASSIFY_SCHEMA, 8192)
        except RuntimeError as exc:
            print(f"  step 2 {wid} #{k}: FAILED {exc}")
            return
        _save(dest, {"window_id": wid, "index": k, "start": start, "end": end, "usage": usage,
                     "cost_usd": cost_usd(MODEL, usage), "keywords": kw, **data})

    print(f"  step 2: {len(jobs)} discussion(s) to classify")
    await asyncio.gather(*(one(*j) for j in jobs))


# --------------------------------------------------------------------------- #
# Review workbook
# --------------------------------------------------------------------------- #
def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", (s or "").lower()).strip()


def review() -> Path:
    import pandas as pd

    conn = sqlite3.connect(RESULTS)
    matcher = load_matcher()
    rows, progs, problems_all = [], [], []
    for wid in PROGRAMMES:
        step1 = OUT / "step1" / f"{slug(wid)}.json"
        if not step1.exists():
            continue
        s1 = json.loads(step1.read_text(encoding="utf-8"))
        turns = load_turns(conn, wid)
        segs, problems = segments_from(s1["discussions"], len(turns))
        problems_all += [(wid, p) for p in problems]
        by_pos = {s[2]["_pos"]: s[2].get("title") for s in segs}
        cost2 = 0.0
        for k, (start, end, item) in enumerate(segs):
            part = turns[start:end + 1]
            words = sum(len((t["text"] or "").split()) for t in part)
            f2 = OUT / "step2" / slug(wid) / f"{k:03d}.json"
            c = json.loads(f2.read_text(encoding="utf-8")) if f2.exists() else {}
            cost2 += c.get("cost_usd", 0) or 0
            texts = {start + n: _norm(t["text"]) for n, t in enumerate(part)}
            ev = c.get("evidence") or []
            verified = all(_norm(e.get("quote")) and _norm(e.get("quote")) in texts.get(e.get("turn"), "")
                           for e in ev) if ev else None
            cont = item.get("continues", -1)
            named = any((matcher and matcher.count(e.get("quote") or ""))
                        or NAMING_EXTRA.search(e.get("quote") or "") for e in ev)
            proxy = bool(c.get("via_proxy") and (c.get("stands_in_for") or "").strip())
            rows.append({
                "programme": wid, "#": k, "kind": item.get("kind"),
                "turns": f"T{start}-T{end}", "starts": (part[0]["time"] or "")[:5],
                "est_min": round(words / WPM, 1), "words": words,
                "title": item.get("title"), "what_started_it": item.get("trigger"),
                "continues": by_pos.get(cont) if isinstance(cont, int) and cont >= 0 else None,
                # A "passing" verdict needs Muslims or Islam named in its evidence; without
                # that it is demoted to "none". The model's own answer stays in model_relation.
                "relation": ("none" if c.get("relation") == "passing" and not named and not proxy
                             else c.get("relation", "(filler, not classified)" if item.get("kind") == "filler" else None)),
                "model_relation": c.get("relation"),
                "confidence": c.get("confidence"), "adjacent_topic": c.get("adjacent_topic"),
                "stands_in_for": c.get("stands_in_for") or None,
                "evidence": "\n".join(f"T{e.get('turn')}: {e.get('quote')}" for e in ev) or None,
                "quotes_found_in_text": verified,
                "evidence_names_muslims": named,
                "naming_test": ("proxy" if c.get("relation") == "passing" and not named and proxy
                                else "FAIL" if c.get("relation") in ("direct", "passing") and not named
                                else "ok" if c.get("relation") else None),
                # Ruled 2026-12-22: passing by proxy counts, and is flagged for a person to check.
                "review_flag": ("passing by proxy" if c.get("relation") == "passing" and proxy and not named
                                else "reference" if c.get("relation") == "reference" else None),
                "keyword_hits": sum(t["kw"] or 0 for t in part),
                "keyword_terms": ", ".join(f"{a} ({b})" for a, b in (c.get("keywords") or {}).items()) or None,
                "reasoning": c.get("reasoning"),
                "transcript": render(part, start)[:32000],
            })
        mine = [r for r in rows if r["programme"] == wid]
        disc = [r for r in mine if r["kind"] != "filler"]
        progs.append({
            "programme": wid, "turns": len(turns),
            "words": sum(len((t["text"] or "").split()) for t in turns),
            "segments": len(mine), "discussions": len(disc),
            "filler": len(mine) - len(disc),
            "median_discussion_min": round(sorted(r["est_min"] for r in disc)[len(disc) // 2], 1) if disc else None,
            "longest_discussion_min": max((r["est_min"] for r in disc), default=None),
            **{rel: sum(1 for r in mine if r["relation"] == rel) for rel in RELATIONS},
            "related_without_keywords": sum(1 for r in mine if r["relation"] in ("direct", "passing", "reference") and not r["keyword_hits"]),
            "flagged_for_review": sum(1 for r in mine if r.get("review_flag")),
            "naming_test_fails": sum(1 for r in mine if r.get("naming_test") == "FAIL"),
            "keywords_but_none": sum(1 for r in mine if r["relation"] == "none" and r["keyword_hits"]),
            "keyword_hits": sum(t["kw"] or 0 for t in turns),
            "cost_step1_usd": round(s1.get("cost_usd") or 0, 4), "cost_step2_usd": round(cost2, 4),
            "segment_problems": len(problems),
        })

    df = pd.DataFrame(rows)
    dest = OUT / "review.xlsx"
    with pd.ExcelWriter(dest) as xw:
        pd.DataFrame(progs).to_excel(xw, sheet_name="programmes", index=False)
        related = df[df["relation"].isin(["direct", "passing", "reference"])]
        related.to_excel(xw, sheet_name="related", index=False)
        df[df["review_flag"].notna()].to_excel(xw, sheet_name="flagged", index=False)
        df[(df["relation"].isin(["direct", "passing", "reference"]) & (df["keyword_hits"] == 0))
           | ((df["relation"] == "none") & (df["keyword_hits"] > 0))].to_excel(
            xw, sheet_name="keywords_vs_model", index=False)
        df.to_excel(xw, sheet_name="all_segments", index=False)
        pd.DataFrame(problems_all, columns=["programme", "problem"]).to_excel(
            xw, sheet_name="segment_problems", index=False)
    print(f"  wrote {dest}")
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["segment", "classify", "review", "all"])
    p.add_argument("--force", action="store_true", help="redo cached results")
    p.add_argument("--set", choices=list(SETS), default="first", help="which programmes")
    a = p.parse_args()
    global PROGRAMMES, OUT
    PROGRAMMES = SETS[a.set]
    OUT = OUT_ROOT if a.set == "first" else OUT_ROOT / a.set
    if a.step in ("segment", "all"):
        asyncio.run(run_segment(a.force))
    if a.step in ("classify", "all"):
        asyncio.run(run_classify(a.force))
    if a.step in ("review", "all"):
        review()


if __name__ == "__main__":
    main()
