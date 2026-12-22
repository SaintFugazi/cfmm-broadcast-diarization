"""Model bake-off for the window engine: same December chunks, several Gemini models, one
reference, scored on diarization quality, safety blocks and cost.

    python -m eval.bakeoff models                                   # model ids your key can use
    python -m eval.bakeoff sample --csv <export.csv> --per_channel 3
    python -m eval.bakeoff run --name lite-low  --model gemini-3.1-flash-lite --thinking LOW
    python -m eval.bakeoff run --name ref       --model <a Pro model id>      --thinking HIGH
    python -m eval.bakeoff score --reference ref --candidates lite-low flash-low

Optional, to score today's pipeline on the same minutes:
    python -m eval.bakeoff legacy_csv          # writes data/input/eval_sample.csv
    python main.py --filename eval_sample      # the legacy engine (prints its own cost)
    python -m eval.bakeoff score --reference ref --candidates lite-low --legacy_db eval_sample.db

Everything lives in eval/out/ (git-ignored). The sample is fixed once written, so every
model sees identical inputs. Metrics compare each candidate with the reference unit by unit:
  turn_f1       did it put speaker changes in the same places (exact unit)?
  turn_f1_pm1   the same, allowing one unit of slack
  who_is_who    share of units in the same speaker cluster, names ignored
                (each candidate speaker is mapped to the reference speaker it overlaps most)
  name_acc      on units where the reference gives a real name, did the candidate name the
                same person? ("Ali" matches "Ali Fortescue")
  content_acc   same content label (news/advert/...)
  news_agree    same news / not-news decision
  unknown       share of units labelled Unknown
  blocked       chunks refused by the safety filter (after retrying group by group)
The reference is a model too: spot-check it with the review sheet before trusting the scores.
"""

import argparse
import asyncio
import json
import os
import random
import re
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.constants import GEMINI_RPM_LIMIT, WINDOW_CONTEXT_MINUTES, \
    WINDOW_MAX_OUTPUT_TOKENS  # noqa: E402
from pipeline.windowing import build_chunks, clean_text, needs_punctuation, render_transcript  # noqa: E402
from utils.gemini_calls import add_usage, cost_usd  # noqa: E402
from utils.rate_limit import AsyncRateLimiter, SafetyBlockedError  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SAMPLE = os.path.join(OUT, "sample.json")

GENERIC = {"presenter", "newsreader", "reporter", "caller", "guest", "host", "anchor", "unknown",
           "voiceover", "crowd", "clip", "weather", "correspondent", "interviewee", "the", "and",
           "in", "unison", "audience", "speaker", "studio", "male", "female", "man", "woman",
           "protester", "editor", "political", "news", "sky", "bbc", "itv", "gb", "lbc", "of"}


# --------------------------------------------------------------------------------------- #
# sample
# --------------------------------------------------------------------------------------- #
def cmd_sample(args):
    from pipeline.group import GroupTranscript
    from utils.csv_loader import CSVLoader
    from utils.db_manager import DatabaseManager

    df = CSVLoader.load(args.csv)
    tmp = tempfile.mkdtemp()
    db = DatabaseManager(os.path.join(tmp, "sample.db"))
    GroupTranscript(db, df).group()
    groups = db.get_groups_for_windows()
    chunks = [c for c in build_chunks(groups) if c["units"]
              and not any(needs_punctuation(g["plain_text"]) for g in c["groups"])]

    rng = random.Random(args.seed)
    by_channel = defaultdict(list)
    for c in chunks:
        by_channel[c["channel_name"]].append(c)
    picked = []
    for channel, items in sorted(by_channel.items()):
        items.sort(key=lambda c: (c["broadcast_date"], c["groups"][0]["broadcast_time"]))
        step = len(items) / args.per_channel
        offset = rng.random() * step                  # evenly spread over days and hours
        picked += [items[int(offset + i * step)] for i in range(min(args.per_channel, len(items)))]

    os.makedirs(OUT, exist_ok=True)
    with open(SAMPLE, "w", encoding="utf-8") as f:
        json.dump({"csv": os.path.abspath(args.csv), "chunks": picked}, f, ensure_ascii=False)
    minutes = sum(_minutes(c) for c in picked)
    print(f"Sampled {len(picked)} chunk(s) from {len(by_channel)} channel(s): "
          f"{minutes} broadcast minutes, {sum(len(c['units']) for c in picked):,} units -> {SAMPLE}")


def _minutes(chunk) -> int:
    from datetime import datetime
    t = lambda s: datetime.strptime(s, "%H:%M:%S")  # noqa: E731
    g = chunk["groups"]
    return int((t(g[-1]["broadcast_end_time"] or g[-1]["broadcast_time"])
                - t(g[0]["broadcast_time"])).total_seconds() // 60) + 1


def _load_sample():
    with open(SAMPLE, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------- #
# models / run
# --------------------------------------------------------------------------------------- #
def cmd_models(_args):
    from utils.gemini_client import make_client
    client = make_client()
    for m in client.models.list():
        name = m.name.replace("models/", "")
        if "gemini" in name and "generateContent" in (m.supported_actions or []):
            print(name)


def cmd_run(args):
    from utils.gemini_client import make_client
    from pipeline.window_diarize import ModelSettings, call_chunk, interpret, load_window_prompt, \
        split_chunk

    sample = _load_sample()
    if args.limit:
        sample["chunks"] = sample["chunks"][:args.limit]       # smoke test
    run_path = os.path.join(OUT, f"run_{args.name}.json")
    previous = None
    if args.retry_failed:
        # Keep the chunks that worked, redo the rest, and add up the usage of both passes.
        with open(run_path, encoding="utf-8") as f:
            previous = json.load(f)
        sample["chunks"] = [c for c in sample["chunks"]
                            if previous["results"].get(c["chunk_id"], {}).get("status") != "ok"]
        print(f"Retrying {len(sample['chunks'])} chunk(s) of {args.name}")
    settings = ModelSettings(args.model, args.thinking, temperature=args.temperature,
                             max_output_tokens=args.max_output or WINDOW_MAX_OUTPUT_TOKENS)
    system_prompt, user_template = load_window_prompt()
    client = make_client()
    results, usage = {}, {}

    async def one(chunk, limiter, sem):
        """-> list of (sub_chunk, status, payload): blocked chunks retried group by group."""
        async with sem:
            try:
                text, u = await call_chunk(client, settings, system_prompt, user_template,
                                           chunk, limiter)
                add_usage(usage, u)
                turns, repairs = interpret(chunk, text)
                return [(chunk, "ok", {"turns": turns, "repairs": repairs})]
            except SafetyBlockedError as e:
                add_usage(usage, getattr(e, "usage", {}))
                if len(chunk["groups"]) == 1:
                    return [(chunk, "blocked", str(e))]
            except Exception as e:  # truncation, bad JSON, exhausted retries
                add_usage(usage, getattr(e, "usage", {}))
                return [(chunk, "error", f"{type(e).__name__}: {e}")]
        subs = split_chunk(chunk, len(chunk["groups"]))
        return [r for parts in await asyncio.gather(*(one(s, limiter, sem) for s in subs))
                for r in parts]

    all_groups = _all_groups() if args.context_minutes else None

    async def main():
        limiter, sem = AsyncRateLimiter(GEMINI_RPM_LIMIT), asyncio.Semaphore(args.concurrency)
        # One list of sub-chunk results per sample chunk (a single chunk unless --max_minutes).
        async def per_chunk(c):
            if args.context_minutes:
                subs = rechunk(c, args.max_minutes, all_groups, args.context_minutes)
            elif args.max_minutes:
                subs = rechunk(c, args.max_minutes)
            else:
                subs = [c]
            return await asyncio.gather(*(one(s, limiter, sem) for s in subs))
        out = await asyncio.gather(*(per_chunk(c) for c in sample["chunks"]))
        await client.aio.aclose()
        return out

    for chunk, parts in zip(sample["chunks"], asyncio.run(main())):
        results[chunk["chunk_id"]] = _merge_parts(chunk, [p for group in parts for p in group])

    if previous:
        add_usage(usage, previous["usage"])
        results = {**previous["results"], **results}
    run = {"name": args.name, "model": settings.model, "thinking": settings.thinking_level,
           "temperature": settings.temperature, "max_minutes": args.max_minutes or None,
           "context_minutes": args.context_minutes or None,
           "usage": usage, "results": results}
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=1)
    statuses = Counter(r["status"] for r in results.values())
    print(f"{args.name}: {dict(statuses)} | tokens {usage} | est. cost "
          f"${cost_usd(settings.model, usage):.4f} realtime, "
          f"${cost_usd(settings.model, usage, batch=True):.4f} batch")


def _merge_parts(chunk, parts):
    """Turn sub-chunk results back into one per-unit labelling of the whole chunk."""
    offset_by_group, n = {}, 0
    for u in chunk["units"]:
        offset_by_group.setdefault(u["group_id"], n)
        n += 1
    units = [None] * len(chunk["units"])
    status, repairs, blocked_groups = "ok", 0, 0
    for sub, st, payload in parts:
        base = offset_by_group.get(sub["groups"][0]["group_id"], 0)
        if st == "ok":
            repairs += payload["repairs"]
            for t in payload["turns"]:
                for i in range(t["start"], t["end"] + 1):
                    units[base + i - 1] = {"speaker": t["speaker"], "content": t["content"],
                                           "start": base + t["start"]}
        elif st == "blocked":
            blocked_groups += len(sub["groups"])
            status = "partly_blocked"
        else:
            status = "error"
    if blocked_groups == len(chunk["groups"]):
        status = "blocked"
    elif status == "ok" and any(u is None for u in units):
        status = "error"          # some units never came back labelled
    # Like the pipeline's boundary stitching: a turn that runs across the join of two
    # sub-chunks with the same speaker on both sides is one turn, not two.
    for sub, _, _ in parts[1:]:
        i = offset_by_group.get(sub["groups"][0]["group_id"], 0)
        if 0 < i < len(units) and units[i] and units[i - 1] and \
                units[i]["speaker"].strip().lower() == units[i - 1]["speaker"].strip().lower():
            old, new = units[i]["start"], units[i - 1]["start"]
            j = i
            while j < len(units) and units[j] and units[j]["start"] == old:
                units[j]["start"] = new
                j += 1
    return {"status": status, "repairs": repairs, "blocked_groups": blocked_groups,
            "units": units, "errors": [p for _, st, p in parts if st == "error"]}


SAMPLE_CONTEXT_MINUTES = 5   # lead-in the fixed sample was cut with; earlier runs used it


def rechunk(chunk, max_minutes, all_groups=None, context_minutes=None):
    """Split a sample chunk into production-style chunks of at most `max_minutes`.

    Without `all_groups` the first part keeps the chunk's own lead-in and the others get the
    preceding SAMPLE_CONTEXT_MINUTES of the chunk, whatever the pipeline default is. With `all_groups` (the whole day, see _all_groups) every
    part gets `context_minutes` of lead-in exactly as the pipeline would build it, reaching
    back before the sample chunk where needed."""
    if all_groups is None:
        subs = build_chunks(chunk["groups"], max_minutes=max_minutes,
                            context_minutes=SAMPLE_CONTEXT_MINUTES)
        subs[0]["context"] = chunk["context"]
        return subs
    day = [g for g in all_groups if g["broadcast_date"] == chunk["broadcast_date"]
           and g["channel_name"] == chunk["channel_name"]]
    subs = build_chunks(day, pending_ids={g["group_id"] for g in chunk["groups"]},
                        max_minutes=max_minutes or 10 ** 6,
                        context_minutes=context_minutes or WINDOW_CONTEXT_MINUTES)
    covered = [g["group_id"] for s in subs for g in s["groups"]]
    if covered != [g["group_id"] for g in chunk["groups"]]:
        raise RuntimeError(f"re-cutting chunk {chunk['chunk_id']} lost groups "
                           f"({len(covered)}/{len(chunk['groups'])}); delete eval/out/groups.json")
    return subs


def _all_groups():
    """Every group of the sampled channel-days (the FULL sample, whatever --limit says),
    rebuilt from the export once and cached."""
    sample = _load_sample()
    wanted = {(c["broadcast_date"], c["channel_name"]) for c in sample["chunks"]}
    path = os.path.join(OUT, "groups.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            groups = json.load(f)
        if {(g["broadcast_date"], g["channel_name"]) for g in groups} >= wanted:
            return groups
    from pipeline.group import GroupTranscript
    from utils.csv_loader import CSVLoader
    from utils.db_manager import DatabaseManager
    db = DatabaseManager(os.path.join(tempfile.mkdtemp(), "groups.db"))
    GroupTranscript(db, CSVLoader.load(sample["csv"])).group()
    groups = [g for g in db.get_groups_for_windows()
              if (g["broadcast_date"], g["channel_name"]) in wanted]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False)
    return groups


# --------------------------------------------------------------------------------------- #
# legacy comparison
# --------------------------------------------------------------------------------------- #
def cmd_legacy_csv(_args):
    import pandas as pd
    from utils.csv_loader import CSVLoader
    sample = _load_sample()
    df = CSVLoader.load(sample["csv"])
    keep = set()
    for c in sample["chunks"]:
        for g in c["groups"]:
            keep.add((c["channel_name"], g["broadcast_date"], g["broadcast_time"],
                      g["broadcast_end_time"] or g["broadcast_time"]))
    times = df["Broadcast Time"].astype(str)
    dates = df["Broadcast Date"].dt.strftime("%Y-%m-%d")
    mask = pd.Series(False, index=df.index)
    for channel, date, start, end in keep:
        mask |= (df["Channel Name"] == channel) & (dates == date) & (times >= start) & (times <= end)
    # Write the loader's rows back in Critical Mention's format so main.py reads them unchanged.
    out = df.loc[mask].copy()
    out["Broadcast Date"] = out["Broadcast Date"].dt.strftime("%m/%d/%Y")
    out["Broadcast Time"] = out["Broadcast Time"].apply(lambda t: t.strftime("%I:%M %p").lstrip("0") + " GMT")
    from config.paths import INPUT_DIR
    path = os.path.join(INPUT_DIR, "eval_sample.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path}. Run: python main.py --filename eval_sample")


def _norm_words(text):
    return re.findall(r"[a-z0-9']+", clean_text(text).lower())


def legacy_labels(db_path, chunk):
    """Map legacy dialogues back onto the chunk's units by word alignment (legacy text is
    rewritten, so exact matching is impossible). Units the legacy run dropped as not
    relevant get None."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    lw, lspk = [], []
    for g in chunk["groups"]:
        rows = con.execute(
            """SELECT d.dialogue, d.speaker FROM dialogues d JOIN grouped g ON d.group_id = g.group_id
               WHERE g.channel_name = ? AND g.broadcast_date = ? AND g.broadcast_time = ?
               ORDER BY d.order_index""",
            (chunk["channel_name"], g["broadcast_date"], g["broadcast_time"])).fetchall()
        for r in rows:
            for w in _norm_words(r["dialogue"]):
                lw.append(w)
                lspk.append(r["speaker"])
    con.close()
    uw, uidx = [], []
    for i, u in enumerate(chunk["units"]):
        for w in _norm_words(u["text"]):
            uw.append(w)
            uidx.append(i)
    votes = defaultdict(Counter)
    for a, b, size in SequenceMatcher(None, uw, lw, autojunk=False).get_matching_blocks():
        for k in range(size):
            votes[uidx[a + k]][lspk[b + k]] += 1
    return {"status": "ok", "repairs": 0, "blocked_groups": 0, "errors": [],
            "units": _units_from_speakers(
                [votes[i].most_common(1)[0][0] if votes[i] else None
                 for i in range(len(chunk["units"]))])}


def _units_from_speakers(speakers):
    """Per-unit speaker labels -> unit dicts; a new turn starts wherever the label changes.
    None (no legacy text aligned there, e.g. dropped as not relevant) stays None."""
    units, prev = [], None
    for i, spk in enumerate(speakers):
        if spk is None:
            units.append(None)
        else:
            start = units[-1]["start"] if spk == prev and units and units[-1] else i + 1
            units.append({"speaker": spk, "content": None, "start": start})
        prev = spk
    return units




# --------------------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------------------- #
def _tokens(name):
    return {t for t in re.findall(r"[a-z]+", (name or "").lower()) if t not in GENERIC and len(t) > 1}


def _same_person(a, b):
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb and ta & tb)


def _boundaries(units):
    return {i for i in range(1, len(units))
            if units[i] and units[i - 1] and units[i]["start"] != units[i - 1]["start"]}


def score_chunk(ref, cand):
    """Unit-level comparison of one chunk; units either side lacks are skipped."""
    idx = [i for i, (r, c) in enumerate(zip(ref["units"], cand["units"])) if r and c]
    if not idx:
        return None
    rb, cb = _boundaries(ref["units"]), _boundaries(cand["units"])
    rb, cb = {b for b in rb if b in idx}, {b for b in cb if b in idx}
    tp = len(rb & cb)
    tp1 = sum(1 for b in cb if {b - 1, b, b + 1} & rb)
    overlap = defaultdict(Counter)
    for i in idx:
        overlap[cand["units"][i]["speaker"]][ref["units"][i]["speaker"]] += 1
    mapping = {c: o.most_common(1)[0][0] for c, o in overlap.items()}
    named = [i for i in idx if _tokens(ref["units"][i]["speaker"])]
    with_content = [i for i in idx if cand["units"][i]["content"]]
    return {
        "units": len(idx), "ref_b": len(rb), "cand_b": len(cb), "tp": tp, "tp1": tp1,
        "who": sum(mapping[cand["units"][i]["speaker"]] == ref["units"][i]["speaker"] for i in idx),
        "named": len(named),
        "name_ok": sum(_same_person(cand["units"][i]["speaker"], ref["units"][i]["speaker"])
                       for i in named),
        "content_n": len(with_content),
        "content_ok": sum(cand["units"][i]["content"] == ref["units"][i]["content"]
                          for i in with_content),
        "news_ok": sum((cand["units"][i]["content"] == "news") == (ref["units"][i]["content"] == "news")
                       for i in with_content),
        "unknown": sum((cand["units"][i]["speaker"] or "").lower() == "unknown" for i in idx),
    }


def cmd_score(args):
    import pandas as pd
    sample = _load_sample()
    chunks = {c["chunk_id"]: c for c in sample["chunks"]}
    minutes = sum(_minutes(c) for c in chunks.values())

    def load(name):
        with open(os.path.join(OUT, f"run_{name}.json"), encoding="utf-8") as f:
            return json.load(f)

    ref = load(args.reference)
    runs = [load(n) for n in args.candidates]
    if args.legacy_db:
        runs.append({"name": "legacy", "model": "legacy pipeline", "usage": {},
                     "results": {cid: legacy_labels(args.legacy_db, c) for cid, c in chunks.items()}})

    rows = []
    for run in [ref] + runs:
        tot = Counter()
        statuses = Counter(r["status"] for r in run["results"].values())
        for cid in chunks:
            s = score_chunk(ref["results"][cid], run["results"].get(cid, {"units": []}) or {"units": []}) \
                if run is not ref else None
            if s:
                tot.update(s)
        p = tot["tp"] / tot["cand_b"] if tot["cand_b"] else 0
        r = tot["tp"] / tot["ref_b"] if tot["ref_b"] else 0
        p1 = tot["tp1"] / tot["cand_b"] if tot["cand_b"] else 0
        r1 = min(1.0, tot["tp1"] / tot["ref_b"]) if tot["ref_b"] else 0
        cost = cost_usd(run["model"], run["usage"]) if run["usage"] else None
        if run["name"] == "legacy" and args.legacy_cost is not None:
            cost = args.legacy_cost
        rows.append({
            "run": run["name"] + (" (reference)" if run is ref else ""),
            "model": run["model"] + (f" / {run.get('thinking')}" if run.get("thinking") else "")
                     + (f" / {run['max_minutes']}min" if run.get("max_minutes") else "")
                     + (f" +{run['context_minutes']}ctx" if run.get("context_minutes") else ""),
            "turn_f1": (round(2 * p * r / (p + r), 3) if p + r else 0.0) if tot["units"] else None,
            "turn_f1_pm1": (round(2 * p1 * r1 / (p1 + r1), 3) if p1 + r1 else 0.0) if tot["units"] else None,
            "who_is_who": round(tot["who"] / tot["units"], 3) if tot["units"] else None,
            "name_acc": round(tot["name_ok"] / tot["named"], 3) if tot["named"] else None,
            "content_acc": round(tot["content_ok"] / tot["content_n"], 3) if tot["content_n"] else None,
            "news_agree": round(tot["news_ok"] / tot["content_n"], 3) if tot["content_n"] else None,
            "unknown": round(tot["unknown"] / tot["units"], 3) if tot["units"] else None,
            "blocked": statuses.get("blocked", 0) + statuses.get("partly_blocked", 0),
            "errors": statuses.get("error", 0),
            "usd_per_hour_realtime": round(cost / minutes * 60, 4) if cost is not None else None,
            "usd_per_hour_batch": (round(cost_usd(run["model"], run["usage"], batch=True) / minutes * 60, 4)
                                   if run["usage"] else None),
        })
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"\n{len(chunks)} chunks, {minutes} broadcast minutes\n")
    print(table.to_string(index=False))

    # Review sheet: unit by unit, reference next to every candidate, disagreements flagged.
    review = []
    for cid, c in list(chunks.items())[:args.review_chunks]:
        for i, u in enumerate(c["units"]):
            row = {"chunk": f"{c['channel_name']} {c['broadcast_date']}", "time": u["time"],
                   "unit": u["n"], "text": clean_text(u["text"])}
            ru = ref["results"][cid]["units"][i]
            row["reference"] = f"{ru['speaker']} [{ru['content']}]" if ru else ""
            for run in runs:
                cu = (run["results"].get(cid) or {"units": [None] * len(c["units"])})["units"][i]
                row[run["name"]] = f"{cu['speaker']} [{cu['content']}]" if cu else ""
                row[run["name"] + "_differs"] = bool(cu and ru and not (
                    cu["speaker"] == ru["speaker"] or _same_person(cu["speaker"], ru["speaker"])))
            review.append(row)
    path = os.path.join(OUT, "review.xlsx")
    with pd.ExcelWriter(path) as w:
        table.to_excel(w, sheet_name="scores", index=False)
        pd.DataFrame(review).to_excel(w, sheet_name="units", index=False)
    print(f"\nReview sheet ({args.review_chunks} chunks): {path}")


def cmd_show(args):
    """Print one sample chunk's prompt, to see exactly what the model gets."""
    sample = _load_sample()
    print(render_transcript(sample["chunks"][args.index]))


# --------------------------------------------------------------------------------------- #
def main():
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="build the fixed chunk sample from an export")
    s.add_argument("--csv", required=True)
    s.add_argument("--per_channel", type=int, default=3)
    s.add_argument("--seed", type=int, default=2026)
    s.set_defaults(fn=cmd_sample)

    sub.add_parser("models", help="list Gemini model ids").set_defaults(fn=cmd_models)

    r = sub.add_parser("run", help="run one model over the sample (realtime)")
    r.add_argument("--name", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--thinking", default="", help="MINIMAL/LOW/MEDIUM/HIGH, empty = default")
    r.add_argument("--temperature", type=float, default=None)
    r.add_argument("--concurrency", type=int, default=5)
    r.add_argument("--limit", type=int, default=0, help="only the first N chunks (smoke test)")
    r.add_argument("--max_minutes", type=int, default=0,
                   help="re-cut each sample chunk into chunks of at most N minutes "
                        "(scored against the same reference)")
    r.add_argument("--context_minutes", type=int, default=0,
                   help="lead-in per chunk, rebuilt from the export "
                        "(default: as sampled, SAMPLE_CONTEXT_MINUTES)")
    r.add_argument("--max_output", type=int, default=0,
                   help="output token cap incl. thinking (default WINDOW_MAX_OUTPUT_TOKENS)")
    r.add_argument("--retry_failed", action="store_true",
                   help="redo only the chunks of an existing run that did not succeed")
    r.set_defaults(fn=cmd_run)

    sub.add_parser("legacy_csv", help="write the sample minutes as a CSV for main.py") \
        .set_defaults(fn=cmd_legacy_csv)

    sc = sub.add_parser("score", help="compare runs with the reference")
    sc.add_argument("--reference", required=True)
    sc.add_argument("--candidates", nargs="+", default=[])
    sc.add_argument("--legacy_db", help="SQLite db of a legacy main.py run on eval_sample")
    sc.add_argument("--legacy_cost", type=float, help="TOTAL COST printed by that legacy run")
    sc.add_argument("--review_chunks", type=int, default=12)
    sc.set_defaults(fn=cmd_score)

    sh = sub.add_parser("show", help="print the prompt of sample chunk N")
    sh.add_argument("index", type=int)
    sh.set_defaults(fn=cmd_show)

    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
