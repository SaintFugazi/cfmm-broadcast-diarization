"""Discussion finder: pick out the discussions that concern Muslims or Islam.

Runs after export, on the SQLite results file. For each selected programme:

  step 1  one call reads the whole programme and returns where each discussion STARTS (a turn
          number). Each discussion runs to the turn before the next one starts, so every turn
          is in exactly one segment by construction.
  step 2  one call per discussion decides how it relates to Muslims and Islam (direct,
          passing, reference or none) under config/discussion_definitions.md, with verbatim
          evidence. Filler (adverts, trails...) is classified only when it has a keyword hit.

Two checks then run in code, not in the model:
  - the naming test: "direct" and "passing" need Muslims or Islam named in an evidence quote.
    A "passing" verdict that fails it is demoted to "none", unless it rests on a stand-in for
    the group ("passing by proxy"), which counts and is flagged (client ruling 2026-12-22);
  - every "reference" and every "passing by proxy" is flagged for a person to review.

By default only programmes with a keyword match are processed (user decision 2026-12-22).
Model answers are cached per programme and per discussion under
<data folder>/cache/discussions/<file>/, each tagged with a hash of the definitions section
it used: editing a section redoes only the step that depends on it, and an interrupted run
picks up where it stopped. The results file gets a `discussions` table; a review workbook
<file>_discussions.xlsx is written next to it.
"""

import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
from datetime import datetime, timezone

from config.constants import (
    DISCUSSIONS_CLASSIFY_MAX_OUTPUT_TOKENS,
    DISCUSSIONS_CONCURRENCY,
    DISCUSSIONS_MAX_RETRIES,
    DISCUSSIONS_RESEGMENT_MINUTES,
    DISCUSSIONS_REQUEST_TIMEOUT,
    DISCUSSIONS_SCOPE,
    DISCUSSIONS_SEGMENT_MAX_OUTPUT_TOKENS,
    DISCUSSIONS_THINKING_LEVEL,
    GEMINI_RPM_LIMIT,
)
from config.paths import DATA_DIR, REPO_ROOT
from utils.gemini_calls import (add_usage, clear_batch, cost_usd, rest_request, run_batch,
                                sdk_config, sdk_usage)
from utils.gemini_client import make_client
from utils.keywords import load_matcher
from utils.logger import get_logger
from utils.progress import gather_with_progress
from utils.rate_limit import (AsyncRateLimiter, MaxTokensError, SafetyBlockedError,
                              close_async_client, is_rate_limit, validate_response)

logger = get_logger(__name__)

DEFINITIONS_PATH = os.path.join(REPO_ROOT, "config", "discussion_definitions.md")
SCOPES = ("keywords", "all")
RELATIONS = ["direct", "passing", "reference", "none"]
ADJACENT = ["none", "middle_east_conflict", "terrorism_extremism", "immigration_asylum",
            "grooming_gangs", "religion_general", "race_ethnicity", "free_speech_blasphemy",
            "other"]
WPM = 160   # speaking rate used to estimate minutes from words

# Names the naming test accepts on top of the keyword list: Islamist groups, which the
# definitions count as naming, and which the keyword list does not carry.
NAMING_EXTRA = re.compile(r"\b(hamas|hezbollah|hizbollah|taliban|isis|isil|daesh|islamophobes?)\b",
                          re.I)


def _obj(props: dict) -> dict:
    return {"type": "OBJECT", "properties": props, "required": list(props),
            "propertyOrdering": list(props)}


# Upper-case types: the Batch API takes these as REST JSON, and the SDK accepts them too.
SEGMENT_SCHEMA = _obj({"discussions": {"type": "ARRAY", "items": _obj({
    "start_turn": {"type": "INTEGER"},
    "kind": {"type": "STRING", "enum": ["discussion", "headlines", "filler"]},
    "title": {"type": "STRING"},
    "trigger": {"type": "STRING"},
    "continues": {"type": "INTEGER"},
})}})

CLASSIFY_SCHEMA = _obj({
    "reasoning": {"type": "STRING"},
    "evidence": {"type": "ARRAY", "items": _obj({"turn": {"type": "INTEGER"},
                                                 "quote": {"type": "STRING"}})},
    "relation": {"type": "STRING", "enum": RELATIONS},
    "via_proxy": {"type": "BOOLEAN"},
    "stands_in_for": {"type": "STRING"},
    "adjacent_topic": {"type": "STRING", "enum": ADJACENT},
    "confidence": {"type": "NUMBER"},
})

TABLE = """
DROP TABLE IF EXISTS discussions;
CREATE TABLE discussions (
    discussion_id   TEXT PRIMARY KEY,     -- "<window_id> #<seg_index>"
    window_id       TEXT NOT NULL REFERENCES windows(window_id),
    seg_index       INTEGER NOT NULL,     -- order within the programme, from 0
    kind            TEXT,                 -- discussion, headlines or filler
    start_turn      INTEGER,              -- turns.turn_index of the first turn
    end_turn        INTEGER,              -- ... and of the last (inclusive)
    start_time      TEXT,                 -- broadcast_time of the first turn's 5-minute group
    words           INTEGER,
    est_minutes     REAL,                 -- words / 160
    title           TEXT,
    trigger         TEXT,                 -- what raised the topic here
    continues       INTEGER,              -- seg_index of the discussion this one returns to
    relation        TEXT,                 -- direct, passing, reference, none (after the checks)
    model_relation  TEXT,                 -- the model's own answer
    via_proxy       INTEGER,
    stands_in_for   TEXT,
    adjacent_topic  TEXT,
    confidence      REAL,
    review_flag     TEXT,                 -- "reference" or "passing by proxy": check by hand
    naming_test     TEXT,                 -- ok, proxy or FAIL
    quotes_verified INTEGER,              -- every evidence quote found in its turn's text
    evidence        TEXT,                 -- JSON [{"turn": n, "quote": "..."}]
    reasoning       TEXT,
    keyword_hits    INTEGER,
    keyword_terms   TEXT
);
CREATE INDEX discussions_window   ON discussions (window_id, seg_index);
CREATE INDEX discussions_relation ON discussions (relation);
"""


# --------------------------------------------------------------------------- #
# Definitions and prompts
# --------------------------------------------------------------------------- #
def definition_sections(text: str = None) -> dict:
    """definitions file split on '## ' headings -> {heading number: text}."""
    if text is None:
        with open(DEFINITIONS_PATH, encoding="utf-8") as f:
            text = f.read()
    parts = re.split(r"^## ", text, flags=re.M)
    return {p.split(".", 1)[0].strip(): "## " + p for p in parts[1:] if p[:1].isdigit()}


def segment_prompt(sections: dict) -> str:
    return f"""You split one UK broadcast programme into its discussions.

{sections["1"]}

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


def classify_prompt(sections: dict) -> str:
    return f"""You decide how one discussion from a UK broadcast relates to Muslims and Islam.

{sections["2"]}

{sections["3"]}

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


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Transcript helpers
# --------------------------------------------------------------------------- #
def slug(window_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", window_id).strip("_")


def load_turns(conn, window_id: str) -> list:
    rows = conn.execute("""SELECT turn_index, broadcast_time, speaker, content, text,
                                  keyword_hits, keyword_terms
                           FROM turns WHERE window_id = ? ORDER BY turn_index""", (window_id,))
    return [dict(zip(("i", "time", "speaker", "content", "text", "kw", "kw_terms"), r))
            for r in rows]


def render(turns: list, offset: int = 0) -> str:
    return "\n".join(f"[T{offset + n}] {(t['time'] or '')[:5]} {t['speaker'] or 'Unknown'} "
                     f"({t['content'] or '?'}): {t['text'] or ''}" for n, t in enumerate(turns))


def segments_from(raw: list, n_turns: int) -> tuple:
    """Model starts -> ([(start, end, item)], problems). Starts must strictly increase; the
    first segment always starts at T0. Each item gains `_pos`, its place in the model's list."""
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


def keyword_counts(turns: list) -> dict:
    """{term: count} over turns, from their stored keyword_terms ("Muslim (2), Islam")."""
    kw = {}
    for t in turns:
        for term in (t["kw_terms"] or "").split(", "):
            if term:
                m = re.match(r"(.+?) \((\d+)\)$", term)
                name, n = (m.group(1), int(m.group(2))) if m else (term, 1)
                kw[name] = kw.get(name, 0) + n
    return kw


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", (s or "").lower()).strip()


def judge(answer: dict, matcher) -> dict:
    """Apply the naming test and the review flags to one step-2 answer."""
    model_relation = answer.get("relation")
    evidence = answer.get("evidence") or []
    named = any((matcher is not None and matcher.count(e.get("quote") or ""))
                or NAMING_EXTRA.search(e.get("quote") or "") for e in evidence)
    proxy = bool(answer.get("via_proxy") and (answer.get("stands_in_for") or "").strip())
    relation = model_relation
    if model_relation == "passing" and not named and not proxy:
        relation = "none"
    if model_relation is None:
        naming = None
    elif model_relation == "passing" and not named and proxy:
        naming = "proxy"
    elif model_relation in ("direct", "passing") and not named:
        naming = "FAIL"
    else:
        naming = "ok"
    flag = ("passing by proxy" if model_relation == "passing" and proxy and not named
            else "reference" if model_relation == "reference" else None)
    return {"relation": relation, "model_relation": model_relation, "naming_test": naming,
            "review_flag": flag, "via_proxy": proxy}


# --------------------------------------------------------------------------- #
# The finder
# --------------------------------------------------------------------------- #
class DiscussionFinder:
    def __init__(self, results_path: str, cache_dir: str, *, batch: bool = False,
                 scope: str = DISCUSSIONS_SCOPE, window_ids: list = None, model: str = None,
                 thinking_level: str = DISCUSSIONS_THINKING_LEVEL, client=None):
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        self.results_path = results_path
        self.cache_dir = cache_dir
        self.batch = batch
        self.scope = scope
        self.window_ids = window_ids        # explicit programme list (the eval pilot)
        self.model = model or os.getenv("DISCUSSIONS_MODEL") or os.getenv("GEMINI_MODEL")
        self.thinking_level = (thinking_level or "").upper()
        self._client = client
        sections = definition_sections()
        self.segment_system = segment_prompt(sections)
        self.classify_system = classify_prompt(sections)
        self.segment_sha = _sha(self.segment_system + self.model)
        self.classify_sha = _sha(self.classify_system + self.model)
        with open(DEFINITIONS_PATH, "rb") as f:
            self.definitions_sha = hashlib.sha256(f.read()).hexdigest()
        self.usage, self.batch_usage = {}, {}
        self.failed = []

    @staticmethod
    def default_cache_dir(results_name: str) -> str:
        return os.path.join(DATA_DIR, "cache", "discussions", results_name)

    @property
    def client(self):
        if self._client is None:
            self._client = make_client()
        return self._client

    # Orchestrator cost hooks: thinking tokens are billed as output.
    @property
    def total_input_tokens(self):
        return self.usage.get("input", 0) + self.batch_usage.get("input", 0)

    @property
    def total_output_tokens(self):
        return sum(u.get("output", 0) + u.get("thinking", 0) for u in (self.usage, self.batch_usage))

    def cost(self) -> float:
        return cost_usd(self.model, self.usage) + cost_usd(self.model, self.batch_usage, batch=True)

    # ------------------------------------------------------------------ #
    def _connect(self):
        if not os.path.exists(self.results_path):
            raise FileNotFoundError(f"No results file {self.results_path}: run the pipeline first")
        return sqlite3.connect(self.results_path)

    def selected(self, conn) -> list:
        if self.window_ids is not None:
            return list(self.window_ids)
        where = "WHERE coalesce(keyword_hits, 0) > 0" if self.scope == "keywords" else ""
        return [r[0] for r in conn.execute(
            f"SELECT window_id FROM windows {where} ORDER BY broadcast_date, start_time, channel_name")]

    def _path(self, *parts) -> str:
        return os.path.join(self.cache_dir, *parts)

    @staticmethod
    def _read(path: str):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return None

    @staticmethod
    def _write(path: str, data) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)

    def _step1(self, wid: str):
        rec = self._read(self._path("step1", f"{slug(wid)}.json"))
        return rec if rec and rec.get("segment_sha") == self.segment_sha else None

    def _step2(self, wid: str, k: int, start: int, end: int):
        rec = self._read(self._path("step2", slug(wid), f"{k:03d}.json"))
        if rec and rec.get("classify_sha") == self.classify_sha \
                and rec.get("start") == start and rec.get("end") == end:
            return rec
        return None

    # ------------------------------------------------------------------ #
    def run(self) -> dict:
        conn = self._connect()
        try:
            windows = self.selected(conn)
            turns = {w: load_turns(conn, w) for w in windows}
        finally:
            conn.close()
        windows = [w for w in windows if turns[w]]
        logger.info(f"Discussion finder: {len(windows)} programme(s) ({self.scope} scope), "
                    f"model {self.model} (thinking {self.thinking_level or 'default'}), "
                    f"{'batch' if self.batch else 'realtime'} mode")

        # Step 1: boundaries, one call per programme.
        todo = {slug(w): (w, f"PROGRAMME: {w}\n\nTRANSCRIPT:\n{render(turns[w])}")
                for w in windows if self._step1(w) is None}
        logger.info(f"Step 1 (boundaries): {len(todo)} programme(s) to segment, "
                    f"{len(windows) - len(todo)} cached")

        def store1(key, data, usage, batch):
            wid = todo[key][0]
            if not isinstance(data.get("discussions"), list) or not data["discussions"]:
                raise ValueError("no segments")
            self._write(self._path("step1", f"{key}.json"), {
                "window_id": wid, "model": self.model, "segment_sha": self.segment_sha,
                "batch": batch, "usage": usage, "cost_usd": cost_usd(self.model, usage, batch),
                "discussions": data["discussions"]})

        self._call_many("step1", {k: v[1] for k, v in todo.items()}, self.segment_system,
                        SEGMENT_SCHEMA, DISCUSSIONS_SEGMENT_MAX_OUTPUT_TOKENS, store1)
        self._resegment(windows, turns)

        # Step 2: one call per discussion (and per filler segment with a keyword hit).
        jobs = {}
        for w in windows:
            s1 = self._step1(w)
            if s1 is None:
                continue
            segs, _ = segments_from(s1["discussions"], len(turns[w]))
            titles = [s[2].get("title", "") for s in segs]
            by_pos = {s[2]["_pos"]: s[2].get("title") for s in segs}
            for k, (start, end, item) in enumerate(segs):
                part = turns[w][start:end + 1]
                if item.get("kind") == "filler" and not any(t["kw"] for t in part):
                    continue
                if self._step2(w, k, start, end) is not None:
                    continue
                kw = keyword_counts(part)
                cont = item.get("continues", -1)
                earlier = by_pos.get(cont) if isinstance(cont, int) and cont >= 0 else None
                user = (f"PROGRAMME: {w}\n"
                        f"DISCUSSION TITLE: {item.get('title')}\n"
                        f"WHAT STARTED IT: {item.get('trigger')}\n"
                        f"CONTINUES AN EARLIER DISCUSSION: {earlier or 'no'}\n"
                        f"SEGMENT BEFORE: {titles[k - 1] if k else '(start of programme)'}\n"
                        f"SEGMENT AFTER: {titles[k + 1] if k + 1 < len(titles) else '(end of programme)'}\n"
                        f"KEYWORD HITS (automatic word match): "
                        f"{', '.join(f'{a} ({b})' for a, b in kw.items()) or 'none'}\n\n"
                        f"TRANSCRIPT:\n{render(part, start)}")
                jobs[f"{slug(w)}__{k:03d}"] = (w, k, start, end, kw, user)
        logger.info(f"Step 2 (classification): {len(jobs)} discussion(s) to classify")

        def store2(key, data, usage, batch):
            w, k, start, end, kw, _ = jobs[key]
            if data.get("relation") not in RELATIONS:
                raise ValueError(f"bad relation {data.get('relation')!r}")
            self._write(self._path("step2", slug(w), f"{k:03d}.json"), {
                "window_id": w, "index": k, "start": start, "end": end, "model": self.model,
                "classify_sha": self.classify_sha, "batch": batch, "usage": usage,
                "cost_usd": cost_usd(self.model, usage, batch), "keywords": kw, **data})

        self._call_many("step2", {k: v[5] for k, v in jobs.items()}, self.classify_system,
                        CLASSIFY_SCHEMA, DISCUSSIONS_CLASSIFY_MAX_OUTPUT_TOKENS, store2)

        if self.failed:
            logger.warning(f"{len(self.failed)} call(s) failed and were skipped; rerun the same "
                           f"command to retry them: {', '.join(self.failed[:5])}"
                           f"{' ...' if len(self.failed) > 5 else ''}")
        logger.info(f"Discussion finder cost this run: ${self.cost():.4f}")
        return {"programmes": len(windows), "segmented": len(todo), "classified": len(jobs),
                "failed": len(self.failed), "cost_usd": self.cost()}

    # ------------------------------------------------------------------ #
    def _resegment(self, windows: list, turns: dict) -> None:
        """Split again, on its own, any segment longer than DISCUSSIONS_RESEGMENT_MINUTES.
        On a very long programme the model can stop splitting partway and return the rest
        as one segment; reading just that stretch gives it a fresh start. The new segments
        replace the long one in the programme's step-1 record (at most 3 rounds, and never
        the same stretch twice)."""
        for rnd in range(3):
            todo = {}
            for w in windows:
                s1 = self._step1(w)
                if s1 is None:
                    continue
                segs, _ = segments_from(s1["discussions"], len(turns[w]))
                for start, end, item in segs:
                    part = turns[w][start:end + 1]
                    words = sum(len((t["text"] or "").split()) for t in part)
                    if (words / WPM > DISCUSSIONS_RESEGMENT_MINUTES and end > start
                            and start not in s1.get("resegmented", [])):
                        todo[f"{slug(w)}__T{start}"] = (w, start, end, item["_pos"], (
                            f"PROGRAMME: {w}\n"
                            f"THIS IS ONE PART OF THE PROGRAMME, turns T{start} to T{end}. Your "
                            f"first segment starts at T{start}, not T0; number every start_turn "
                            f"as shown.\n\nTRANSCRIPT:\n{render(part, start)}"))
                        break       # one per programme per round: positions shift after a splice
            if not todo:
                return
            logger.info(f"Step 1 (boundaries), round {rnd + 2}: splitting {len(todo)} "
                        f"segment(s) over {DISCUSSIONS_RESEGMENT_MINUTES} minutes again")

            def store(key, data, usage, batch, todo=todo):
                w, start, end, pos, _ = todo[key]
                new = [dict(d, continues=-1) for d in data.get("discussions") or []
                       if isinstance(d.get("start_turn"), int) and start <= d["start_turn"] <= end]
                if not new:
                    raise ValueError("no segments in range")
                new.sort(key=lambda d: d["start_turn"])
                new[0]["start_turn"] = start
                rec = self._step1(w)
                rec["discussions"] = rec["discussions"][:pos] + new + rec["discussions"][pos + 1:]
                rec["resegmented"] = rec.get("resegmented", []) + [start]
                add_usage(rec.setdefault("usage", {}), usage)
                rec["cost_usd"] = (rec.get("cost_usd") or 0) + cost_usd(self.model, usage, batch)
                self._write(self._path("step1", f"{slug(w)}.json"), rec)

            self._call_many(f"step1-split{rnd + 2}", {k: v[4] for k, v in todo.items()},
                            self.segment_system, SEGMENT_SCHEMA,
                            DISCUSSIONS_SEGMENT_MAX_OUTPUT_TOKENS, store)

    # ------------------------------------------------------------------ #
    def _call_many(self, name: str, items: dict, system: str, schema: dict, max_out: int,
                   store) -> None:
        """Send every {key: user_text}; store(key, parsed, usage, batch) each good answer.
        Batch mode sends one job, then retries what came back unusable in realtime."""
        if not items:
            return
        pending = dict(items)
        if self.batch:
            state = self._path(f"{name}.batch.json")
            os.makedirs(self.cache_dir, exist_ok=True)
            requests = [(k, rest_request(system, text, schema, thinking_level=self.thinking_level,
                                         max_output_tokens=max_out)) for k, text in items.items()]
            results = run_batch(self.client, self.model, requests, state, logger,
                                display_name=f"cfmm-discussions-{name}")
            if not results:
                raise RuntimeError("The batch job returned no results. Run the same command "
                                   "again to submit a new job, or drop --batch.")
            for key in list(pending):
                status, payload, usage = results.get(key, ("error", "missing", {}))
                add_usage(self.batch_usage, usage)
                if status != "ok":
                    continue
                try:
                    store(key, json.loads(payload), usage, True)
                    del pending[key]
                except (ValueError, TypeError, AttributeError) as e:
                    logger.info(f"{name} {key}: unusable batch answer ({e}); retrying in realtime")
            clear_batch(state)       # every good answer is now cached on disk
            if pending:
                logger.info(f"{name}: {len(pending)} call(s) go to realtime after the batch job")
        if pending:
            asyncio.run(self._realtime(name, pending, system, schema, max_out, store))

    async def _realtime(self, name, items, system, schema, max_out, store) -> None:
        config = sdk_config(system, schema, thinking_level=self.thinking_level,
                            max_output_tokens=max_out)
        limiter = AsyncRateLimiter(GEMINI_RPM_LIMIT)
        sem = asyncio.Semaphore(DISCUSSIONS_CONCURRENCY)

        async def one(key, text):
            async with sem:
                last = None
                for attempt in range(DISCUSSIONS_MAX_RETRIES):
                    await limiter.acquire()
                    usage = {}
                    try:
                        resp = await asyncio.wait_for(self.client.aio.models.generate_content(
                            model=self.model, contents=text, config=config),
                            timeout=DISCUSSIONS_REQUEST_TIMEOUT)
                        usage = sdk_usage(resp)
                        add_usage(self.usage, usage)
                        store(key, json.loads(validate_response(resp)), usage, False)
                        return
                    except (SafetyBlockedError, MaxTokensError) as e:
                        last = e                    # usage was already counted above
                        break                       # the same request would fail the same way
                    except Exception as e:  # noqa: BLE001 - transient, rate limit or bad answer
                        last = e
                        wait = 60 if is_rate_limit(e) else min(60, 5 * 2 ** attempt)
                        await asyncio.sleep(wait + random.uniform(0, 3))
                logger.warning(f"{name} {key}: failed ({type(last).__name__}: {str(last)[:160]})")
                self.failed.append(key)

        try:
            await gather_with_progress([asyncio.create_task(one(k, t)) for k, t in items.items()],
                                       desc=f"Discussions {name}", unit="call")
        finally:
            await close_async_client(self.client, logger)

    # ------------------------------------------------------------------ #
    # Results
    # ------------------------------------------------------------------ #
    def rows(self, conn) -> tuple:
        """Every cached programme in this results file -> (segment rows, programme rows)."""
        matcher = load_matcher()
        known = {r[0] for r in conn.execute("SELECT window_id FROM windows")}
        step1_dir = self._path("step1")
        seg_rows, prog_rows = [], []
        files = sorted(os.listdir(step1_dir)) if os.path.isdir(step1_dir) else []
        for name in files:
            s1 = self._read(os.path.join(step1_dir, name)) if name.endswith(".json") else None
            if not s1 or s1.get("window_id") not in known:
                continue
            w = s1["window_id"]
            turns = load_turns(conn, w)
            segs, problems = segments_from(s1["discussions"], len(turns))
            pos_to_k = {s[2]["_pos"]: k for k, s in enumerate(segs)}
            mine = []
            for k, (start, end, item) in enumerate(segs):
                part = turns[start:end + 1]
                words = sum(len((t["text"] or "").split()) for t in part)
                c = self._read(self._path("step2", slug(w), f"{k:03d}.json")) or {}
                if c and (c.get("start"), c.get("end")) != (start, end):
                    c = {}                  # cached for older boundaries
                ev = c.get("evidence") or []
                texts = {start + n: _norm(t["text"]) for n, t in enumerate(part)}
                verified = (all(_norm(e.get("quote")) and _norm(e.get("quote")) in
                                texts.get(e.get("turn"), "") for e in ev) if ev else None)
                j = judge(c, matcher) if c else {}
                cont = item.get("continues", -1)
                mine.append({
                    "discussion_id": f"{w} #{k}", "window_id": w, "seg_index": k,
                    "kind": item.get("kind"), "start_turn": start, "end_turn": end,
                    "start_time": (part[0]["time"] or "")[:5] if part else None,
                    "words": words, "est_minutes": round(words / WPM, 1),
                    "title": item.get("title"), "trigger": item.get("trigger"),
                    "continues": pos_to_k.get(cont) if isinstance(cont, int) and cont >= 0 else None,
                    "relation": j.get("relation"), "model_relation": j.get("model_relation"),
                    "via_proxy": int(j["via_proxy"]) if j else None,
                    "stands_in_for": (c.get("stands_in_for") or None) if c else None,
                    "adjacent_topic": c.get("adjacent_topic"), "confidence": c.get("confidence"),
                    "review_flag": j.get("review_flag"), "naming_test": j.get("naming_test"),
                    "quotes_verified": None if verified is None else int(verified),
                    "evidence": json.dumps(ev, ensure_ascii=False) if ev else None,
                    "reasoning": c.get("reasoning"),
                    "keyword_hits": sum(t["kw"] or 0 for t in part),
                    "keyword_terms": ", ".join(f"{a} ({b})" for a, b in keyword_counts(part).items()) or None,
                    "_cost": c.get("cost_usd") or 0,
                })
            seg_rows += mine
            disc = [r for r in mine if r["kind"] != "filler"]
            prog_rows.append({
                "window_id": w, "turns": len(turns), "segments": len(mine),
                "discussions": len(disc),
                "median_discussion_min": (sorted(r["est_minutes"] for r in disc)[len(disc) // 2]
                                          if disc else None),
                **{rel: sum(1 for r in mine if r["relation"] == rel) for rel in RELATIONS},
                "flagged": sum(1 for r in mine if r["review_flag"]),
                "not_classified": sum(1 for r in mine if r["kind"] != "filler" and not r["relation"]),
                "keyword_hits": sum(t["kw"] or 0 for t in turns),
                "related_without_keywords": sum(1 for r in mine if r["relation"] in RELATIONS[:3]
                                                and not r["keyword_hits"]),
                "boundary_problems": len(problems),
                "cost_usd": round((s1.get("cost_usd") or 0) + sum(r["_cost"] for r in mine), 4),
            })
        return seg_rows, prog_rows

    def write(self, xlsx_path: str = None, run: dict = None) -> dict:
        """Write the `discussions` table (and `run`, if given) into the results file, and the
        review workbook if xlsx_path is set. Uses the cache only; calls no model."""
        conn = self._connect()
        try:
            segs, progs = self.rows(conn)
            if not progs:
                return {"programmes": 0}
            cols = [c for c in segs[0] if not c.startswith("_")] if segs else []
            conn.executescript(TABLE)
            if segs:
                conn.executemany(f"INSERT INTO discussions ({', '.join(cols)}) VALUES "
                                 f"({', '.join('?' * len(cols))})", [[r[c] for c in cols] for r in segs])
            meta = {"discussions_model": self.model,
                    "discussions_definitions_sha256": self.definitions_sha,
                    "discussions_scope": self.scope if self.window_ids is None else "explicit",
                    "discussions_programmes": str(len(progs)),
                    "discussions_cost_usd": f"{sum(p['cost_usd'] for p in progs):.4f}",
                    "discussions_written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            conn.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(meta.items()))
            if run:
                keys = [k for k in run if k in RUN_COLUMNS]
                conn.execute(f"INSERT INTO runs ({', '.join(keys)}) VALUES "
                             f"({', '.join('?' * len(keys))})", [run[k] for k in keys])
            conn.commit()
        finally:
            conn.close()
        related = [r for r in segs if r["relation"] in RELATIONS[:3]]
        logger.info(f"Discussions: {len(segs)} segment(s) in {len(progs)} programme(s); "
                    f"{len(related)} related, {sum(1 for r in segs if r['review_flag'])} flagged "
                    f"for review -> {self.results_path}")
        if xlsx_path:
            self.write_workbook(xlsx_path, segs, progs)
        return {"programmes": len(progs), "segments": len(segs), "related": len(related)}

    def write_workbook(self, path: str, segs: list, progs: list) -> None:
        import pandas as pd

        conn = self._connect()
        try:
            texts = {}
            for r in segs:
                if r["window_id"] not in texts:
                    texts[r["window_id"]] = load_turns(conn, r["window_id"])
        finally:
            conn.close()
        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in segs])
        df["evidence"] = [("\n".join(f"T{e['turn']}: {e['quote']}" for e in json.loads(v)) if v else None)
                          for v in df["evidence"]]
        # Excel cells hold 32,767 characters; the results file keeps turn ranges, not text.
        df["transcript"] = [render(texts[r["window_id"]][r["start_turn"]:r["end_turn"] + 1],
                                   r["start_turn"])[:32000] for r in segs]
        related = df[df["relation"].isin(RELATIONS[:3])]
        tmp = path + ".tmp.xlsx"
        with pd.ExcelWriter(tmp) as xw:
            related.to_excel(xw, sheet_name="related", index=False)
            df[df["review_flag"].notna()].to_excel(xw, sheet_name="flagged", index=False)
            pd.DataFrame(progs).to_excel(xw, sheet_name="programmes", index=False)
            df.to_excel(xw, sheet_name="all_segments", index=False)
        os.replace(tmp, path)
        logger.info(f"Wrote the discussion review workbook {path}")


RUN_COLUMNS = ("finished_at", "engine", "model", "thinking_level", "batch", "chunk_minutes",
               "lead_in_minutes", "prompt_file", "prompt_sha256", "input_tokens", "output_tokens",
               "cost_usd", "note")
