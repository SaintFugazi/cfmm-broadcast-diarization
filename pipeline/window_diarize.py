"""Window engine: diarize a programme chunk (up to WINDOW_MAX_MINUTES) in ONE Gemini call.

Replaces the legacy relevance + segmentation + attribution calls. The model gets numbered
sentence units and returns a speaker roster plus unit ranges per turn (see
prompts/window_diarization_prompt.yaml); turn text is rebuilt verbatim from the units, so
output stays small whatever the transcript length.

Two ways to run:
  realtime  concurrent calls with the shared retry/rate-limit strategy (tests, small files)
  batch     one Gemini Batch API job for every chunk (half price; for monthly files)

Chunks the safety filter blocks are retried one group at a time, so a block costs at most one
5-minute group; a group that is still blocked gets a single UNKNOWN turn flagged
BLOCKED_WINDOW. Truncated responses are retried in halves.
"""

import asyncio
import json
import os


from config.constants import (
    BlockStatus,
    CONTENT_LABELS,
    GEMINI_RPM_LIMIT,
    RowStatus,
    WINDOW_BACKOFF_BASE,
    WINDOW_BACKOFF_CAP,
    WINDOW_CONCURRENCY,
    WINDOW_MAX_OUTPUT_TOKENS,
    WINDOW_MAX_RETRIES,
    WINDOW_TEMPERATURE,
    WINDOW_THINKING_LEVEL,
)
from pipeline.windowing import build_chunks, is_blank, make_chunk, render_transcript, \
    turns_to_dialogues, validate_turns
from utils.gemini_calls import add_usage, clear_batch, cost_usd, rest_request, run_batch, \
    sdk_config, sdk_usage
from utils.gemini_client import make_client
from utils.logger import get_logger
from utils.progress import gather_with_progress
from utils.prompt_loader import load_prompt
from utils.rate_limit import (AsyncRateLimiter, MaxTokensError, SafetyBlockedError,
                              async_call_with_retry, close_async_client, validate_response)

logger = get_logger(__name__)

PROMPT_PATH = "prompts/window_diarization_prompt.yaml"

# Batch mode: chunks stored per transaction. One commit per chunk took half an hour for a
# month; one commit for everything would lose it all if the run stopped near the end.
PERSIST_EVERY = 500

# REST-style schema (works for the SDK via types.Schema.model_validate and for batch JSONL).
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "speakers": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "INTEGER"},
                    "name": {"type": "STRING"},
                    "role": {"type": "STRING", "nullable": True},
                    "speaker_type": {"type": "STRING",
                                     "enum": ["live", "clip", "voiceover", "crowd", "unison"]},
                },
                "required": ["id", "name", "speaker_type"],
            },
        },
        "turns": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "start": {"type": "INTEGER"},
                    "end": {"type": "INTEGER"},
                    "speaker_id": {"type": "INTEGER"},
                    "confidence": {"type": "NUMBER"},
                    "content": {"type": "STRING", "enum": CONTENT_LABELS},
                },
                "required": ["start", "end", "speaker_id", "confidence", "content"],
            },
        },
    },
    "required": ["speakers", "turns"],
}


class ModelSettings:
    """Which model and generation settings a run uses (the bake-off varies these)."""

    def __init__(self, model=None, thinking_level=None, temperature=WINDOW_TEMPERATURE,
                 max_output_tokens=WINDOW_MAX_OUTPUT_TOKENS):
        self.model = model or os.getenv("GEMINI_MODEL")
        level = os.getenv("GEMINI_THINKING_LEVEL", WINDOW_THINKING_LEVEL) \
            if thinking_level is None else thinking_level
        self.thinking_level = (level or "").strip().upper()
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

    def label(self) -> str:
        return f"{self.model}" + (f" (thinking {self.thinking_level})" if self.thinking_level else "")


def load_window_prompt() -> tuple:
    prompt = load_prompt(PROMPT_PATH)
    return prompt["system_prompt"], prompt["user_prompt"]


def interpret(chunk: dict, text: str) -> tuple:
    """Model JSON -> (validated turns, number of repairs). Raises ValueError on bad output."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(f"invalid JSON: {e}") from e
    return validate_turns(data, len(chunk["units"]))


def split_chunk(chunk: dict, parts: int) -> list:
    """Split a chunk's groups into `parts` smaller chunks; each keeps the text before it as
    context (the chunk's own context for the first)."""
    groups = chunk["groups"]
    size = max(1, -(-len(groups) // parts))
    out = []
    for i in range(0, len(groups), size):
        sub = make_chunk(groups[i:i + size], groups[max(0, i - 1):i])
        if i == 0:
            sub["context"] = chunk["context"]
        out.append(sub)
    return out


async def call_chunk(client, settings: ModelSettings, system_prompt: str, user_template: str,
                     chunk: dict, limiter) -> tuple:
    """One realtime call for one chunk -> (text, usage). Raises SafetyBlockedError /
    MaxTokensError (not retried) or the last transient error."""
    config = sdk_config(system_prompt, RESPONSE_SCHEMA, thinking_level=settings.thinking_level,
                        temperature=settings.temperature,
                        max_output_tokens=settings.max_output_tokens)
    user_text = user_template.format(transcript=render_transcript(chunk))

    async def make_call():
        resp = await client.aio.models.generate_content(
            model=settings.model, contents=user_text, config=config)
        usage = sdk_usage(resp)
        try:
            return validate_response(resp), usage
        except (SafetyBlockedError, MaxTokensError) as e:
            e.usage = usage                  # blocked calls can still bill input tokens
            raise

    return await async_call_with_retry(
        make_call, limiter=limiter, logger=logger,
        backoff_base=WINDOW_BACKOFF_BASE, backoff_cap=WINDOW_BACKOFF_CAP,
        transient_max_retries=WINDOW_MAX_RETRIES)


class WindowDiarizationAgent:
    """Diarize every pending group (status PUNCTUATED or FAILED_A) chunk by chunk."""

    def __init__(self, db_manager, batch: bool = False, settings: ModelSettings = None,
                 state_path: str = None):
        self.db = db_manager
        self.batch = batch
        self.settings = settings or ModelSettings()
        self.state_path = state_path or f"{db_manager.db_path}.batch.json"
        self.client = make_client()
        self.system_prompt, self.user_template = load_window_prompt()

        self.usage = {}           # realtime usage (full price)
        self.batch_usage = {}     # batch usage (discounted)
        self.chunks_done = 0
        self.chunks_failed = 0
        self.groups_empty = 0
        self.groups_blocked = 0
        self.repairs = 0
        self.turns_total = 0

    # Orchestrator cost hooks: thinking tokens are billed as output.
    @property
    def total_input_tokens(self):
        return self.usage.get("input", 0) + self.batch_usage.get("input", 0)

    @property
    def total_output_tokens(self):
        return sum(u.get("output", 0) + u.get("thinking", 0) for u in (self.usage, self.batch_usage))

    def cost(self) -> float:
        return (cost_usd(self.settings.model, self.usage)
                + cost_usd(self.settings.model, self.batch_usage, batch=True))

    # ------------------------------------------------------------------ #
    def diarize(self) -> None:
        groups = self.db.get_groups_for_windows()
        waiting = [g for g in groups if g["status"] in (RowStatus.PUNCTUATED, RowStatus.FAILED_A)]
        # Groups with no text have nothing to diarize: the model can only answer with no
        # turns, which used to count as a failure and be sent again on every rerun.
        empty = [g["group_id"] for g in waiting if is_blank(g.get("plain_text"))]
        if empty:
            self.db.set_status_many(empty, RowStatus.EMPTY)
            self.groups_empty = len(empty)
            logger.info(f"{len(empty)} group(s) have no text: marked {RowStatus.EMPTY}, not sent")
        pending = [g["group_id"] for g in waiting if g["group_id"] not in set(empty)]
        if not pending:
            logger.info("No groups waiting for window diarization. Skipping.")
            return
        chunks = build_chunks(groups, pending_ids=pending)
        units = sum(len(c["units"]) for c in chunks)
        logger.info(f"Window diarization: {len(pending)} group(s) in {len(chunks)} chunk(s), "
                    f"{units:,} units, model {self.settings.label()}, "
                    f"{'batch' if self.batch else 'realtime'} mode")

        leftovers = self._run_batch(chunks) if self.batch else chunks
        if leftovers:
            asyncio.run(self._run_realtime(leftovers))
        self._log_summary(len(chunks))

    # ------------------------------------------------------------------ #
    # Batch mode
    # ------------------------------------------------------------------ #
    def _run_batch(self, chunks: list) -> list:
        """Submit every chunk as one batch job; return the chunks that still need a realtime
        call (blocked, truncated or failed)."""
        requests = [(c["chunk_id"], rest_request(
            self.system_prompt, self.user_template.format(transcript=render_transcript(c)),
            RESPONSE_SCHEMA, thinking_level=self.settings.thinking_level,
            temperature=self.settings.temperature,
            max_output_tokens=self.settings.max_output_tokens)) for c in chunks]
        results = run_batch(self.client, self.settings.model, requests, self.state_path, logger)
        if not results:
            # The job failed, expired or was cancelled (run_batch logged why). Sending every
            # chunk to realtime instead would quietly double the bill, so stop here.
            raise RuntimeError(
                "The batch job returned no results. Run the same command again to submit a "
                "new job, or drop --batch to pay the realtime price.")

        retry, ready = [], []

        def store():
            self.db.replace_dialogues_many(ready, status=RowStatus.ATTRIBUTED, block_status=None)
            ready.clear()

        for c in chunks:
            status, payload, usage = results.get(c["chunk_id"], ("error", "missing", {}))
            add_usage(self.batch_usage, usage)
            if status == "ok":
                try:
                    turns, repairs = interpret(c, payload)
                    ready.append((self._group_ids(c), turns_to_dialogues(c, turns)))
                    self._count_done(c, turns, repairs)
                    if len(ready) >= PERSIST_EVERY:
                        store()
                    continue
                except ValueError as e:
                    logger.warning(f"chunk {c['chunk_id']}: {e}; retrying in realtime")
            elif status == "blocked" and len(c["groups"]) > 1:
                retry.extend(split_chunk(c, len(c["groups"])))
                continue
            retry.append(c)
        store()
        # Only now is every result in the database. Until here the downloaded results stay
        # on disk, and a rerun reads them again for the chunks still waiting.
        clear_batch(self.state_path)
        if retry:
            logger.info(f"{len(retry)} chunk(s) go to realtime after the batch job")
        return retry

    # ------------------------------------------------------------------ #
    # Realtime mode
    # ------------------------------------------------------------------ #
    async def _run_realtime(self, chunks: list) -> None:
        self._limiter = AsyncRateLimiter(GEMINI_RPM_LIMIT)
        self._semaphore = asyncio.Semaphore(WINDOW_CONCURRENCY)
        tasks = [asyncio.create_task(self._process(c)) for c in chunks]
        try:
            await gather_with_progress(tasks, desc="Chunks", unit="chunk")
        finally:
            await close_async_client(self.client, logger)

    async def _process(self, chunk: dict) -> None:
        async with self._semaphore:
            try:
                text, usage = await call_chunk(self.client, self.settings, self.system_prompt,
                                               self.user_template, chunk, self._limiter)
                add_usage(self.usage, usage)
                self._persist(chunk, *interpret(chunk, text))
                return
            except SafetyBlockedError as e:
                add_usage(self.usage, getattr(e, "usage", {}))
                if len(chunk["groups"]) == 1:
                    self._persist_blocked(chunk, e)
                    return
                logger.info(f"chunk {chunk['chunk_id']} blocked ({e}); retrying group by group")
                subs = split_chunk(chunk, len(chunk["groups"]))
            except MaxTokensError as e:
                add_usage(self.usage, getattr(e, "usage", {}))
                if len(chunk["groups"]) == 1:
                    self._fail(chunk, e)
                    return
                subs = split_chunk(chunk, 2)
            except Exception as e:  # transient errors exhausted, or unusable JSON
                self._fail(chunk, e)
                return
        # Outside the semaphore, so the sub-chunks can take its slots.
        await asyncio.gather(*(self._process(s) for s in subs))

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _group_ids(self, chunk):
        return [g["group_id"] for g in chunk["groups"]]

    def _persist(self, chunk: dict, turns: list, repairs: int) -> None:
        rows = turns_to_dialogues(chunk, turns)
        self.db.replace_dialogues(self._group_ids(chunk), rows, status=RowStatus.ATTRIBUTED,
                                  block_status=None)
        self._count_done(chunk, turns, repairs)

    def _count_done(self, chunk: dict, turns: list, repairs: int) -> None:
        self.chunks_done += 1
        self.repairs += repairs
        self.turns_total += len(turns)
        if repairs:
            logger.debug(f"chunk {chunk['chunk_id']}: {repairs} range repair(s)")

    def _persist_blocked(self, chunk: dict, exc: Exception) -> None:
        rows = []
        for g in chunk["groups"]:
            text = " ".join(u["text"] for u in chunk["units"] if u["group_id"] == g["group_id"])
            turns = [{"start": 1, "end": 1, "speaker": "UNKNOWN", "role": None,
                      "speaker_type": None, "confidence": 0.0, "content": None}]
            one = {"units": [{"n": 1, "text": text, "group_id": g["group_id"],
                              "time": g["broadcast_time"]}], "groups": [g]}
            for row in turns_to_dialogues(one, turns):
                rows.append(dict(row, block_status=BlockStatus.WINDOW))
        self.db.replace_dialogues(self._group_ids(chunk), rows, status=RowStatus.ATTRIBUTED,
                                  block_status=BlockStatus.WINDOW)
        self.groups_blocked += len(chunk["groups"])
        logger.warning(f"Safety-blocked: {chunk['channel_name']} {chunk['broadcast_date']} "
                       f"{chunk['groups'][0]['broadcast_time']}; wrote one UNKNOWN turn ({exc})")

    def _fail(self, chunk: dict, exc: Exception) -> None:
        self.db.set_status_many(self._group_ids(chunk), RowStatus.FAILED_A)
        self.chunks_failed += 1
        logger.warning(f"Failed chunk {chunk['chunk_id']} ({len(chunk['groups'])} group(s)): {exc}")

    def _log_summary(self, n_chunks: int) -> None:
        logger.info("=" * 60)
        logger.info(f"WINDOW DIARIZATION - {self.settings.label()}")
        logger.info("=" * 60)
        logger.info(f"Chunks planned:        {n_chunks}")
        logger.info(f"  diarized:            {self.chunks_done}")
        logger.info(f"  failed:              {self.chunks_failed} (rerun to retry)")
        logger.info(f"Groups safety-blocked: {self.groups_blocked} (UNKNOWN turn)")
        logger.info(f"Groups with no text:   {self.groups_empty} (skipped)")
        logger.info(f"Range repairs:         {self.repairs}")
        logger.info(f"Speaker turns:         {self.turns_total}")
        for label, usage in (("realtime", self.usage), ("batch", self.batch_usage)):
            if usage:
                logger.info(f"{label} tokens: in {usage.get('input', 0):,} | out "
                            f"{usage.get('output', 0):,} | thinking {usage.get('thinking', 0):,}")
        logger.info(f"COST (est.):           ${self.cost():.4f}")
        logger.info("=" * 60)
