import hashlib
import os
from datetime import datetime, timezone

import pandas as pd

from .group import GroupTranscript
from .punctuation import PunctuationRestoration
from .relevance import RelevanceAgent
from .segmentation import SegmentationAgent, IndexedSegmentationAgent
from .attribution import AttributionAgent
from .verify import VerificationAgent
from .count import TokenCounter
from .window_diarize import WindowDiarizationAgent, PROMPT_PATH as WINDOW_PROMPT_PATH
from .windowing import is_blank, needs_punctuation

from utils.db_manager import DatabaseManager
from utils.logger import get_logger
from utils.csv_loader import CSVLoader
from utils.gemini_calls import cost_usd
from pipeline.discussions import DiscussionFinder
from utils.keywords import KeywordMatcher, load_matcher
from utils.results_db import window_key, write_results_db
from config.paths import INPUT_DIR, OUTPUT_DIR
from config.constants import (
    RowStatus,
    COUNT_OVER,
    GROUP_MAX_MINUTES,
    VERIFICATION_CONFIDENCE_THRESHOLD,
    WINDOW_MAX_MINUTES,
    WINDOW_CONTEXT_MINUTES,
    DISCUSSIONS_SCOPE,
)

logger = get_logger(__name__)

STITCH_COMMIT_EVERY = 500   # boundary merges per transaction (see _stitch_boundaries)

STEPS = ["group", "relevance", "punctuation", "count", "segmentation", "attribution"]
ENGINES = ["legacy", "window"]

class DiarizationPipeline:
    """Main Diarization Orchestration"""

    def __init__(self, filename: str, limit: int = None, stop_after: str = None,
                 engine: str = "window", batch: bool = False, verify: bool = False,
                 xlsx: bool = True, discussions: bool = True,
                 discussions_scope: str = DISCUSSIONS_SCOPE):
        self.filename = filename
        self.limit = limit
        self.stop_after = stop_after
        self.engine = engine
        self.batch = batch        # window engine: use the Gemini Batch API (half price)
        self.verify = verify      # window engine: also run the low-confidence verifier
        self.xlsx = xlsx          # also write the Excel workbook next to the SQLite results
        self.discussions = discussions              # run the discussion finder after export
        self.discussions_scope = discussions_scope  # "keywords" (default) or "all"
        self.run_info = {"engine": engine, "model": os.getenv("GEMINI_MODEL")}
        self.file = os.path.join(INPUT_DIR, f"{self.filename}.csv")
        db_name = f"{self.filename}_limit_{limit}.db" if limit else f"{self.filename}.db"
        self.db_existed = os.path.exists(db_name)   # opening the manager creates the file
        self.db = DatabaseManager(db_name)

        # Cost tracking across all LLM stages
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.stage_costs = {}  # {stage_name: (in_tokens, out_tokens, cost_usd)}

    def _should_stop(self, step: str) -> bool:
        if self.stop_after and self.stop_after == step:
            logger.info(f"--test '{step}': stopping after this step.")
            return True
        return False

    def _accumulate_costs(self, stage_name: str, agent) -> None:
        """Extract token counts from an agent and accumulate into pipeline totals."""
        in_tokens = getattr(agent, 'total_input_tokens', 0)
        out_tokens = getattr(agent, 'total_output_tokens', 0)
        if hasattr(agent, "cost"):
            cost = agent.cost()       # agents that know their own pricing (batch discount)
        else:
            cost = cost_usd(os.getenv("GEMINI_MODEL"), {"input": in_tokens, "output": out_tokens})
        self.total_input_tokens += in_tokens
        self.total_output_tokens += out_tokens
        prev = self.stage_costs.get(stage_name, (0, 0, 0.0))
        self.stage_costs[stage_name] = (prev[0] + in_tokens, prev[1] + out_tokens, prev[2] + cost)

    def run(self):
        """Execute Diarization Pipeline"""
        if self.engine == "window":
            return self.run_window()

        try:
            logger.info("=" * 60)
            logger.info("DIARIZATION PIPELINE START")
            if self.stop_after:
                logger.info(f"TEST MODE: stopping after '{self.stop_after}'")
            logger.info("=" * 60)

            # Step 1: Ingest
            print("\n[STEP 1] Data Ingestion")
            raw_input = self._ingest_csv()

            # Step 2: Group
            print("\n[STEP 2] Grouping of Transcripts")
            self._group(raw_input)
            if self._should_stop("group"):
                return

            # Step 3: Relevance Filter (news vs. non-news) — runs on raw PENDING rows
            # so non-news content is dropped before punctuation is paid for.
            print("\n[STEP 3] Relevance Filtering")
            df = self.db.get_row_by_status(RowStatus.PENDING, "grouped")
            if len(df) > 0:
                logger.info("Filtering PENDING rows for relevance...")
                self._filter_relevance(df)
            else:
                logger.info("No PENDING rows detected from 'grouped' table. Proceeding to FAILED rows...")

            df_failed = self.db.get_row_by_status(RowStatus.FAILED_R, "grouped")
            if len(df_failed) > 0:
                logger.info("Filtering FAILED RELEVANCE rows...")
                self._filter_relevance(df_failed)
            else:
                logger.info("No FAILED RELEVANCE rows detected from 'grouped' table. Proceeding...")

            if self._should_stop("relevance"):
                return

            # Step 4: Punctuation — only RELEVANT rows, non-news already excluded
            print("\n[STEP 4] Punctuation Restoration")
            df = self.db.get_row_by_status(RowStatus.RELEVANT, "grouped")
            if len(df) > 0:
                logger.info("Punctuating RELEVANT rows...")
                self._punctuate(df)
            else:
                logger.info("No RELEVANT rows detected from 'grouped' table. Proceeding to FAILED rows...")

            df_failed = self.db.get_row_by_status(RowStatus.FAILED_P, "grouped")
            if len(df_failed) > 0:
                logger.info("Punctuating FAILED PUNCTUATION rows...")
                self._punctuate(df_failed)
            else:
                logger.info("No FAILED PUNCTUATION rows detected from 'grouped' table. Proceeding...")

            if self._should_stop("punctuation"):
                return

            # Step 5: Token Count
            print("\n[STEP 5] Transcript Size Classification")
            df = self.db.get_punctuated_uncounted()
            if len(df) > 0:
                logger.info(f"Counting tokens for {len(df)} uncounted PUNCTUATED rows...")
                self._count(df)
            else:
                logger.info("No uncounted PUNCTUATED rows detected from `grouped` table. Proceeding to FAILED rows...")

            df_failed = self.db.get_row_by_status(RowStatus.FAILED_C, "grouped")
            if len(df_failed) > 0:
                logger.info("Counting tokens for FAILED COUNT rows...")
                self._count(df_failed)
            else:
                logger.info("No FAILED COUNT rows detected from `grouped` table. Proceeding...")

            if self._should_stop("count"):
                return

            # Step 6: Segmentation (split each group at speaker changes; no attribution)
            print("\n[STEP 6] Segmentation")
            df = self.db.get_row_by_status(RowStatus.PUNCTUATED, "grouped")
            if len(df) > 0:
                logger.info("Segmenting PUNCTUATED rows...")
                self._segment(df)
            else:
                logger.info("No PUNCTUATED rows detected from `grouped` table. Proceeding to FAILED rows...")

            df_failed = self.db.get_row_by_status(RowStatus.FAILED_S, "grouped")
            if len(df_failed) > 0:
                logger.info("Segmenting FAILED SEGMENTATION rows...")
                self._segment(df_failed)
            else:
                logger.info("No FAILED SEGMENTATION rows detected from `grouped` table. Proceeding...")

            if self._should_stop("segmentation"):
                return

            # Step 7: Attribution (assign speaker/role, clean text, score confidence)
            print("\n[STEP 7] Speaker Attribution")
            df = self.db.get_row_by_status(RowStatus.SEGMENTED, "grouped")
            if len(df) > 0:
                logger.info("Attributing SEGMENTED rows...")
                self._attribute(df)
            else:
                logger.info("No SEGMENTED rows detected from `grouped` table. Proceeding to FAILED rows...")

            df_failed = self.db.get_row_by_status(RowStatus.FAILED_A, "grouped")
            if len(df_failed) > 0:
                logger.info("Attributing FAILED ATTRIBUTION rows...")
                self._attribute(df_failed)
            else:
                logger.info("No FAILED ATTRIBUTION rows detected from `grouped` table. Proceeding...")

            if self._should_stop("attribution"):
                return

            # Step 8: Verification
            print("\n[STEP 8] Verification/Correction")
            rows = self.db.get_low_confidence_dialogues(VERIFICATION_CONFIDENCE_THRESHOLD)
            if rows:
                logger.info(f"Verifying {len(rows)} low-confidence dialogue(s)...")
                self._verify(rows)
            else:
                logger.info("No low-confidence dialogues to verify. Skipping.")

            # Step 9: Boundary Stitching
            print("\n[STEP 9] Cross-Group Boundary Stitching")
            self._stitch_boundaries()

            # Step 10: Export
            print("\n[STEP 10] Exporting results")
            self._record_run()
            self._export()
            if self.discussions:
                self._find_discussions("[STEP 11]")

            # Pipeline cost summary
            self._log_pipeline_cost_summary()

        except Exception as e:
            logger.error(f"Diarization Pipeline failed: {e}", exc_info=True)
            raise

    def run_window(self):
        """Window engine: group -> punctuation only where missing -> one diarization call per
        programme chunk (speakers, turns, content labels) -> stitch -> export."""
        try:
            logger.info("=" * 60)
            logger.info(f"DIARIZATION PIPELINE START (window engine, "
                        f"{'batch' if self.batch else 'realtime'})")
            logger.info("=" * 60)

            print("\n[STEP 1] Data Ingestion")
            raw_input = self._ingest_csv()

            print("\n[STEP 2] Grouping of Transcripts")
            self._group(raw_input)
            if self._should_stop("group"):
                return

            print("\n[STEP 3] Punctuation (only groups that arrived unpunctuated)")
            self._punctuation_gate()
            if self._should_stop("punctuation"):
                return

            print("\n[STEP 4] Window Diarization")
            agent = WindowDiarizationAgent(self.db, batch=self.batch)
            self.run_info.update(model=agent.settings.model,
                                 thinking_level=agent.settings.thinking_level,
                                 batch=int(self.batch), chunk_minutes=WINDOW_MAX_MINUTES,
                                 lead_in_minutes=WINDOW_CONTEXT_MINUTES,
                                 prompt_file=WINDOW_PROMPT_PATH)
            agent.diarize()
            self._accumulate_costs("window_diarization", agent)
            if self._should_stop("attribution"):
                return

            if self.verify:
                print("\n[STEP 5] Verification/Correction")
                rows = self.db.get_low_confidence_dialogues(VERIFICATION_CONFIDENCE_THRESHOLD)
                if rows:
                    self._verify(rows)

            print("\n[STEP 6] Cross-Group Boundary Stitching")
            self._stitch_boundaries()

            print("\n[STEP 7] Exporting results")
            self._record_run()
            self._export()
            if self.discussions:
                self._find_discussions("[STEP 8]")
            self._log_pipeline_cost_summary()
        except Exception as e:
            logger.error(f"Diarization Pipeline failed: {e}", exc_info=True)
            raise

    def _punctuation_gate(self):
        """Mark groups that arrived punctuated as PUNCTUATED (no LLM) and groups with no
        text as EMPTY (nothing to diarize); send the rest, and earlier failures, to the
        punctuation agent.

        The local marks are written in one transaction each: one commit per group made a
        month (10,000 groups) take about ten minutes. Nothing is lost if the run stops
        before a commit: those groups are still PENDING and the gate runs again."""
        pending = self.db.get_row_by_status(RowStatus.PENDING, "grouped")
        to_punctuate, empty, already = [], [], []
        for row in pending:
            text = row.get("plain_text") or ""
            if is_blank(text):
                empty.append(row["group_id"])
            elif needs_punctuation(text):
                to_punctuate.append(row)
            else:
                already.append(row["group_id"])
        self.db.set_status_many(empty, RowStatus.EMPTY)
        self.db.mark_source_punctuated(already)
        to_punctuate += self.db.get_row_by_status(RowStatus.FAILED_P, "grouped")
        logger.info(f"Punctuation gate: {len(already)} group(s) already punctuated, "
                    f"{len(empty)} with no text (skipped), "
                    f"{len(to_punctuate)} sent to the LLM")
        if to_punctuate:
            self._punctuate(to_punctuate)

    def _ingest_csv(self):
        """Load Raw Critical Mention Extract"""
        df = CSVLoader.load(self.file)
        if self.limit:
            df = df.head(self.limit)
            logger.info(f"Limited to {self.limit} rows")
        return df
    
    def _group(self, input):
        """Group continuous transcripts"""
        GroupTranscript(self.db, input).group()

    def _punctuate(self, df):
        """Provides proper punctuation to raw transcripts"""
        agent = PunctuationRestoration(self.db, df)
        agent.punctuate()
        self._accumulate_costs("punctuation", agent)

    def _count(self, df):
        """Classifies group as either OVER or UNDER depending on Transcript Size"""
        agent = TokenCounter(self.db, df)
        agent.count()
        self._accumulate_costs("count", agent)

    def _filter_relevance(self, df):
        """Flags non-news groups as NOT_RELEVANT so they are excluded from later steps"""
        agent = RelevanceAgent(self.db, df)
        agent.filter()
        self._accumulate_costs("relevance", agent)

    def _segment(self, df):
        """Splits each group into speaker-change segments (no attribution), routed by the
        Step 5 size classification: UNDER (or unclassified) rows use the standard
        text-echoing segmenter; OVER rows use the indexed segmenter, whose output does not
        scale with transcript length."""
        rows = df if isinstance(df, list) else df.to_dict("records")
        under = [r for r in rows if r.get("count") != COUNT_OVER]
        over = [r for r in rows if r.get("count") == COUNT_OVER]

        if under:
            logger.info(f"Segmenting {len(under)} UNDER group(s) with the standard agent...")
            agent = SegmentationAgent(self.db, under)
            agent.segment()
            self._accumulate_costs("segmentation", agent)

        if over:
            logger.info(f"Segmenting {len(over)} OVER group(s) with the indexed agent...")
            agent = IndexedSegmentationAgent(self.db, over)
            agent.segment()
            self._accumulate_costs("segmentation_indexed", agent)

    def _attribute(self, df):
        """Attributes each group's segments to speakers, cleans text, scores confidence."""
        agent = AttributionAgent(self.db, df)
        agent.attribute()
        self._accumulate_costs("attribution", agent)
    
    def _verify(self, rows):
        """Verifies/corrects low-confidence diarized dialogues"""
        agent = VerificationAgent(self.db, rows)
        agent.verify()
        self._accumulate_costs("verification", agent)

    def _stitch_boundaries(self):
        """Merge dialogues that straddle consecutive group boundaries when the speaker is the same.

        Iterates groups in chronological order per (channel, date). For each pair of adjacent
        groups, if the last dialogue of group N and the first dialogue of group N+1 share the
        same speaker (and neither is UNKNOWN), the latter is appended to the former and deleted.

        Only groups that follow on from each other are stitched: a boundary with more than
        GROUP_MAX_MINUTES between the two group starts is a break in the broadcast (the export
        starts a new window there), and the turns either side are different moments even if
        the speaker label is the same ("Presenter" at 07:55 and at 13:00). Turns with
        different content labels (news / advert / ...) are not merged either, so the label of
        the second one is not lost.

        Each boundary is stitched at most once, so rerunning or resuming the pipeline does not
        keep pulling turns across it. Attribution numbers a group's turns from 0 and a stitch
        deletes turn 0 of group N+1, so a group whose first remaining turn is not 0 has already
        been stitched (this also holds for databases written before this check existed).

        All reads and writes share one connection, committed every STITCH_COMMIT_EVERY merges
        (one connection and one commit per merge took over an hour on a month of data). Each
        merge is an UPDATE and a DELETE in the same transaction, so a crash can only lose
        whole merges, and the rule above lets the next run carry on from there.
        """
        from itertools import groupby

        groups = self.db.get_ordered_groups()
        merged = 0
        minutes = lambda g: datetime.strptime(g["broadcast_time"], "%H:%M:%S")

        key = lambda g: (g["broadcast_date"], g["channel_name"])
        with self.db.get_connection() as conn:
            for _, channel_groups in groupby(groups, key=key):
                channel_groups = list(channel_groups)
                for i in range(len(channel_groups) - 1):
                    group_a = channel_groups[i]
                    group_b = channel_groups[i + 1]

                    gap_min = (minutes(group_b) - minutes(group_a)).total_seconds() / 60
                    if gap_min > GROUP_MAX_MINUTES:
                        continue  # a break in the broadcast, not a continuation

                    last_of_a = self.db.get_boundary_dialogue(group_a["group_id"], "last", conn)
                    first_of_b = self.db.get_boundary_dialogue(group_b["group_id"], "first", conn)

                    if not last_of_a or not first_of_b:
                        continue
                    if (first_of_b.get("order_index") or 0) != 0:
                        continue  # this boundary was stitched on an earlier run

                    speaker_a = (last_of_a.get("speaker") or "").strip()
                    speaker_b = (first_of_b.get("speaker") or "").strip()

                    if not speaker_a or not speaker_b:
                        continue
                    if speaker_a.upper() == "UNKNOWN" or speaker_b.upper() == "UNKNOWN":
                        continue
                    if speaker_a.lower() != speaker_b.lower():
                        continue
                    if (last_of_a.get("content") or None) != (first_of_b.get("content") or None):
                        continue

                    merged_text = last_of_a["dialogue"].rstrip() + " " + first_of_b["dialogue"].lstrip()
                    self.db.merge_boundary_dialogues(
                        last_of_a["dialogue_id"],
                        first_of_b["dialogue_id"],
                        merged_text,
                        conn,
                    )
                    merged += 1
                    if merged % STITCH_COMMIT_EVERY == 0:
                        conn.commit()
                    logger.info(
                        f"Boundary stitched: [{group_a['broadcast_time']}] -> [{group_b['broadcast_time']}] "
                        f"speaker='{speaker_a}'"
                    )
            conn.commit()

        logger.info(f"Boundary stitching complete: {merged} merge(s) applied.")

    def _record_run(self):
        """Log what this run paid for, so the results file says how its data was made."""
        if not (self.total_input_tokens or self.total_output_tokens):
            return      # nothing was sent to a model (e.g. a rerun with nothing left to do)
        prompt = self.run_info.get("prompt_file")
        sha = None
        if prompt and os.path.exists(prompt):
            with open(prompt, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
        self.db.record_run({
            **self.run_info,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prompt_sha256": sha,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "cost_usd": sum(c for _, _, c in self.stage_costs.values()),
        })

    # ------------------------------------------------------------------ #
    # Discussion finder
    # ------------------------------------------------------------------ #
    def _results_name(self) -> str:
        return f"{self.filename}_limit_{self.limit}" if self.limit else self.filename

    def _discussion_finder(self) -> DiscussionFinder:
        name = self._results_name()
        return DiscussionFinder(os.path.join(OUTPUT_DIR, f"{name}.sqlite"),
                                DiscussionFinder.default_cache_dir(name),
                                batch=self.batch, scope=self.discussions_scope)

    def _discussions_xlsx(self):
        return (os.path.join(OUTPUT_DIR, f"{self._results_name()}_discussions.xlsx")
                if self.xlsx else None)

    def _find_discussions(self, label: str = "[DISCUSSIONS]"):
        """Find the discussions about Muslims or Islam (pipeline/discussions.py) in the
        results file just written, and add them to it."""
        print(f"\n{label} Discussion finder ({self.discussions_scope} scope)")
        finder = self._discussion_finder()
        summary = finder.run()
        run = None
        if finder.total_input_tokens or finder.total_output_tokens:
            run = {
                "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "engine": "discussions", "model": finder.model,
                "thinking_level": finder.thinking_level, "batch": int(self.batch),
                "prompt_file": "config/discussion_definitions.md",
                "prompt_sha256": finder.definitions_sha,
                "input_tokens": finder.total_input_tokens,
                "output_tokens": finder.total_output_tokens, "cost_usd": finder.cost(),
                "note": f"{summary['programmes']} programme(s), {self.discussions_scope} scope, "
                        f"{summary['failed']} failed call(s)",
            }
            self.db.record_run(run)      # later exports carry it into the results file
            self.stage_costs["discussions"] = (finder.total_input_tokens,
                                               finder.total_output_tokens, finder.cost())
        written = finder.write(self._discussions_xlsx(), run=run)
        if written.get("programmes"):
            print(f"  Discussions: {written['related']} related of {written['segments']} "
                  f"segment(s) in {written['programmes']} programme(s)")

    def discussions_only(self):
        """Run only the discussion finder, on the results file an earlier run wrote."""
        if not self.db_existed:
            os.remove(self.db.db_path)
            raise FileNotFoundError(f"No working database {self.db.db_path}: run the pipeline first")
        self._find_discussions()
        self._log_pipeline_cost_summary()

    def export_only(self):
        """Rebuild the windows and write the results again from the working database,
        without calling any model (e.g. after an export format change)."""
        if not self.db_existed:
            os.remove(self.db.db_path)
            raise FileNotFoundError(f"No working database {self.db.db_path}: run the pipeline first")
        print("\n[EXPORT ONLY] Rebuilding windows and writing results")
        self._export()

    def _export(self):
        """Build the windowed final table and write the results: always the SQLite file
        (full text, stable IDs), plus the Excel workbook unless xlsx=False."""
        self.db.build_final_table()
        rows = self.db.get_final_export()
        if not rows:
            logger.info("No windows to export. Skipping.")
            return

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        suffix = f"_limit_{self.limit}" if self.limit else ""
        results_path = os.path.join(OUTPUT_DIR, f"{self.filename}{suffix}.sqlite")
        matcher = load_matcher()
        if matcher is None:
            logger.warning("No keyword list found; keyword columns will be empty")
        written = write_results_db(self.db.db_path, results_path,
                                   source_file=os.path.basename(self.file), matcher=matcher)
        print(f"  Saved: {results_path}")
        # The results file was rewritten from scratch: put back the discussions found so far
        # (from the finder's cache; no model is called).
        finder = self._discussion_finder()
        if os.path.isdir(finder.cache_dir):
            finder.write(self._discussions_xlsx())
        if not self.xlsx:
            return

        out_path = os.path.join(OUTPUT_DIR, f"{self.filename}{suffix}_dialogues.xlsx")

        df = pd.DataFrame(rows)
        turns = pd.DataFrame(self.db.get_dialogues_export())
        if matcher is not None:
            # Same counts as the .sqlite file: windows from its per-window totals (matched by
            # date, start time and channel), turns counted on their own text.
            kw = written["keywords"]
            keys = [window_key(r["broadcast_date"], (r["broadcast_time"] or "").partition(" - ")[0],
                               r["channel_name"]) for r in rows]
            df["keyword_hits"] = [kw.get(k, {}).get("hits") for k in keys]
            df["keyword_turns"] = [kw.get(k, {}).get("turns") for k in keys]
            df["keyword_terms"] = [kw.get(k, {}).get("terms") or None for k in keys]
            if not turns.empty:
                counts = [matcher.count(t) for t in turns["Dialogue"]]
                turns["Keyword Hits"] = [sum(c.values()) for c in counts]
                turns["Keyword Terms"] = [KeywordMatcher.describe(c) or None for c in counts]
        with pd.ExcelWriter(out_path) as writer:
            df.to_excel(writer, sheet_name="windows", index=False)
            turns.to_excel(writer, sheet_name="turns", index=False)
        long_cells = int((df[["stitched_dialogue", "diarized_dialogue"]].fillna("")
                          .apply(lambda c: c.str.len()).max(axis=1) > 32767).sum())
        if long_cells:
            logger.warning(f"{long_cells} window(s) exceed Excel's 32,767-character cell limit; "
                           f"Excel will cut them off. The .sqlite file and the 'turns' sheet "
                           f"have the full text.")
        logger.info(f"Exported {len(df)} window(s) and {len(turns)} turn(s) to {out_path}")
        print(f"  Saved: {out_path}")

    def _log_pipeline_cost_summary(self):
        """Print a complete cost breakdown for the entire pipeline run."""
        total_cost = sum(c for _, _, c in self.stage_costs.values())

        logger.info("")
        logger.info("=" * 60)
        logger.info("PIPELINE COST BREAKDOWN (ALL STAGES)")
        logger.info("=" * 60)

        for stage_name, (in_tokens, out_tokens, stage_total) in sorted(self.stage_costs.items()):
            logger.info(f"{stage_name.upper()}:")
            logger.info(f"  Input tokens:  {in_tokens:,}")
            logger.info(f"  Output tokens: {out_tokens:,}")
            logger.info(f"  Cost:          ${stage_total:.6f}")

        logger.info("-" * 60)
        logger.info("TOTALS:")
        logger.info(f"  Total input tokens:  {self.total_input_tokens:,}")
        logger.info(f"  Total output tokens: {self.total_output_tokens:,}")
        logger.info(f"  TOTAL COST:          ${total_cost:.6f}")
        logger.info("=" * 60)