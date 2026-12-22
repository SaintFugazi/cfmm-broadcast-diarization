import argparse
from dotenv import load_dotenv
from pipeline.orchestrator import DiarizationPipeline, STEPS, ENGINES

load_dotenv()

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run Diarization Pipeline")
    parser.add_argument(
        "--filename",
        type=str,
        required=True,
        help="Input CSV filename (without extension)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of rows to process (optional)"
    )
    parser.add_argument(
        "--test",
        type=str,
        default=None,
        choices=STEPS,
        metavar="STEP",
        help=f"Stop after this step. Choices: {', '.join(STEPS)}"
    )

    parser.add_argument(
        "--engine",
        choices=ENGINES,
        default="window",
        help="window (default): one call per 5-minute chunk with a read-only lead-in, verbatim "
             "text and content labels. legacy: the previous five-stage pipeline (see README)"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="window engine: send every chunk as one Gemini Batch API job (half price, "
             "results in minutes to hours; rerun the same command to resume)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="window engine: also re-check low-confidence turns (legacy verifier)"
    )

    parser.add_argument(
        "--export_only",
        action="store_true",
        help="rebuild the windows and write the results again from the existing working "
             "database, without calling any model"
    )
    parser.add_argument(
        "--no_xlsx",
        action="store_true",
        help="write only the SQLite results file (<data folder>/output/<filename>.sqlite), not Excel"
    )

    args = parser.parse_args()
    if args.engine == "legacy" and (args.batch or args.verify):
        parser.error("--batch and --verify need --engine window")
    if args.engine == "window" and args.test not in (None, "group", "punctuation", "attribution"):
        parser.error("with the window engine, --test can be group, punctuation or attribution "
                     "(the other steps belong to --engine legacy)")

    diarize = DiarizationPipeline(str(args.filename), limit=args.limit, stop_after=args.test,
                                  engine=args.engine, batch=args.batch, verify=args.verify,
                                  xlsx=not args.no_xlsx)

    if args.export_only:
        diarize.export_only()
    else:
        diarize.run()