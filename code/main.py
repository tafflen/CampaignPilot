"""CLI entry point to run the campaign agent on scored or sample requests."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.config import get_settings
from src.data_loader import DatasetLoader
from src.runner import run_batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the HackerRank Orchestrate Dec-26 campaign budget agent."
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on the 37 sample requests instead of the 500 scored requests.",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Run a single case_id (e.g. case_01).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N requests.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing valid trace checkpoints and re-run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output CSV path (default: repo root output.csv for scored, code/validation_output.csv for sample).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    loader = DatasetLoader(settings.dataset_dir)

    if args.case_id:
        case_ids = [args.case_id]
        traces_dir = settings.cache_dir / "sample_traces" if args.sample else settings.traces_dir
        out_csv = args.output or (settings.code_dir if hasattr(settings, "code_dir") else Path("code")) / "single_output.csv"
        if args.output is None:
            out_csv = CODE_DIR / "single_output.csv"
    elif args.sample:
        case_ids = [r["case_id"] for r in loader.sample_requests]
        traces_dir = settings.cache_dir / "sample_traces"
        out_csv = args.output or (CODE_DIR / "validation_output.csv")
    else:
        case_ids = [r["case_id"] for r in loader.scored_requests]
        traces_dir = settings.traces_dir
        out_csv = args.output or settings.output_csv_path

    if args.limit is not None:
        case_ids = case_ids[: args.limit]

    asyncio.run(
        run_batch(
            loader=loader,
            settings=settings,
            case_ids=case_ids,
            traces_dir=traces_dir,
            output_csv_path=out_csv,
            force=args.force,
        )
    )


if __name__ == "__main__":
    main()
