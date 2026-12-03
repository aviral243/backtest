"""Minimal CLI entrypoint for stratbt (`uv run stratbt ...`)."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from datetime import date

from stratbt.config import StoreConfig, get_universe, subtract_years
from stratbt.data.providers.yf_provider import YFinanceProvider
from stratbt.data.store import ParquetStore


def _parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid ISO date {value!r}; expected YYYY-MM-DD"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level stratbt CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="stratbt",
        description="Personal NSE quantitative research and backtesting CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Populate or incrementally refresh curated local Parquet OHLCV files.",
    )
    fetch_parser.add_argument(
        "--universe",
        choices=("starter", "nifty50"),
        default="starter",
        help="Named NSE universe to fetch (default: starter).",
    )
    fetch_parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Optional explicit list of NSE symbols overriding --universe.",
    )
    fetch_parser.add_argument(
        "--years",
        type=int,
        default=10,
        help="Lookback horizon in years when --start is not set (default: 10).",
    )
    fetch_parser.add_argument(
        "--start",
        type=_parse_iso_date,
        default=None,
        help="Explicit inclusive start date (YYYY-MM-DD).",
    )
    fetch_parser.add_argument(
        "--end",
        type=_parse_iso_date,
        default=None,
        help="Explicit inclusive end date (YYYY-MM-DD, default: today).",
    )
    fetch_parser.add_argument(
        "--data-dir",
        default=None,
        help="Override STRATBT_DATA_DIR root directory.",
    )
    fetch_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def _run_fetch(args: argparse.Namespace) -> int:
    if args.years < 1:
        raise ValueError(f"--years must be >= 1, got {args.years}")

    end = args.end if args.end is not None else date.today()
    start = args.start if args.start is not None else subtract_years(end, args.years)
    if start > end:
        raise ValueError(f"start ({start}) must be <= end ({end})")

    symbols = (
        [s.strip().upper() for s in args.symbols]
        if args.symbols
        else get_universe(args.universe)
    )

    store_cfg = StoreConfig.from_env(args.data_dir)
    store = ParquetStore(store_cfg)
    provider = YFinanceProvider()

    stats = store.update_universe(provider, symbols, start=start, end=end)
    updated_count = sum(1 for item in stats.values() if item.fetched_rows > 0)
    total_fetched = sum(item.fetched_rows for item in stats.values())
    populated_count = sum(1 for item in stats.values() if item.total_rows > 0)
    missing = [sym for sym, item in stats.items() if item.total_rows == 0]

    print(
        f"Curated store: {store_cfg.curated_dir} | "
        f"symbols={populated_count}/{len(stats)} ready | "
        f"updated={updated_count} | new_rows={total_fetched}"
    )
    if missing:
        print(f"Missing/empty symbols ({len(missing)}): {', '.join(missing)}")

    return 0 if populated_count > 0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint registered as the `stratbt` console script."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.command == "fetch":
        return _run_fetch(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
