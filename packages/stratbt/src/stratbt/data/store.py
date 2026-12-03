"""Local per-symbol Parquet storage with incremental universe updates."""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from stratbt.config import StoreConfig
from stratbt.data.providers.base import DataProvider
from stratbt.data.schema import (
    CANONICAL_COLUMNS,
    VENDOR_SUFFIXES,
    empty_ohlcv_df,
    validate_ohlcv,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SymbolUpdateStats:
    """Summary of an incremental or initial update for one symbol."""

    symbol: str
    existing_rows: int
    fetched_rows: int
    total_rows: int
    latest_date: date | None


def _clean_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("Symbol must be a non-empty string")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid symbol path component: {symbol!r}")
    if cleaned.endswith(VENDOR_SUFFIXES):
        raise ValueError(
            f"Symbol must not include vendor suffix (.NS/.BO), got {symbol!r}"
        )
    return cleaned


def _normalize_loaded_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_ohlcv_df()
    out = df.loc[:, list(CANONICAL_COLUMNS)].copy()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    out["symbol"] = out["symbol"].astype("string")
    out["source"] = out["source"].astype("string")
    return out


class ParquetStore:
    """Manages per-symbol canonical EOD Parquet files under curated/."""

    def __init__(self, config: StoreConfig | None = None) -> None:
        self.config = config if config is not None else StoreConfig.from_env()

    def symbol_path(self, symbol: str) -> Path:
        """Return the curated Parquet file path for a symbol."""
        clean = _clean_symbol(symbol)
        return self.config.curated_dir / f"{clean}.parquet"

    def latest_date(self, symbol: str) -> date | None:
        """Return the latest stored trading date for symbol, or None if absent."""
        path = self.symbol_path(symbol)
        if not path.exists():
            return None
        dates = pd.read_parquet(path, columns=["date"], engine="pyarrow")
        if dates.empty:
            return None
        max_ts = pd.to_datetime(dates["date"]).max()
        if pd.isna(max_ts):
            return None
        return max_ts.date()

    def save_symbol(self, symbol: str, df: pd.DataFrame) -> Path:
        """Validate and atomically persist one symbol's canonical OHLCV DataFrame."""
        clean = _clean_symbol(symbol)
        validated = validate_ohlcv(df)
        if not validated.empty and not (validated["symbol"] == clean).all():
            found = sorted(validated["symbol"].unique().tolist())
            raise ValueError(
                f"DataFrame symbols {found} do not match target symbol {clean!r}"
            )

        self.config.curated_dir.mkdir(parents=True, exist_ok=True)
        target = self.symbol_path(clean)
        tmp_path = target.with_name(f".{target.name}.tmp")
        validated.to_parquet(tmp_path, engine="pyarrow", index=False)
        os.replace(tmp_path, target)
        return target

    def load_symbol(
        self,
        symbol: str,
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """Load one symbol's curated OHLCV data optionally bounded by [start, end]."""
        if start is not None and end is not None and start > end:
            raise ValueError(f"start ({start}) must be <= end ({end})")

        path = self.symbol_path(symbol)
        if not path.exists():
            return empty_ohlcv_df()

        df = _normalize_loaded_frame(pd.read_parquet(path, engine="pyarrow"))
        if df.empty:
            return df

        if start is not None:
            df = df.loc[df["date"] >= pd.Timestamp(start)]
        if end is not None:
            df = df.loc[df["date"] <= pd.Timestamp(end)]

        if df.empty:
            return empty_ohlcv_df()
        return df.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)

    def update_universe(
        self,
        provider: DataProvider,
        symbols: Sequence[str],
        start: date,
        end: date,
    ) -> dict[str, SymbolUpdateStats]:
        """Incrementally fetch missing dates per symbol, validate, and save."""
        if start > end:
            raise ValueError(f"start ({start}) must be <= end ({end})")

        clean_symbols = list(dict.fromkeys(_clean_symbol(sym) for sym in symbols))
        if not clean_symbols:
            return {}

        existing_by_symbol: dict[str, pd.DataFrame] = {}
        batches: dict[tuple[date, date], list[str]] = defaultdict(list)
        results: dict[str, SymbolUpdateStats] = {}

        for symbol in clean_symbols:
            existing = self.load_symbol(symbol)
            existing_by_symbol[symbol] = existing
            latest = (
                existing["date"].max().date() if not existing.empty else None
            )
            if latest is None:
                batches[(start, end)].append(symbol)
            elif latest < end:
                fetch_start = max(start, latest + timedelta(days=1))
                if fetch_start <= end:
                    batches[(fetch_start, end)].append(symbol)
                else:
                    results[symbol] = SymbolUpdateStats(
                        symbol=symbol,
                        existing_rows=len(existing),
                        fetched_rows=0,
                        total_rows=len(existing),
                        latest_date=latest,
                    )
            else:
                results[symbol] = SymbolUpdateStats(
                    symbol=symbol,
                    existing_rows=len(existing),
                    fetched_rows=0,
                    total_rows=len(existing),
                    latest_date=latest,
                )

        fetched_by_symbol: dict[str, pd.DataFrame] = {}
        for (batch_start, batch_end), batch_symbols in batches.items():
            logger.info(
                "Fetching %d symbol(s) from %s for %s..%s",
                len(batch_symbols),
                provider.name,
                batch_start.isoformat(),
                batch_end.isoformat(),
            )
            batch_df = provider.fetch_daily(batch_symbols, batch_start, batch_end)
            if batch_df.empty:
                continue
            validated_batch = validate_ohlcv(batch_df)
            for sym, group in validated_batch.groupby("symbol", sort=False):
                fetched_by_symbol[str(sym)] = group.reset_index(drop=True)

        for symbol in clean_symbols:
            if symbol in results:
                continue
            existing = existing_by_symbol[symbol]
            new_rows = fetched_by_symbol.get(symbol, empty_ohlcv_df())

            if new_rows.empty:
                latest = (
                    existing["date"].max().date() if not existing.empty else None
                )
                results[symbol] = SymbolUpdateStats(
                    symbol=symbol,
                    existing_rows=len(existing),
                    fetched_rows=0,
                    total_rows=len(existing),
                    latest_date=latest,
                )
                continue

            if existing.empty:
                merged = new_rows
            else:
                merged = pd.concat([existing, new_rows], ignore_index=True)
                merged = merged.drop_duplicates(
                    subset=["date", "symbol"], keep="last"
                )

            validated = validate_ohlcv(merged)
            self.save_symbol(symbol, validated)
            latest = validated["date"].max().date()
            results[symbol] = SymbolUpdateStats(
                symbol=symbol,
                existing_rows=len(existing),
                fetched_rows=len(new_rows),
                total_rows=len(validated),
                latest_date=latest,
            )

        return results

    def load_universe(
        self,
        symbols: Sequence[str],
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """Load and concatenate canonical EOD bars for multiple symbols."""
        if start is not None and end is not None and start > end:
            raise ValueError(f"start ({start}) must be <= end ({end})")

        frames = [
            self.load_symbol(sym, start=start, end=end)
            for sym in dict.fromkeys(_clean_symbol(s) for s in symbols)
        ]
        non_empty = [frame for frame in frames if not frame.empty]
        if not non_empty:
            return empty_ohlcv_df()

        combined = pd.concat(non_empty, ignore_index=True)
        return combined.sort_values(
            ["symbol", "date"], kind="mergesort"
        ).reset_index(drop=True)
