"""Yahoo Finance EOD data provider for NSE equities."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, timedelta

import pandas as pd
import yfinance as yf

from stratbt.data.schema import (
    SchemaValidationError,
    empty_ohlcv_df,
    validate_ohlcv,
)

logger = logging.getLogger(__name__)

_FIELD_ALIASES: dict[str, str] = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "adj close": "adj_close",
    "adj_close": "adj_close",
    "volume": "volume",
}


def _strip_suffix(ticker: str, suffix: str) -> str:
    upper = ticker.strip().upper()
    if suffix and upper.endswith(suffix.upper()):
        return upper[: -len(suffix)]
    return upper


def _extract_ticker_slice(
    raw: pd.DataFrame,
    yf_ticker: str,
    total_tickers: int,
) -> pd.DataFrame | None:
    if raw.empty:
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)
        if yf_ticker in level_0:
            sub = raw[yf_ticker].copy()
        elif yf_ticker in level_1:
            sub = raw.xs(yf_ticker, axis=1, level=1).copy()
        else:
            return None
        if isinstance(sub.columns, pd.MultiIndex):
            sub.columns = sub.columns.get_level_values(0)
        return sub

    if total_tickers == 1:
        return raw.copy()
    return None


def _normalize_date_index(index: pd.Index) -> pd.Series:
    dt_index = pd.to_datetime(index)
    if getattr(dt_index, "tz", None) is not None:
        dt_index = dt_index.tz_localize(None)
    return pd.Series(dt_index.normalize(), dtype="datetime64[ns]")


class YFinanceProvider:
    """DataProvider fetching NSE daily OHLCV bars via yfinance."""

    name: str = "yfinance"

    def __init__(
        self,
        suffix: str = ".NS",
        downloader: Callable[..., pd.DataFrame] | None = None,
    ) -> None:
        self.suffix = suffix
        self._downloader = downloader if downloader is not None else yf.download

    def _to_vendor_ticker(self, symbol: str) -> str:
        clean = _strip_suffix(symbol, self.suffix)
        return f"{clean}{self.suffix}" if self.suffix else clean

    def _normalize_symbol_frame(
        self,
        sub: pd.DataFrame,
        clean_symbol: str,
        start: date,
        end: date,
    ) -> pd.DataFrame | None:
        renamed: dict[object, str] = {}
        for col in sub.columns:
            canonical = _FIELD_ALIASES.get(str(col).strip().lower())
            if canonical is not None and canonical not in renamed.values():
                renamed[col] = canonical

        work = sub.loc[:, list(renamed.keys())].rename(columns=renamed).copy()
        if "adj_close" not in work.columns and "close" in work.columns:
            work["adj_close"] = work["close"]

        required = ["open", "high", "low", "close", "adj_close", "volume"]
        missing = [col for col in required if col not in work.columns]
        if missing:
            logger.warning(
                "Ticker %s missing OHLCV columns %s from %s; skipping",
                clean_symbol,
                missing,
                self.name,
            )
            return None

        work = work.loc[:, required].dropna(how="any")
        if work.empty:
            return None

        dates = _normalize_date_index(work.index)
        work = work.reset_index(drop=True)
        work.insert(0, "date", dates)
        work = work.loc[
            (work["date"] >= pd.Timestamp(start))
            & (work["date"] <= pd.Timestamp(end))
        ].copy()
        if work.empty:
            return None

        work.insert(1, "symbol", clean_symbol)
        work["volume"] = work["volume"].round().astype("int64")
        work["source"] = self.name

        try:
            return validate_ohlcv(work)
        except SchemaValidationError as exc:
            logger.warning(
                "Ticker %s failed OHLCV validation from %s (%s); skipping",
                clean_symbol,
                self.name,
                exc,
            )
            return None

    def fetch_daily(
        self,
        symbols: list[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Fetch inclusive [start, end] daily OHLCV bars for clean NSE symbols."""
        if start > end:
            raise ValueError(f"start ({start}) must be <= end ({end})")
        if not symbols:
            return empty_ohlcv_df()

        clean_symbols = list(
            dict.fromkeys(_strip_suffix(sym, self.suffix) for sym in symbols)
        )
        ticker_map = {
            sym: self._to_vendor_ticker(sym) for sym in clean_symbols
        }
        yf_tickers = list(ticker_map.values())

        try:
            # yfinance treats `end` as exclusive, so request end + 1 day.
            raw = self._downloader(
                tickers=yf_tickers,
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=True,
            )
        except Exception as exc:
            logger.warning(
                "yfinance batch download failed for %d ticker(s): %s",
                len(yf_tickers),
                exc,
            )
            return empty_ohlcv_df()

        if raw is None or raw.empty:
            logger.warning(
                "yfinance returned empty data for %d ticker(s) (%s..%s)",
                len(yf_tickers),
                start.isoformat(),
                end.isoformat(),
            )
            return empty_ohlcv_df()

        frames: list[pd.DataFrame] = []
        for clean_symbol, yf_ticker in ticker_map.items():
            try:
                sub = _extract_ticker_slice(raw, yf_ticker, len(yf_tickers))
            except Exception as exc:
                logger.warning(
                    "Failed extracting %s (%s): %s", clean_symbol, yf_ticker, exc
                )
                continue

            if sub is None or sub.empty:
                logger.warning(
                    "No rows returned for ticker %s (%s)", clean_symbol, yf_ticker
                )
                continue

            normalized = self._normalize_symbol_frame(
                sub, clean_symbol=clean_symbol, start=start, end=end
            )
            if normalized is not None and not normalized.empty:
                frames.append(normalized)
            else:
                logger.warning(
                    "Ticker %s (%s) produced 0 valid rows in %s..%s",
                    clean_symbol,
                    yf_ticker,
                    start.isoformat(),
                    end.isoformat(),
                )

        if not frames:
            return empty_ohlcv_df()
        return validate_ohlcv(pd.concat(frames, ignore_index=True))
