"""Canonical EOD OHLCV schema definition and validation."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CANONICAL_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "source",
)
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "adj_close")
VENDOR_SUFFIXES: tuple[str, ...] = (".NS", ".BO")
DEFAULT_MAX_FLAT_DAYS = 5


class SchemaValidationError(ValueError):
    """Raised when an OHLCV DataFrame violates the canonical EOD schema."""


def empty_ohlcv_df() -> pd.DataFrame:
    """Return an empty DataFrame with exact canonical EOD columns and dtypes."""
    return pd.DataFrame(
        {
            "date": pd.Series(dtype="datetime64[ns]"),
            "symbol": pd.Series(dtype="string"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "adj_close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="int64"),
            "source": pd.Series(dtype="string"),
        }
    )


def _validate_string_column(series: pd.Series, name: str) -> pd.Series:
    if not (
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    ):
        raise SchemaValidationError(
            f"Column {name!r} must have string dtype, got {series.dtype}"
        )
    if series.isna().any():
        raise SchemaValidationError(f"Column {name!r} contains null values")
    if series.empty:
        return series.astype("string")
    if not all(isinstance(val, str) for val in series):
        raise SchemaValidationError(
            f"Column {name!r} must contain only string values"
        )
    normalized = series.astype("string")
    if (normalized.str.strip() == "").any():
        raise SchemaValidationError(f"Column {name!r} contains empty strings")
    return normalized


def _validate_date_column(series: pd.Series) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(series.dtype):
        raise SchemaValidationError(
            f"Column 'date' must be timezone-naive datetime64, got {series.dtype}"
        )
    if getattr(series.dtype, "tz", None) is not None:
        raise SchemaValidationError(
            f"Column 'date' must be timezone-naive, got {series.dtype}"
        )
    if series.isna().any():
        raise SchemaValidationError("Column 'date' contains null/NaT values")
    return series.astype("datetime64[ns]")


def _validate_price_columns(df: pd.DataFrame) -> dict[str, pd.Series]:
    validated: dict[str, pd.Series] = {}
    for col in PRICE_COLUMNS:
        series = df[col]
        if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(
            series.dtype
        ):
            raise SchemaValidationError(
                f"Price column {col!r} must be numeric float64, got {series.dtype}"
            )
        arr = series.to_numpy(dtype="float64", copy=False)
        if not np.isfinite(arr).all():
            raise SchemaValidationError(
                f"Price column {col!r} contains null, NaN, or infinite values"
            )
        if (arr <= 0).any():
            raise SchemaValidationError(
                f"Price column {col!r} must be strictly positive (> 0)"
            )
        validated[col] = series.astype("float64")
    return validated


def _validate_volume_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(
        series.dtype
    ):
        raise SchemaValidationError(
            f"Column 'volume' must be int64 or float64, got {series.dtype}"
        )
    arr = series.to_numpy(dtype="float64", copy=False)
    if not np.isfinite(arr).all():
        raise SchemaValidationError(
            "Column 'volume' contains null, NaN, or infinite values"
        )
    if (arr < 0).any():
        raise SchemaValidationError("Column 'volume' must be non-negative (>= 0)")
    if pd.api.types.is_integer_dtype(series.dtype):
        return series.astype("int64")
    return series.astype("float64")


def _warn_flat_price_stretches(
    df: pd.DataFrame,
    max_flat_days: int = DEFAULT_MAX_FLAT_DAYS,
) -> None:
    """Warn if any symbol has > max_flat_days consecutive zero-volume flat-close bars."""
    for symbol, group in df.groupby("symbol", sort=False):
        if len(group) <= max_flat_days:
            continue
        streak = 0
        prev_close: float | None = None
        for close_val, vol_val in zip(group["close"], group["volume"]):
            if vol_val == 0 and prev_close is not None and close_val == prev_close:
                streak += 1
            elif vol_val == 0:
                streak = 1
            else:
                streak = 0
            prev_close = close_val
            if streak > max_flat_days:
                logger.warning(
                    "Symbol %s has >%d consecutive zero-volume flat-close sessions",
                    symbol,
                    max_flat_days,
                )
                break


def validate_ohlcv(
    df: pd.DataFrame,
    *,
    max_flat_days: int = DEFAULT_MAX_FLAT_DAYS,
) -> pd.DataFrame:
    """Validate an EOD DataFrame against the canonical schema and OHLC invariants."""
    missing = [col for col in CANONICAL_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing canonical columns: {missing}")

    date_col = _validate_date_column(df["date"])
    symbol_col = _validate_string_column(df["symbol"], "symbol")
    source_col = _validate_string_column(df["source"], "source")

    if not symbol_col.empty and symbol_col.str.upper().str.endswith(VENDOR_SUFFIXES).any():
        bad = symbol_col[symbol_col.str.upper().str.endswith(VENDOR_SUFFIXES)].unique()
        raise SchemaValidationError(
            f"Column 'symbol' must strip vendor suffixes (.NS/.BO), found: {list(bad)}"
        )

    prices = _validate_price_columns(df)
    volume_col = _validate_volume_column(df["volume"])

    out = pd.DataFrame(
        {
            "date": date_col,
            "symbol": symbol_col,
            "open": prices["open"],
            "high": prices["high"],
            "low": prices["low"],
            "close": prices["close"],
            "adj_close": prices["adj_close"],
            "volume": volume_col,
            "source": source_col,
        }
    )

    if out.empty:
        return empty_ohlcv_df()

    if out.duplicated(subset=["date", "symbol"]).any():
        dups = out.loc[out.duplicated(subset=["date", "symbol"], keep=False), ["date", "symbol"]]
        sample = dups.head(3).to_dict("records")
        raise SchemaValidationError(f"Duplicate (date, symbol) rows found: {sample}")

    if (out["high"] < out["low"]).any():
        raise SchemaValidationError("OHLC invariant violated: high < low")

    upper_oc = np.maximum(out["open"], out["close"])
    if (out["high"] < upper_oc).any():
        raise SchemaValidationError("OHLC invariant violated: high < max(open, close)")

    lower_oc = np.minimum(out["open"], out["close"])
    if (out["low"] > lower_oc).any():
        raise SchemaValidationError("OHLC invariant violated: low > min(open, close)")

    out = out.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    _warn_flat_price_stretches(out, max_flat_days=max_flat_days)
    return out
