"""Offline unit tests and optional Yahoo Finance integration test for M1."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from stratbt.cli import main as cli_main
from stratbt.config import (
    NIFTY50_UNIVERSE,
    STARTER_UNIVERSE,
    CostConfig,
    SplitConfig,
    StoreConfig,
    get_universe,
)
from stratbt.data.providers.base import DataProvider
from stratbt.data.providers.yf_provider import YFinanceProvider
from stratbt.data.schema import (
    CANONICAL_COLUMNS,
    SchemaValidationError,
    empty_ohlcv_df,
    validate_ohlcv,
)
from stratbt.data.store import ParquetStore


def _make_valid_df(
    symbol: str = "RELIANCE",
    dates: list[str] | None = None,
    base_price: float = 2500.0,
    volume: int = 100_000,
    source: str = "yfinance",
) -> pd.DataFrame:
    if dates is None:
        dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = []
    for idx, dt_str in enumerate(dates):
        close = base_price + idx * 10.0
        open_px = close - 5.0
        rows.append(
            {
                "date": pd.Timestamp(dt_str),
                "symbol": symbol,
                "open": open_px,
                "high": close + 8.0,
                "low": open_px - 6.0,
                "close": close,
                "adj_close": close,
                "volume": volume,
                "source": source,
            }
        )
    return pd.DataFrame(rows)


class _RecordingProvider:
    name = "mock_provider"

    def __init__(self, frames_by_symbol: dict[str, pd.DataFrame]) -> None:
        self._frames = frames_by_symbol
        self.calls: list[tuple[list[str], date, date]] = []

    def fetch_daily(
        self,
        symbols: list[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        self.calls.append((list(symbols), start, end))
        selected: list[pd.DataFrame] = []
        for sym in symbols:
            frame = self._frames.get(sym)
            if frame is None or frame.empty:
                continue
            mask = (frame["date"] >= pd.Timestamp(start)) & (
                frame["date"] <= pd.Timestamp(end)
            )
            sub = frame.loc[mask]
            if not sub.empty:
                selected.append(sub)
        if not selected:
            return empty_ohlcv_df()
        return pd.concat(selected, ignore_index=True)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def test_store_config_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("STRATBT_DATA_DIR", raising=False)
    default_cfg = StoreConfig.from_env()
    assert default_cfg.data_dir == Path("data")
    assert default_cfg.curated_dir == Path("data/curated")

    monkeypatch.setenv("STRATBT_DATA_DIR", str(tmp_path / "synced_store"))
    env_cfg = StoreConfig.from_env()
    assert env_cfg.data_dir == tmp_path / "synced_store"
    assert env_cfg.raw_dir == tmp_path / "synced_store/raw"
    assert env_cfg.curated_dir == tmp_path / "synced_store/curated"


def test_split_and_cost_configs() -> None:
    split = SplitConfig.from_as_of(date(2024, 2, 29), holdout_years=2)
    assert split.holdout_start == date(2022, 2, 28)
    assert split.train_end == date(2022, 2, 27)

    cost = CostConfig()
    assert cost.round_trip_bps == 30.0
    with pytest.raises(ValueError):
        CostConfig(round_trip_bps=0.0)


def test_universes_clean_and_valid() -> None:
    assert len(STARTER_UNIVERSE) >= 10
    assert len(NIFTY50_UNIVERSE) == 50
    assert len(set(NIFTY50_UNIVERSE)) == 50
    for sym in [*STARTER_UNIVERSE, *NIFTY50_UNIVERSE]:
        assert not sym.endswith((".NS", ".BO"))
    assert get_universe("starter") == list(STARTER_UNIVERSE)
    with pytest.raises(ValueError):
        get_universe("unknown_index")


# ---------------------------------------------------------------------------
# Schema & validate_ohlcv tests
# ---------------------------------------------------------------------------


def test_validate_ohlcv_valid_round_trip() -> None:
    df = pd.concat(
        [
            _make_valid_df("INFY", ["2024-01-04", "2024-01-02"]),
            _make_valid_df("RELIANCE", ["2024-01-03", "2024-01-02"]),
        ],
        ignore_index=True,
    )
    out = validate_ohlcv(df)
    assert tuple(out.columns) == CANONICAL_COLUMNS
    assert str(out["date"].dtype) == "datetime64[ns]"
    assert out["symbol"].tolist() == ["INFY", "INFY", "RELIANCE", "RELIANCE"]
    assert out["date"].iloc[0] == pd.Timestamp("2024-01-02")


def test_validate_ohlcv_empty_canonical_frame() -> None:
    out = validate_ohlcv(empty_ohlcv_df())
    assert out.empty
    assert tuple(out.columns) == CANONICAL_COLUMNS


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.drop(columns=["adj_close"]),
        lambda d: d.assign(date=pd.to_datetime(d["date"]).dt.tz_localize("Asia/Kolkata")),
        lambda d: d.assign(date=d["date"].astype(str)),
        lambda d: d.assign(symbol="RELIANCE.NS"),
        lambda d: d.assign(close=0.0),
        lambda d: d.assign(low=-1.0),
        lambda d: d.assign(open=float("nan")),
        lambda d: d.assign(volume=-10),
        lambda d: d.assign(high=d["close"] - 1.0),
        lambda d: d.assign(low=d["open"] + 1.0),
    ],
)
def test_validate_ohlcv_rejects_invalid_inputs(mutator) -> None:
    df = _make_valid_df()
    bad = mutator(df.copy())
    with pytest.raises(SchemaValidationError):
        validate_ohlcv(bad)


def test_validate_ohlcv_rejects_duplicate_date_symbol() -> None:
    df = _make_valid_df("RELIANCE", ["2024-01-02", "2024-01-03"])
    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaValidationError, match="Duplicate"):
        validate_ohlcv(dup)


def test_validate_ohlcv_warns_on_flat_zero_volume_stretch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    flat_dates = [f"2024-01-0{day}" for day in range(2, 9)]  # 7 consecutive days
    flat_df = pd.DataFrame(
        {
            "date": pd.to_datetime(flat_dates),
            "symbol": "ILLIQ",
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "adj_close": 100.0,
            "volume": 0,
            "source": "yfinance",
        }
    )
    with caplog.at_level(logging.WARNING):
        validate_ohlcv(flat_df, max_flat_days=5)
    assert "ILLIQ" in caplog.text
    assert "flat-close" in caplog.text


# ---------------------------------------------------------------------------
# ParquetStore tests
# ---------------------------------------------------------------------------


def test_parquet_store_save_load_and_slice(tmp_path: Path) -> None:
    store = ParquetStore(StoreConfig(data_dir=tmp_path))
    df = _make_valid_df("TCS", ["2024-01-02", "2024-01-03", "2024-01-04"])
    path = store.save_symbol("TCS", df)
    assert path == tmp_path / "curated" / "TCS.parquet"
    assert path.exists()
    assert store.latest_date("TCS") == date(2024, 1, 4)

    sliced = store.load_symbol(
        "TCS", start=date(2024, 1, 3), end=date(2024, 1, 4)
    )
    assert len(sliced) == 2
    assert sliced["date"].min().date() == date(2024, 1, 3)

    assert store.load_symbol("NONEXISTENT").empty
    with pytest.raises(ValueError):
        store.save_symbol("INFY", df)


def test_parquet_store_incremental_update_round_trip(tmp_path: Path) -> None:
    store = ParquetStore(StoreConfig(data_dir=tmp_path))
    all_data = {
        "RELIANCE": _make_valid_df(
            "RELIANCE",
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        ),
        "INFY": _make_valid_df(
            "INFY",
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            base_price=1500.0,
        ),
    }
    provider = _RecordingProvider(all_data)
    assert isinstance(provider, DataProvider)

    # First run: full requested window.
    stats1 = store.update_universe(
        provider,
        ["RELIANCE", "INFY"],
        start=date(2024, 1, 2),
        end=date(2024, 1, 3),
    )
    assert len(provider.calls) == 1
    assert provider.calls[0] == (
        ["RELIANCE", "INFY"],
        date(2024, 1, 2),
        date(2024, 1, 3),
    )
    assert stats1["RELIANCE"].total_rows == 2
    assert stats1["INFY"].total_rows == 2

    # Second run: fetches only missing dates after 2024-01-03.
    stats2 = store.update_universe(
        provider,
        ["RELIANCE", "INFY"],
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
    )
    assert len(provider.calls) == 2
    assert provider.calls[1] == (
        ["RELIANCE", "INFY"],
        date(2024, 1, 4),
        date(2024, 1, 5),
    )
    assert stats2["RELIANCE"].fetched_rows == 2
    assert stats2["RELIANCE"].total_rows == 4
    assert stats2["INFY"].latest_date == date(2024, 1, 5)

    # Third run with same end date: zero provider calls.
    stats3 = store.update_universe(
        provider,
        ["RELIANCE", "INFY"],
        start=date(2024, 1, 2),
        end=date(2024, 1, 5),
    )
    assert len(provider.calls) == 2
    assert stats3["RELIANCE"].fetched_rows == 0
    assert stats3["RELIANCE"].total_rows == 4

    universe_df = store.load_universe(["RELIANCE", "INFY"])
    assert len(universe_df) == 8
    assert universe_df["symbol"].tolist()[:4] == ["INFY"] * 4
    assert universe_df["symbol"].tolist()[4:] == ["RELIANCE"] * 4


# ---------------------------------------------------------------------------
# YFinanceProvider (mocked offline) & CLI tests
# ---------------------------------------------------------------------------


def test_yfinance_provider_multiindex_and_missing_ticker(
    caplog: pytest.LogCaptureFixture,
) -> None:
    idx = pd.to_datetime(["2024-01-02", "2024-01-03"]).tz_localize("Asia/Kolkata")
    columns = pd.MultiIndex.from_tuples(
        [
            ("Open", "RELIANCE.NS"),
            ("High", "RELIANCE.NS"),
            ("Low", "RELIANCE.NS"),
            ("Close", "RELIANCE.NS"),
            ("Adj Close", "RELIANCE.NS"),
            ("Volume", "RELIANCE.NS"),
            ("Open", "BADTICKER.NS"),
            ("High", "BADTICKER.NS"),
            ("Low", "BADTICKER.NS"),
            ("Close", "BADTICKER.NS"),
            ("Adj Close", "BADTICKER.NS"),
            ("Volume", "BADTICKER.NS"),
        ]
    )
    mock_raw = pd.DataFrame(
        [
            [
                2500.0,
                2520.0,
                2490.0,
                2510.0,
                2505.0,
                120000,
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
            ],
            [
                2515.0,
                2540.0,
                2510.0,
                2530.0,
                2525.0,
                150000,
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
                float("nan"),
            ],
        ],
        index=idx,
        columns=columns,
    )

    recorded_kwargs: dict[str, object] = {}

    def fake_download(**kwargs):
        recorded_kwargs.update(kwargs)
        return mock_raw

    provider = YFinanceProvider(downloader=fake_download)
    with caplog.at_level(logging.WARNING):
        df = provider.fetch_daily(
            ["RELIANCE", "BADTICKER"],
            start=date(2024, 1, 2),
            end=date(2024, 1, 3),
        )

    assert recorded_kwargs["tickers"] == ["RELIANCE.NS", "BADTICKER.NS"]
    assert recorded_kwargs["end"] == "2024-01-04"
    assert recorded_kwargs["auto_adjust"] is False
    assert df["symbol"].unique().tolist() == ["RELIANCE"]
    assert len(df) == 2
    assert df["source"].unique().tolist() == ["yfinance"]
    assert "BADTICKER" in caplog.text


def test_cli_fetch_smoke_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_fetch_daily(self, symbols, start, end):
        frames = [
            _make_valid_df(sym, ["2024-01-02", "2024-01-03"]) for sym in symbols
        ]
        return pd.concat(frames, ignore_index=True)

    monkeypatch.setattr(YFinanceProvider, "fetch_daily", fake_fetch_daily)
    exit_code = cli_main(
        [
            "fetch",
            "--symbols",
            "RELIANCE",
            "TCS",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-05",
            "--data-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "curated" / "RELIANCE.parquet").exists()
    assert (tmp_path / "curated" / "TCS.parquet").exists()


# ---------------------------------------------------------------------------
# Optional live integration test
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_yfinance_provider_live_integration() -> None:
    provider = YFinanceProvider()
    end = date.today()
    start = end - timedelta(days=35)
    df = provider.fetch_daily(["RELIANCE", "INFY"], start=start, end=end)

    assert not df.empty
    validated = validate_ohlcv(df)
    assert set(validated["symbol"].unique()) == {"RELIANCE", "INFY"}
    assert set(validated["source"].unique()) == {"yfinance"}
    assert len(validated) >= 20
