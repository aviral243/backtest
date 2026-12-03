"""Configuration dataclasses, paths, cost defaults, split dates, and universes."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

DATA_DIR_ENV_VAR = "STRATBT_DATA_DIR"
DEFAULT_DATA_DIR = "data"
DEFAULT_ROUND_TRIP_BPS = 30.0
DEFAULT_HOLDOUT_YEARS = 2

# 12 liquid NSE large-cap names across sectors for quick smoke testing.
STARTER_UNIVERSE: tuple[str, ...] = (
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "INFY",
    "ICICIBANK",
    "HINDUNILVR",
    "ITC",
    "SBIN",
    "BHARTIARTL",
    "LT",
    "AXISBANK",
    "KOTAKBANK",
)

# Nifty 50 constituent symbols (snapshot post-September 2026 review).
NIFTY50_UNIVERSE: tuple[str, ...] = (
    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BEL",
    "BHARTIARTL",
    "BSE",
    "CIPLA",
    "COALINDIA",
    "DRREDDY",
    "EICHERMOT",
    "ETERNAL",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HINDALCO",
    "HINDUNILVR",
    "ICICIBANK",
    "INDIGO",
    "INFY",
    "ITC",
    "JIOFIN",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "MAXHEALTH",
    "NESTLEIND",
    "NTPC",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBILIFE",
    "SBIN",
    "SHRIRAMFIN",
    "SUNPHARMA",
    "TATACONSUM",
    "TATASTEEL",
    "TCS",
    "TECHM",
    "TITAN",
    "TMPV",
    "TRENT",
    "ULTRACEMCO",
)

UNIVERSES: dict[str, tuple[str, ...]] = {
    "starter": STARTER_UNIVERSE,
    "nifty50": NIFTY50_UNIVERSE,
}


def subtract_years(anchor: date, years: int) -> date:
    """Subtract calendar years safely, clamping Feb 29 to Feb 28 on non-leap years."""
    if years < 0:
        raise ValueError(f"years must be >= 0, got {years}")
    target_year = anchor.year - years
    try:
        return anchor.replace(year=target_year)
    except ValueError:
        return anchor.replace(year=target_year, day=28)


def get_universe(name: str) -> list[str]:
    """Return a mutable list of NSE symbols for a named universe."""
    key = name.strip().lower()
    if key not in UNIVERSES:
        valid = ", ".join(sorted(UNIVERSES))
        raise ValueError(f"Unknown universe {name!r}; expected one of: {valid}")
    return list(UNIVERSES[key])


@dataclass(frozen=True)
class StoreConfig:
    """Filesystem locations for raw and curated local market data."""

    data_dir: Path = Path(DEFAULT_DATA_DIR)

    def __post_init__(self) -> None:
        if isinstance(self.data_dir, str):
            object.__setattr__(self, "data_dir", Path(self.data_dir))

    @property
    def raw_dir(self) -> Path:
        """Directory holding untouched vendor downloads."""
        return self.data_dir / "raw"

    @property
    def curated_dir(self) -> Path:
        """Directory holding validated canonical Parquet files."""
        return self.data_dir / "curated"

    @classmethod
    def from_env(cls, data_dir: str | Path | None = None) -> StoreConfig:
        """Resolve data root from explicit override or STRATBT_DATA_DIR env var."""
        raw_path = (
            data_dir
            if data_dir is not None
            else os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR)
        )
        return cls(data_dir=Path(raw_path).expanduser())


@dataclass(frozen=True)
class SplitConfig:
    """Train/holdout split keeping the most recent N years untouched."""

    holdout_years: int = DEFAULT_HOLDOUT_YEARS
    holdout_start: date = field(
        default_factory=lambda: subtract_years(date.today(), DEFAULT_HOLDOUT_YEARS)
    )

    def __post_init__(self) -> None:
        if self.holdout_years < 1:
            raise ValueError(f"holdout_years must be >= 1, got {self.holdout_years}")

    @property
    def train_end(self) -> date:
        """Last inclusive calendar date in the training window."""
        return self.holdout_start - timedelta(days=1)

    @classmethod
    def from_as_of(
        cls,
        as_of: date,
        holdout_years: int = DEFAULT_HOLDOUT_YEARS,
    ) -> SplitConfig:
        """Construct a deterministic split relative to an explicit reference date."""
        return cls(
            holdout_years=holdout_years,
            holdout_start=subtract_years(as_of, holdout_years),
        )


@dataclass(frozen=True)
class CostConfig:
    """NSE equity delivery friction configuration."""

    round_trip_bps: float = DEFAULT_ROUND_TRIP_BPS

    def __post_init__(self) -> None:
        if self.round_trip_bps <= 0:
            raise ValueError(
                f"round_trip_bps must be positive (NSE delivery default is 30 bps), "
                f"got {self.round_trip_bps}"
            )


@dataclass(frozen=True)
class StratbtConfig:
    """Top-level configuration bundle for stratbt research runs."""

    store: StoreConfig = field(default_factory=StoreConfig.from_env)
    split: SplitConfig = field(default_factory=SplitConfig)
    cost: CostConfig = field(default_factory=CostConfig)
