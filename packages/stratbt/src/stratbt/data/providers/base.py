"""DataProvider Protocol defining the canonical EOD data fetch contract."""

from datetime import date
from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class DataProvider(Protocol):
    name: str

    def fetch_daily(
        self,
        symbols: list[str],
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Return a DataFrame strictly matching the canonical EOD schema."""
        ...
