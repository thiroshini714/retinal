"""Small shared helpers."""

from __future__ import annotations

import pandas as pd


def sample_per_group(frame: pd.DataFrame, column: str, n: int, seed: int) -> pd.DataFrame:
    """Up to ``n`` random rows per value of ``column`` (keeps every column; pandas-version independent)."""
    parts = [g.sample(n=min(n, len(g)), random_state=seed) for _, g in frame.groupby(column, sort=True)]
    return pd.concat(parts) if parts else frame.iloc[0:0]
