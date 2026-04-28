"""Small smoke tests for core math."""

from __future__ import annotations

import pandas as pd

from pairs_trading.research.cointegration import compute_spread


def test_compute_spread_shape() -> None:
    y = pd.Series([1.0, 2.0, 3.0])
    x = pd.Series([0.5, 1.0, 1.5])
    spread = compute_spread(y, x, hedge_ratio=2.0, intercept=0.0)
    assert len(spread) == 3
    assert spread.iloc[0] == 0.0
