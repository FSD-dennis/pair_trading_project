"""Backtrader pair strategy.

The strategy trades one pair over one forward period. It receives hedge ratio
estimated before the trade period. Rolling mean/std are calculated from prior
spread observations only, then the current spread is appended after trading logic.
"""

from __future__ import annotations

from collections import deque

import backtrader as bt
import numpy as np


class PairTradingStrategy(bt.Strategy):
    params = dict(
        ticker_a=None,
        ticker_b=None,
        trade_start=None,
        trade_end=None,
        hedge_ratio=1.0,
        intercept=0.0,
        lookback=60,
        entry_z=2.0,
        exit_z=0.0,
        stop_z=4.0,
        allocation=0.95,
        market_ticker="SPY",
        sector_match=0,
        ml_model=None,
        ml_feature_columns=(),
        ml_probability_threshold=0.5,
        use_ml_filter=False,
        printlog=False,
    )

    def __init__(self) -> None:
        if len(self.datas) < 2:
            raise ValueError("PairTradingStrategy requires at least two data feeds.")

        self.data_a = self.datas[0]
        self.data_b = self.datas[1]
        self.market_data = self.datas[2] if len(self.datas) > 2 else None
        self.spreads: deque[float] = deque(maxlen=int(self.p.lookback))
        self.position_state = 0  # 0 flat, +1 long spread, -1 short spread
        self.order_refs = []
        self.trade_rows = []
        self.completed_trades = []
        self.current_trade: dict[str, object] | None = None

    def log(self, txt: str) -> None:
        if self.p.printlog:
            dt = self.datas[0].datetime.date(0).isoformat()
            print(f"{dt} {txt}")

    def _current_spread(self) -> float:
        price_a = float(self.data_a.close[0])
        price_b = float(self.data_b.close[0])
        return np.log(price_a) - float(self.p.intercept) - float(self.p.hedge_ratio) * np.log(price_b)

    @staticmethod
    def _line_array(line, size: int) -> np.ndarray:
        values = line.get(size=size)
        if not values:
            return np.array([], dtype=float)
        return np.asarray(values, dtype=float)

    def _market_close_array(self, size: int) -> np.ndarray:
        if self.market_data is not None:
            return self._line_array(self.market_data.close, size)
        if str(self.p.ticker_a) == str(self.p.market_ticker):
            return self._line_array(self.data_a.close, size)
        if str(self.p.ticker_b) == str(self.p.market_ticker):
            return self._line_array(self.data_b.close, size)
        return np.array([], dtype=float)

    @staticmethod
    def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
        if len(x) < 2 or len(y) < 2:
            return 0.0
        if float(np.std(x, ddof=1)) == 0.0 or float(np.std(y, ddof=1)) == 0.0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    @staticmethod
    def _safe_beta(x: np.ndarray, market: np.ndarray) -> float:
        if len(x) < 2 or len(market) < 2:
            return 0.0
        market_var = float(np.var(market, ddof=1))
        if market_var <= 0.0 or not np.isfinite(market_var):
            return 0.0
        covariance = float(np.cov(x, market, ddof=1)[0, 1])
        return covariance / market_var if np.isfinite(covariance) else 0.0

    def _build_trade_features(self, zscore: float) -> dict[str, float]:
        spread_history = np.asarray(self.spreads, dtype=float)
        spread_window = spread_history[-20:] if len(spread_history) >= 20 else spread_history
        spread_vol = 0.0
        if len(spread_window) >= 2:
            spread_vol = float(np.std(spread_window, ddof=1))

        closes_a = self._line_array(self.data_a.close, 61)
        closes_b = self._line_array(self.data_b.close, 61)
        returns_a = np.diff(np.log(closes_a)) if len(closes_a) >= 2 else np.array([], dtype=float)
        returns_b = np.diff(np.log(closes_b)) if len(closes_b) >= 2 else np.array([], dtype=float)

        pair_corr = self._safe_corr(returns_a[-60:], returns_b[-60:])

        ret_a_10d = 0.0
        ret_b_10d = 0.0
        if len(closes_a) >= 11 and closes_a[-11] > 0:
            ret_a_10d = float(closes_a[-1] / closes_a[-11] - 1.0)
        if len(closes_b) >= 11 and closes_b[-11] > 0:
            ret_b_10d = float(closes_b[-1] / closes_b[-11] - 1.0)

        market_closes = self._market_close_array(61)
        market_returns = np.diff(np.log(market_closes)) if len(market_closes) >= 2 else np.array([], dtype=float)
        spread_returns = returns_a[-60:] - float(self.p.hedge_ratio) * returns_b[-60:]
        aligned = min(len(spread_returns), len(market_returns))
        market_beta = 0.0
        if aligned >= 2:
            market_beta = self._safe_beta(spread_returns[-aligned:], market_returns[-aligned:])

        return {
            "zscore": float(zscore),
            "spread_vol": float(spread_vol),
            "hedge_ratio": float(self.p.hedge_ratio),
            "pair_corr": float(pair_corr),
            "sector_match": float(int(self.p.sector_match)),
            "market_beta": float(market_beta),
            "ret_a_10d": float(ret_a_10d),
            "ret_b_10d": float(ret_b_10d),
        }

    def _predict_profit_probability(self, features: dict[str, float]) -> float:
        model = self.p.ml_model
        columns = list(self.p.ml_feature_columns)
        if model is None or not columns:
            return 1.0

        row = np.asarray([[float(features.get(col, 0.0)) for col in columns]], dtype=float)
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(row)[0, 1])
            return probability if np.isfinite(probability) else 0.0
        prediction = float(model.predict(row)[0])
        return prediction if np.isfinite(prediction) else 0.0

    def _start_trade_record(
        self,
        signal: str,
        zscore: float,
        features: dict[str, float],
        predicted_probability: float,
    ) -> None:
        self.current_trade = {
            "entry_date": self.datas[0].datetime.date(0).isoformat(),
            "trade_start": self.p.trade_start,
            "trade_end": self.p.trade_end,
            "ticker_a": self.p.ticker_a,
            "ticker_b": self.p.ticker_b,
            "entry_signal": signal,
            "entry_zscore": float(zscore),
            "entry_portfolio_value": float(self.broker.getvalue()),
            "predicted_profit_probability": float(predicted_probability),
            **features,
        }

    def _close_trade_record(self, zscore: float | None, signal: str) -> None:
        if self.current_trade is None:
            return

        profit = float(self.broker.getvalue()) - float(self.current_trade["entry_portfolio_value"])
        trade_row = {
            **self.current_trade,
            "exit_date": self.datas[0].datetime.date(0).isoformat(),
            "exit_signal": signal,
            "exit_zscore": float(zscore) if zscore is not None and np.isfinite(zscore) else np.nan,
            "profit": float(profit),
            "profit_label": int(profit > 0.0),
        }
        self.completed_trades.append(trade_row)
        self.current_trade = None

    def _target_sizes(self, long_spread: bool) -> tuple[int, int]:
        """Return dollar-neutral target sizes for A and B.

        Long spread = long A, short B.
        Short spread = short A, long B.

        Capital is split by pair leg notional. B leg is scaled by hedge ratio.
        """
        value = float(self.broker.getvalue())
        pair_capital = value * float(self.p.allocation)
        half_capital = pair_capital / 2.0

        price_a = float(self.data_a.close[0])
        price_b = float(self.data_b.close[0])
        beta = abs(float(self.p.hedge_ratio))

        size_a = max(int(half_capital / price_a), 0)
        size_b = max(int((half_capital * beta) / price_b), 0)

        if long_spread:
            return size_a, -size_b
        return -size_a, size_b

    def _record_signal(self, zscore: float, signal: str) -> None:
        self.trade_rows.append(
            {
                "date": self.datas[0].datetime.date(0).isoformat(),
                "ticker_a": self.p.ticker_a,
                "ticker_b": self.p.ticker_b,
                "signal": signal,
                "zscore": zscore,
                "portfolio_value": float(self.broker.getvalue()),
                "cash": float(self.broker.getcash()),
            }
        )

    def next(self) -> None:
        spread = self._current_spread()

        # Warm-up: append current spread only after skipping trading.
        if len(self.spreads) < int(self.p.lookback):
            self.spreads.append(spread)
            return

        mean = float(np.mean(self.spreads))
        std = float(np.std(self.spreads, ddof=1))
        if std <= 0 or not np.isfinite(std):
            self.spreads.append(spread)
            return

        zscore = (spread - mean) / std

        if self.position_state == 0:
            if zscore > float(self.p.entry_z):
                signal = "ENTER_SHORT_SPREAD"
                features = self._build_trade_features(zscore)
                predicted_probability = self._predict_profit_probability(features)
                if not self.p.use_ml_filter or predicted_probability >= float(self.p.ml_probability_threshold):
                    size_a, size_b = self._target_sizes(long_spread=False)
                    self.order_target_size(self.data_a, size_a)
                    self.order_target_size(self.data_b, size_b)
                    self.position_state = -1
                    self._record_signal(zscore, signal)
                    self._start_trade_record(signal, zscore, features, predicted_probability)
            elif zscore < -float(self.p.entry_z):
                signal = "ENTER_LONG_SPREAD"
                features = self._build_trade_features(zscore)
                predicted_probability = self._predict_profit_probability(features)
                if not self.p.use_ml_filter or predicted_probability >= float(self.p.ml_probability_threshold):
                    size_a, size_b = self._target_sizes(long_spread=True)
                    self.order_target_size(self.data_a, size_a)
                    self.order_target_size(self.data_b, size_b)
                    self.position_state = 1
                    self._record_signal(zscore, signal)
                    self._start_trade_record(signal, zscore, features, predicted_probability)

        elif self.position_state == 1:
            if zscore >= float(self.p.exit_z) or abs(zscore) >= float(self.p.stop_z):
                self.order_target_size(self.data_a, 0)
                self.order_target_size(self.data_b, 0)
                self.position_state = 0
                self._record_signal(zscore, "EXIT_LONG_SPREAD")
                self._close_trade_record(zscore, "EXIT_LONG_SPREAD")

        elif self.position_state == -1:
            if zscore <= -float(self.p.exit_z) or abs(zscore) >= float(self.p.stop_z):
                self.order_target_size(self.data_a, 0)
                self.order_target_size(self.data_b, 0)
                self.position_state = 0
                self._record_signal(zscore, "EXIT_SHORT_SPREAD")
                self._close_trade_record(zscore, "EXIT_SHORT_SPREAD")

        # Important: append after signal logic, so today's spread is not used
        # to calculate today's threshold.
        self.spreads.append(spread)

    def stop(self) -> None:
        self._close_trade_record(None, "FORCED_EXIT_END_OF_PERIOD")
        self.order_target_size(self.data_a, 0)
        self.order_target_size(self.data_b, 0)
