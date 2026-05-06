"""Simple ML pipeline for filtering pair-trade entries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS: tuple[str, ...] = (
    "zscore",
    "spread_vol",
    "hedge_ratio",
    "pair_corr",
    "sector_match",
    "market_beta",
    "ret_a_10d",
    "ret_b_10d",
)


@dataclass(frozen=True)
class MLTrainingArtifacts:
    model: Pipeline
    train_trades: pd.DataFrame
    test_trades: pd.DataFrame
    predictions: pd.DataFrame
    feature_columns: tuple[str, ...]
    test_period_start: pd.Timestamp


def _prepare_trades(trades: pd.DataFrame) -> pd.DataFrame:
    df = trades.copy()
    if df.empty:
        return df

    for column in ["entry_date", "trade_start", "trade_end", "exit_date"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column])

    for column in FEATURE_COLUMNS:
        if column not in df.columns:
            df[column] = 0.0

    df["profit_label"] = df["profit_label"].astype(int)
    return df.sort_values(["trade_start", "entry_date", "ticker_a", "ticker_b"]).reset_index(drop=True)


def _split_trades_by_period(trades: pd.DataFrame, train_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp] | None:
    if trades.empty:
        return None

    period_counts = trades.groupby("trade_start").size().sort_index()
    if len(period_counts) >= 2:
        cumulative = period_counts.cumsum() / float(len(trades))
        cutoff_index = int(np.searchsorted(cumulative.to_numpy(), train_fraction, side="left"))
        cutoff_index = min(cutoff_index, len(period_counts) - 2)
        cutoff_period = pd.Timestamp(period_counts.index[cutoff_index])
        train = trades.loc[trades["trade_start"] <= cutoff_period].copy()
        test = trades.loc[trades["trade_start"] > cutoff_period].copy()
        if not train.empty and not test.empty:
            return train, test, pd.Timestamp(test["trade_start"].min())

    split_index = max(int(len(trades) * train_fraction), 1)
    split_index = min(split_index, len(trades) - 1)
    train = trades.iloc[:split_index].copy()
    test = trades.iloc[split_index:].copy()
    if train.empty or test.empty:
        return None
    return train, test, pd.Timestamp(test["trade_start"].min())


def _build_model(model_type: str, random_state: int) -> Pipeline:
    normalized = model_type.strip().lower()
    if normalized == "random_forest":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=random_state)),
        ]
    )


def train_profit_filter_model(
    trades: pd.DataFrame,
    model_type: str,
    train_fraction: float,
    random_state: int,
    probability_threshold: float,
) -> MLTrainingArtifacts | None:
    """Train a simple classifier on historical trade outcomes."""
    prepared = _prepare_trades(trades)
    split = _split_trades_by_period(prepared, train_fraction)
    if split is None:
        return None

    train, test, test_period_start = split
    model = _build_model(model_type=model_type, random_state=random_state)

    x_train = train.loc[:, FEATURE_COLUMNS].astype(float).to_numpy()
    y_train = train["profit_label"].astype(int)
    model.fit(x_train, y_train)

    x_test = test.loc[:, FEATURE_COLUMNS].astype(float).to_numpy()
    probabilities = model.predict_proba(x_test)[:, 1]
    predicted = (probabilities >= float(probability_threshold)).astype(int)

    predictions = test.copy()
    predictions["predicted_probability"] = probabilities
    predictions["predicted_label"] = predicted

    return MLTrainingArtifacts(
        model=model,
        train_trades=train,
        test_trades=test,
        predictions=predictions,
        feature_columns=FEATURE_COLUMNS,
        test_period_start=test_period_start,
    )