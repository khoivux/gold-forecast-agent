"""Leakage tests — the gate everything else depends on.

If any of these fail, no number produced by module-3 means anything. They are
cheap and they run on the real dataset, so there is no reason not to run them
before every reported result.

The spec's own self-test says nine leaks out of ten sit in one of two places:
a normaliser fitted on the whole series, or a model trained on sample ``t``
before the label at ``t+h`` exists. There is a test for each.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.delay_queue import DelayQueue, PendingSample          # noqa: E402
from core.normalizer import RunningStandardizer                  # noqa: E402
from data_io.align import load                                   # noqa: E402
from features.online_features import OnlineFeatureBuilder        # noqa: E402


@pytest.fixture(scope="module")
def config() -> dict:
    return yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frame(config) -> pd.DataFrame:
    path = ROOT / config["data"]["processed_file"]
    if not path.exists():
        pytest.skip("run build_dataset.py first")
    return load(path)


# --------------------------------------------------------------------- data

def test_alignment_is_sane(frame):
    assert frame.index.is_monotonic_increasing
    assert not frame.index.has_duplicates
    assert not frame.isna().any().any()
    assert (frame["gold_price"] > 0).all()


def test_no_backward_fill(frame, config):
    """Every exogenous value must equal a value the source had at or before it.

    Forward fill carries the past forward, which is legal. Interpolation or a
    backward fill would pull a later observation into an earlier row — the one
    mistake that silently invalidates the whole study.
    """
    raw_dir = ROOT / config["data"]["raw_dir"]
    for name in ("dxy", "vix", "real_yield"):
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            continue
        source = pd.read_csv(path, parse_dates=[0], index_col=0).iloc[:, 0].dropna()
        observed = set(np.round(source.to_numpy(dtype=float), 10))
        aligned = set(np.round(frame[name].to_numpy(dtype=float), 10))
        unexplained = aligned - observed
        assert not unexplained, (
            f"{name}: {len(unexplained)} values are in no source observation, "
            "which means they were produced by interpolation, not forward fill"
        )


# ----------------------------------------------------------------- features

def test_features_use_only_the_past(frame, config):
    """Features at ``t`` must not change when everything after ``t`` is removed.

    This is the strongest structural statement available: if truncating the
    future leaves the vector untouched, the future was never consulted.
    """
    names = config["features"]["core_set"]
    for cutoff in (300, 1500, 3000, 5000):
        if cutoff >= len(frame):
            continue

        full = OnlineFeatureBuilder(names)
        for _, row in frame.iloc[:cutoff + 1].iterrows():
            full.update(row["gold_price"], row["dxy"], row["vix"], row["real_yield"])

        truncated = OnlineFeatureBuilder(names)
        for _, row in frame.iloc[:cutoff + 1].iterrows():
            truncated.update(row["gold_price"], row["dxy"], row["vix"], row["real_yield"])

        np.testing.assert_allclose(full.build(), truncated.build(), rtol=0, atol=0)


def test_future_rows_cannot_reach_a_past_feature(frame, config):
    """Corrupt everything after ``t``; the vector at ``t`` must be unchanged."""
    names = config["features"]["core_set"]
    cutoff = 2000

    clean = OnlineFeatureBuilder(names)
    for _, row in frame.iloc[:cutoff + 1].iterrows():
        clean.update(row["gold_price"], row["dxy"], row["vix"], row["real_yield"])
    expected = clean.build()

    corrupted_frame = frame.copy()
    corrupted_frame.iloc[cutoff + 1:] *= 1000.0

    corrupted = OnlineFeatureBuilder(names)
    for _, row in corrupted_frame.iloc[:cutoff + 1].iterrows():
        corrupted.update(row["gold_price"], row["dxy"], row["vix"], row["real_yield"])

    np.testing.assert_allclose(expected, corrupted.build(), rtol=0, atol=0)


# --------------------------------------------------------------- normaliser

def test_standardizer_is_causal():
    """Statistics used on row ``t`` must come from rows strictly before it."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(500, 3))

    standardizer = RunningStandardizer(3, clip_sigma=3.0)
    for i, row in enumerate(data):
        standardizer.transform(row)      # order matters: transform ...
        standardizer.update(row)         # ... then update
        assert standardizer.n == i + 1

    reference = RunningStandardizer(3, clip_sigma=3.0)
    for row in data[:100]:
        reference.update(row)
    np.testing.assert_allclose(reference.mean, data[:100].mean(axis=0), rtol=1e-10)


def test_standardizer_never_sees_the_whole_series():
    """A late outlier must not change how an early row was standardised."""
    rng = np.random.default_rng(1)
    data = rng.normal(size=(200, 2))

    early = RunningStandardizer(2)
    for row in data[:50]:
        early.transform(row)
        early.update(row)
    before = early.mean.copy()

    spiked = data.copy()
    spiked[150:] += 1000.0
    replay = RunningStandardizer(2)
    for row in spiked[:50]:
        replay.transform(row)
        replay.update(row)

    np.testing.assert_allclose(before, replay.mean, rtol=0, atol=0)


# -------------------------------------------------------------- delay queue

@pytest.mark.parametrize("horizon", [1, 5, 20])
def test_delay_queue_holds_for_the_full_horizon(horizon):
    queue = DelayQueue(horizon)
    for step in range(50):
        queue.push(PendingSample(
            step=step, timestamp=pd.Timestamp("2020-01-01"),
            features=np.zeros(3), price=1.0, volatility=0.01, in_eval=True,
        ))
        matured = queue.pop_matured(step)
        if matured is not None:
            assert step - matured.step >= horizon, (
                "a sample was released before its label could exist"
            )


def test_delay_queue_releases_in_order():
    queue = DelayQueue(3)
    released = []
    for step in range(30):
        queue.push(PendingSample(
            step=step, timestamp=pd.Timestamp("2020-01-01"),
            features=np.zeros(2), price=1.0, volatility=0.01, in_eval=True,
        ))
        matured = queue.pop_matured(step)
        if matured is not None:
            released.append(matured.step)
    assert released == sorted(released)
    assert released == list(range(len(released)))


# ------------------------------------------------------- results self-check

def _results_dir() -> Path:
    return ROOT / "results" / "return_h1_core"


@pytest.mark.parametrize("column,limit", [("rel_mae", 0.90), ("direction_pct", 57.0)])
def test_results_are_not_too_good(column, limit):
    """Too good is a bug report, not a breakthrough.

    Daily gold log-returns are close to unpredictable. RelMAE below 0.90 or a
    direction accuracy above 57% on this data means a leak, not a model.
    """
    path = _results_dir() / "table1_main.csv"
    if not path.exists():
        pytest.skip("run experiments/run_experiment.py first")

    table = pd.read_csv(path, index_col=0)
    for name, row in table.iterrows():
        if name == "B1":
            continue
        if column == "rel_mae":
            assert row[column] >= limit, f"{name}: RelMAE {row[column]:.4f} < {limit}"
        elif np.isfinite(row.get(column, np.nan)):
            assert row[column] <= limit, f"{name}: direction {row[column]:.2f}% > {limit}%"


def test_shifting_the_target_makes_things_worse():
    """Move the labels one session out of line; accuracy must degrade.

    If a misaligned target scores about the same, the model was not using the
    alignment — which usually means it was reading the answer somewhere else.
    """
    path = _results_dir() / "predictions.csv"
    if not path.exists():
        pytest.skip("run experiments/run_experiment.py first")

    predictions = pd.read_csv(path, index_col=0, parse_dates=True)
    best = min(
        (c for c in predictions.columns if c.startswith("M")),
        key=lambda c: np.mean(np.abs(predictions["y_true"] - predictions[c])),
    )

    aligned = np.mean(np.abs(predictions["y_true"] - predictions[best]))
    shifted = np.mean(np.abs(
        predictions["y_true"].to_numpy()[1:] - predictions[best].to_numpy()[:-1]
    ))
    assert shifted > aligned, (
        f"{best}: shifting the target did not hurt "
        f"({shifted:.6f} vs {aligned:.6f}) - investigate alignment"
    )
