"""The prequential loop: one pass, in time order, predict before learn.

Gama, Sebastião & Rodrigues (2013) show that for stationary data and a
consistent learner the prequential estimate converges to the same Bayes error
as holdout, so there is no accuracy argument for setting data aside. What the
loop must get right is the ordering, and three rules enforce it:

1. Every configuration runs on the **same single pass**, so their errors are
   paired step by step. Diebold-Mariano and the block bootstrap both depend on
   that pairing.
2. A prediction is made **before** the matching update, and the update only
   happens once the label has matured ``h`` sessions later.
3. Standardisation is **transform-then-update**, so the statistics used on a
   row never include that row.

The learner works on ``y / sigma_20``; every error recorded here is converted
back to the raw log-return first, because the metrics are defined on the raw
scale regardless of what the model trained on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.delay_queue import DelayQueue, PendingSample
from core.normalizer import RunningStandardizer
from features.online_features import OnlineFeatureBuilder
from learners.base import BaseLearner


@dataclass
class RunResult:
    """Everything the metric layer needs, and nothing it has to recompute."""

    predictions: pd.DataFrame            # index timestamp; y_true + one column per config
    update_ms: dict[str, list[float]] = field(default_factory=dict)
    samples_touched: dict[str, int] = field(default_factory=dict)
    stored_samples: dict[str, int] = field(default_factory=dict)
    model_age: pd.Series | None = None   # B2 only, for the ageing plot
    n_skipped_warmup: int = 0
    drift_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    # For the continual-learning matrix: a copy of each learner's parameters at
    # chosen dates, and the samples deliberately withheld from training.
    snapshots: dict = field(default_factory=dict)
    exam_samples: list = field(default_factory=list)

    RESERVED = ("y_true", "price")

    @property
    def config_names(self) -> list[str]:
        return [c for c in self.predictions.columns if c not in self.RESERVED]

    def errors(self, name: str) -> pd.Series:
        return self.predictions["y_true"] - self.predictions[name]


def run_prequential(
    frame: pd.DataFrame,
    learners: dict[str, BaseLearner],
    feature_names: list[str],
    horizon: int,
    eval_start: pd.Timestamp,
    vol_window: int = 20,
    clip_sigma: float = 3.0,
    builder=None,
    learn_from: dict[str, pd.Timestamp] | None = None,
    scale_target: bool = True,
    target_fn=None,
    drift_controllers: dict | None = None,
    snapshot_dates: list | None = None,
    holdout_every: int | None = None,
    freeze_scaling_after: pd.Timestamp | None = None,
) -> RunResult:
    """Run every learner over ``frame`` in one chronological pass.

    Parameters
    ----------
    frame:
        Aligned daily table indexed by timestamp, with ``gold_price``, ``dxy``,
        ``vix`` and ``real_yield``.
    learners:
        Mapping of configuration name to learner. All run on the same pass.
    learn_from:
        Optional per-configuration cut-off. A learner is not updated before its
        timestamp — this is what separates M1b (starts cold in 2009) from M1a
        (burns in from 2003 but is only measured from 2009).
    snapshot_dates:
        Dates at which to record each learner's parameters. Used to build the
        regime-transfer matrix: one snapshot per regime boundary gives "what the
        model knew after regime i".
    holdout_every:
        Score but do **not** learn from every n-th matured sample, and record it
        instead. Those samples become the per-regime exam sets, which is what
        makes a forgetting measurement meaningful — measuring retention on data
        the model trained on would show nothing. Applied identically to every
        configuration, so the comparison stays fair.
    drift_controllers:
        Optional per-configuration drift controller. Each learner owns its own,
        because drift in one learner's error stream says nothing about another's.
        On a confirmed drift the learner's ``on_drift`` hook fires and the
        controller is reset.
    freeze_scaling_after:
        Stop updating the feature standardiser after this date (round 22). The
        running statistics keep drifting otherwise — volatility levels of the
        pit era, 2008 and 2020 all move them — so the same raw value maps to a
        different input as years pass and the weights already learned go stale.
        Frozen at the end of the pretrain window, the scaling is still causal.
    target_fn:
        Override for the label. Receives ``(frame, j, i)`` where ``j`` is the
        emitting step and ``i`` the maturing step, and returns the raw target.
        Defaults to the log-return ``ln(P_i / P_j)``; the volatility task passes
        its own.
    """
    learn_from = learn_from or {}
    drift_controllers = drift_controllers or {}
    drift_rows: list[dict] = []
    snapshot_dates = sorted(pd.Timestamp(d) for d in (snapshot_dates or []))
    snapshots: dict[str, dict] = {name: {} for name in learners}
    exam_samples: list[dict] = []
    next_snapshot = 0
    builder = builder or OnlineFeatureBuilder(feature_names, vol_window=vol_window)
    n_features = len(builder.names)
    standardizer = RunningStandardizer(n_features, clip_sigma=clip_sigma)
    queue = DelayQueue(horizon)

    prices = frame["gold_price"].to_numpy(dtype=float)
    timestamps = frame.index

    records: list[dict] = []
    update_ms: dict[str, list[float]] = {name: [] for name in learners}
    ages: list[tuple[pd.Timestamp, int]] = []
    n_skipped = 0

    def default_target(j: int, i: int) -> float:
        return float(np.log(prices[i] / prices[j]))

    label_of = target_fn or (lambda _frame, j, i: default_target(j, i))

    for step, (timestamp, row) in enumerate(frame.iterrows()):
        builder.update(row)

        # --- 1. retire whatever matured at this step -------------------------
        matured = queue.pop_matured(step)
        if matured is not None:
            y_raw = label_of(frame, matured.step, step)
            sigma = matured.volatility if matured.volatility > 1e-12 else 1.0
            y_scaled = y_raw / sigma if scale_target else y_raw

            # Withheld sample: it is scored, recorded as exam data, and never
            # learned from by anyone.
            is_holdout = (
                holdout_every is not None and matured.step % holdout_every == 0
            )
            if is_holdout:
                exam_samples.append({
                    "timestamp": matured.timestamp,
                    "features": matured.features,
                    "y_scaled": y_scaled,
                    "y_raw": y_raw,
                })

            record = {
                "timestamp": matured.timestamp,
                "y_true": y_raw,
                "price": matured.price,   # P_t at emission, needed for MAE in USD
            }
            for name, learner in learners.items():
                y_hat_scaled = matured.predictions[name]
                record[name] = y_hat_scaled * sigma if scale_target else y_hat_scaled

                if is_holdout:
                    continue
                if timestamps[matured.step] < learn_from.get(name, timestamps[0]):
                    continue
                start = time.perf_counter()
                learner.learn(matured.features, y_scaled)
                update_ms[name].append((time.perf_counter() - start) * 1000.0)

                controller = drift_controllers.get(name)
                if controller is not None:
                    # RAW-scale error, not the scaled one. Dividing the target
                    # by sigma_20 is what makes it learnable, but it also
                    # normalises away volatility regimes - which is precisely
                    # what a detector watching |e| is looking for. Feeding it
                    # the scaled error makes the stream stationary by
                    # construction and the detector goes permanently silent.
                    error = y_raw - record[name]
                    state = controller.observe_error(error, step, matured.timestamp)
                    if state.value == "drift":
                        action = learner.on_drift()
                        controller.acknowledge(action)
                        drift_rows.append({
                            "timestamp": matured.timestamp, "config": name,
                            "detector": controller.events[-1].detector,
                            "level": "drift", "action": action,
                        })

            if matured.in_eval:
                records.append(record)

            b2 = learners.get("B2")
            if b2 is not None and hasattr(b2, "model_age"):
                ages.append((matured.timestamp, b2.model_age))

        # --- 2. emit a fresh forecast ---------------------------------------
        if not builder.ready():
            n_skipped += 1
            continue

        x_raw = builder.build()
        x = standardizer.transform(x_raw)   # transform BEFORE update: no self-peek
        if freeze_scaling_after is None or timestamp < freeze_scaling_after:
            standardizer.update(x_raw)

        sample = PendingSample(
            step=step,
            timestamp=timestamp,
            features=x,
            price=float(row["gold_price"]),
            volatility=builder.target_volatility,
            in_eval=timestamp >= eval_start,
        )
        for name, learner in learners.items():
            sample.predictions[name] = learner.predict(x)
            controller = drift_controllers.get(name)
            if controller is not None:
                # Label-free tier: runs at emission time, can only pre-arm.
                before = len(controller.events)
                controller.observe_features(x, step, timestamp)
                if len(controller.events) > before:
                    event = controller.events[-1]
                    drift_rows.append({
                        "timestamp": timestamp, "config": name,
                        "detector": event.detector, "level": "warning", "action": "",
                    })
        queue.push(sample)

        while next_snapshot < len(snapshot_dates) and timestamp >= snapshot_dates[next_snapshot]:
            marker = snapshot_dates[next_snapshot]
            for name, learner in learners.items():
                getter = getattr(learner, "get_state", None)
                if getter is not None:
                    snapshots[name][marker] = getter()
            next_snapshot += 1

    predictions = pd.DataFrame.from_records(records)
    if not predictions.empty:
        predictions = predictions.set_index("timestamp").sort_index()

    return RunResult(
        predictions=predictions,
        update_ms=update_ms,
        samples_touched={n: l.samples_touched for n, l in learners.items()},
        stored_samples={n: l.stored_samples for n, l in learners.items()},
        model_age=(
            pd.Series(dict(ages)).sort_index() if ages else None
        ),
        n_skipped_warmup=n_skipped,
        drift_events=pd.DataFrame(drift_rows),
        snapshots=snapshots,
        exam_samples=exam_samples,
    )
