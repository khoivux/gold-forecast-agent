"""The 8x8 regime matrix — the core deliverable of the continual-learning chapter.

Everything so far has measured *accuracy over time*. That cannot answer the
question continual learning actually poses: when the model adapts to a new
market regime, how much of the old one does it keep?

The construction is the standard one from the continual-learning literature
(Lopez-Paz & Ranzato, 2017), applied to market regimes instead of vision tasks:

* The eight regimes are fixed in the config, chosen before any result was seen.
* A tenth of every session is **withheld from training** and kept as that
  regime's exam set. Measuring retention on data the model trained on would
  show nothing.
* The model's parameters are snapshotted at each regime boundary.
* Snapshot ``i`` is then scored on the exam set of every regime ``j``, giving an
  8x8 matrix ``R[i][j]``.

Read it like this:

* **diagonal** — how well the model did on the regime it had just finished
* **below the diagonal** — what it still remembers of earlier regimes
* **above the diagonal** — how it would have done on regimes it has not seen

From the matrix come three numbers:

``BWT``  mean over old regimes of ``R[last][j] - R[j][j]``. Negative means the
         model got worse on regimes it had already learned: forgetting.
``FWT``  mean over future regimes of ``R[j-1][j]``, relative to the baseline:
         how much of a new regime is already covered by what came before.
``Forgetting``  worst drop on each old regime, averaged.

All scores are RelMAE against the same persistence baseline, so 1.0 means "no
better than doing nothing" and lower is better. Because lower is better, a
*positive* difference is a degradation — the sign convention is flipped from
the accuracy-based version in the literature, and is stated on every output.

    python experiments/regime_matrix.py
    python experiments/regime_matrix.py volatility
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.continual_learner import ContinualLearner             # noqa: E402
from continual.drift import build_controller                         # noqa: E402
from continual.replay import SegmentedReplayBuffer                   # noqa: E402
from core.prequential import run_prequential                         # noqa: E402
from data_io.align import load                                       # noqa: E402
from features.online_features import OnlineFeatureBuilder, VOLATILITY_FEATURES  # noqa: E402
from learners.base import ZeroForecast                               # noqa: E402
from learners.calibration import ShrinkageCalibrator                 # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402

HOLDOUT_EVERY = 10          # one session in ten is withheld and becomes exam data
MIN_EXAM = 25               # below this an exam set is too small to mean anything


def regime_of(timestamp: pd.Timestamp, regimes: list[dict]) -> int | None:
    for regime in regimes:
        start = pd.Timestamp(regime["start"])
        end = pd.Timestamp(regime["end"]) if regime["end"] else pd.Timestamp.max
        if start <= timestamp <= end:
            return regime["id"]
    return None


def score(state, features: np.ndarray, labels: np.ndarray,
          baseline: np.ndarray) -> float:
    """RelMAE of a snapshot on one exam set, against the zero forecast."""
    if state is None or len(labels) == 0:
        return float("nan")
    coef, intercept = state
    predictions = features @ coef + intercept
    denominator = float(np.mean(np.abs(labels - baseline)))
    if denominator <= 0:
        return float("nan")
    return float(np.mean(np.abs(labels - predictions)) / denominator)


def main() -> None:
    task = sys.argv[1] if len(sys.argv) > 1 else "return"
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    task_cfg = config["tasks"][task]
    kind = task_cfg["learner"]
    config["learner"] = dict(config["learner"])
    config["learner"]["params"] = dict(config["learner"]["params"])
    config["learner"]["params"][kind] = dict(task_cfg["params"])

    names = (config["features"]["full_set"] + list(VOLATILITY_FEATURES)
             if task_cfg.get("features") == "vol"
             else config["features"][f"{task_cfg.get('features', 'core')}_set"])

    target_fn, scale_target = None, True
    horizon = task_cfg.get("horizon") or config["target"]["horizon"]
    if task == "volatility":
        from experiments.run_experiment import volatility_target
        horizon = config["target"]["aux_task"]["window"]
        target_fn = volatility_target(horizon)
        scale_target = False
    calibrate = bool(task_cfg.get("calibrate", False))

    frame = load(ROOT / config["data"]["processed_file"])
    regimes = config["regimes"]
    schema = build_schema(names)

    # Snapshot at the END of each regime: the last session before the next one.
    boundaries = [pd.Timestamp(r["start"]) - pd.Timedelta(days=1) for r in regimes[1:]]
    boundaries.append(frame.index[-1])

    def build(name: str):
        learner = make_learner(kind, schema, config, name)
        return ShrinkageCalibrator(
            learner, alpha=config["metrics"]["fading_alpha"], name=name
        ) if calibrate else learner

    # M1a: plain online. M3: the same learner plus replay and the promotion gate.
    cl_cfg = config["continual"]
    buffer = SegmentedReplayBuffer(**cl_cfg["replay_buffer"])
    m3 = ContinualLearner(
        factory=lambda nm: make_learner(kind, schema, config, nm),
        seed_weights=seed_linear_weights, buffer=buffer, name="M3",
        recent_window=cl_cfg["recent_window"], replay_samples=cl_cfg["replay_samples"],
        delta=cl_cfg["delta"], epsilon=cl_cfg["epsilon"],
        shadow_bars=cl_cfg["shadow_bars"], huber_delta=config["learner"]["huber_delta"],
    )
    learners = {"B1": ZeroForecast("B1"), "M1a": build("M1a"), "M3": m3}

    pretrain = frame.loc[frame.index <= pd.Timestamp(config["split"]["pretrain_end"])]
    if target_fn is None:
        raw = np.diff(np.log(pretrain["gold_price"].to_numpy(dtype=float)))
    else:
        raw = np.array([target_fn(pretrain, j, j + horizon)
                        for j in range(len(pretrain) - horizon)])
    controllers = {n: build_controller(config, len(names), float(3.0 * np.std(raw)))
                   for n in learners if n != "B1"}

    print(f"Task {task}, horizon {horizon}, {len(names)} feature")
    print(f"Giu rieng 1/{HOLDOUT_EVERY} so phien lam tap thi, khong cho hoc")
    print(f"Chup trang thai tai {len(boundaries)} ranh gioi che do\n")

    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(config["split"]["eval_start"]),
        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from={n: frame.index[0] for n in learners},
        scale_target=scale_target, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=config["target"]["vol_window"]),
        drift_controllers=controllers,
        snapshot_dates=boundaries, holdout_every=HOLDOUT_EVERY,
    )

    # --- group the withheld samples by regime --------------------------------
    exams: dict[int, dict] = {}
    for sample in result.exam_samples:
        rid = regime_of(sample["timestamp"], regimes)
        if rid is None:
            continue
        bucket = exams.setdefault(rid, {"X": [], "y": []})
        bucket["X"].append(sample["features"])
        bucket["y"].append(sample["y_scaled"])
    for rid, bucket in exams.items():
        bucket["X"] = np.vstack(bucket["X"])
        bucket["y"] = np.asarray(bucket["y"], dtype=float)

    print("Tap thi moi che do (so mau giu rieng):")
    print("  " + "  ".join(f"R{r}={len(exams[r]['y'])}" for r in sorted(exams)))

    # R5 is the 45-session COVID shock: by construction it cannot yield a usable
    # exam set at any holdout rate. Keep such regimes in the matrix - they are
    # informative to look at - but leave them out of the aggregate numbers
    # rather than averaging a 4-sample estimate in with a 109-sample one.
    ids = sorted(exams)
    reliable = [j for j, r in enumerate(ids) if len(exams[r]["y"]) >= MIN_EXAM]
    dropped = [f"R{ids[j]}" for j in range(len(ids)) if j not in reliable]
    if dropped:
        print(f"  Loai khoi so tong hop (<{MIN_EXAM} mau): {', '.join(dropped)}")
    for name in ("M1a", "M3"):
        states = result.snapshots.get(name, {})
        if not states:
            print(f"\n  {name}: khong co snapshot")
            continue

        ordered = [states[d] for d in sorted(states)]
        matrix = np.full((len(ordered), len(ids)), np.nan)
        for i, state in enumerate(ordered):
            for j, rid in enumerate(ids):
                matrix[i, j] = score(state, exams[rid]["X"], exams[rid]["y"],
                                     np.zeros_like(exams[rid]["y"]))

        table = pd.DataFrame(
            matrix,
            index=[f"sau R{r['id']}" for r in regimes[:len(ordered)]],
            columns=[f"R{r}" for r in ids],
        )
        print(f"\n{'=' * 78}")
        print(f"  MA TRAN CHE DO -- {name}   (RelMAE; <1 tot hon baseline, THAP la TOT)")
        print("=" * 78)
        print(table.round(4).to_string())

        # --- the three continual-learning numbers ----------------------------
        n = min(len(ordered), len(ids))
        diagonal = np.array([matrix[k, k] for k in range(n)])
        final = matrix[n - 1, :n]
        old = [k for k in reliable if k < n - 1]        # learned, and not the last
        future = [k for k in reliable if 1 <= k < n]

        bwt = float(np.nanmean([final[k] - diagonal[k] for k in old]))
        forgetting = float(np.nanmean([
            np.nanmax(matrix[k:n, k]) - diagonal[k] for k in old
        ]))
        # Relative to the baseline, so the sign convention matches the others:
        # negative means the unseen regime was already partly covered.
        fwt = float(np.nanmean([matrix[k - 1, k] for k in future]) - 1.0)

        print(f"\n  Duong cheo (ngay sau khi hoc che do do): "
              f"{np.round(diagonal, 4)}")
        print(f"  Hang cuoi  (model cuoi cung, tren moi che do): "
              f"{np.round(final, 4)}")
        print(f"\n  BWT        = {bwt:+.4f}   "
              f"({'QUEN' if bwt > 0 else 'giu duoc / cai thien'}; "
              "duong = te di tren che do cu)")
        print(f"  Forgetting = {forgetting:+.4f}   (muc tut toi da, trung binh)")
        print(f"  FWT        = {fwt:+.4f}   "
              "(tren che do CHUA TUNG thay, so voi baseline; am = chuyen giao duoc)")
        print(f"  (tinh tren {len(old)} che do cu dat nguong {MIN_EXAM} mau)")

        table.to_csv(ROOT / "results" / f"regime_matrix_{task}_{name}.csv")

    print(f"\nWrote -> results/regime_matrix_{task}_*.csv")


if __name__ == "__main__":
    main()
