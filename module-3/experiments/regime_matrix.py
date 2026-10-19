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
N_RESAMPLES = 1000          # bootstrap draws for the CIs on BWT/forgetting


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


def matrix_of(states: list, exams: dict, ids: list,
              draw: dict | None = None) -> np.ndarray:
    """Score every snapshot against every regime's exam set.

    ``draw`` optionally supplies resampled row indices per regime, which is how
    the bootstrap reuses this function without duplicating the scoring logic.
    """
    out = np.full((len(states), len(ids)), np.nan)
    for i, state in enumerate(states):
        for j, rid in enumerate(ids):
            X, y = exams[rid]["X"], exams[rid]["y"]
            if draw is not None:
                sel = draw[rid]
                X, y = X[sel], y[sel]
            out[i, j] = score(state, X, y, np.zeros_like(y))
    return out


def summarise_matrix(matrix: np.ndarray, reliable: list, n_ids: int) -> dict:
    """BWT, forgetting and FWT from one matrix.

    Sign convention is flipped from Lopez-Paz & Ranzato because the cells are
    RelMAE, where lower is better: a **positive** BWT is forgetting.
    """
    n = min(matrix.shape[0], n_ids)
    diagonal = np.array([matrix[k, k] for k in range(n)])
    final = matrix[n - 1, :n]
    old = [k for k in reliable if k < n - 1]
    future = [k for k in reliable if 1 <= k < n]
    with np.errstate(invalid="ignore"):
        return {
            "bwt": float(np.nanmean([final[k] - diagonal[k] for k in old])),
            "forgetting": float(np.nanmean([
                np.nanmax(matrix[k:n, k]) - diagonal[k] for k in old
            ])),
            "fwt": float(np.nanmean([matrix[k - 1, k] for k in future]) - 1.0),
            "diagonal": diagonal,
            "final": final,
            "n_old": len(old),
        }


def bootstrap_summaries(snapshots: dict, exams: dict, ids: list, reliable: list,
                        n_resamples: int, seed: int) -> dict:
    """Percentile CIs for BWT/forgetting/FWT, and for differences between models.

    The uncertainty here is not small and it is easy to forget it exists: each
    exam set holds 29-109 samples, so a two-decimal difference between two
    configurations can be pure noise. The first version of this script reported
    "M3 reduces forgetting by 8%" from a single run, which was not a supportable
    claim.

    The resampling draws **one** set of exam indices per regime per iteration
    and applies it to every configuration, so the comparison is paired. That
    matters more than the marginal intervals: M1a and M3 share most of their
    history and their errors are highly correlated, so the CI on the difference
    is far narrower than the overlap of the two marginal CIs would suggest.
    Judging the difference by whether the marginals overlap is the standard way
    to get this wrong.

    Exam samples sit ten sessions apart, so the five-session volatility labels
    do not overlap and an ordinary bootstrap is adequate; no blocks needed.
    """
    rng = np.random.default_rng(seed)
    names = [n for n in snapshots if snapshots[n]]
    ordered = {n: [snapshots[n][d] for d in sorted(snapshots[n])] for n in names}
    keys = ("bwt", "forgetting", "fwt")

    draws = {n: {k: [] for k in keys} for n in names}
    for _ in range(n_resamples):
        draw = {rid: rng.integers(0, len(exams[rid]["y"]), len(exams[rid]["y"]))
                for rid in ids}
        for n in names:
            stats = summarise_matrix(matrix_of(ordered[n], exams, ids, draw),
                                     reliable, len(ids))
            for k in keys:
                draws[n][k].append(stats[k])

    out = {n: {} for n in names}
    for n in names:
        for k in keys:
            lo, hi = np.nanpercentile(draws[n][k], [2.5, 97.5])
            out[n][k] = (float(lo), float(hi))
    if len(names) == 2:
        a, b = names
        out["diff"] = {}
        for k in keys:
            d = np.asarray(draws[b][k]) - np.asarray(draws[a][k])
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            # Two-sided bootstrap p-value for "no difference".
            pv = 2.0 * min(float(np.nanmean(d <= 0)), float(np.nanmean(d >= 0)))
            out["diff"][k] = (float(np.nanmean(d)), float(lo), float(hi),
                              min(pv, 1.0), f"{b} - {a}")
    return out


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
    snapshots = {n: result.snapshots.get(n, {}) for n in ("M1a", "M3")}
    print(f"\nBootstrap {N_RESAMPLES} lan tren tap thi (ghep doi giua M1a va M3)...")
    cis = bootstrap_summaries(snapshots, exams, ids, reliable,
                              N_RESAMPLES, config["output"]["random_seed"])

    for name in ("M1a", "M3"):
        states = snapshots[name]
        if not states:
            print(f"\n  {name}: khong co snapshot")
            continue

        ordered = [states[d] for d in sorted(states)]
        matrix = matrix_of(ordered, exams, ids)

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
        stats = summarise_matrix(matrix, reliable, len(ids))
        bwt, forgetting, fwt = stats["bwt"], stats["forgetting"], stats["fwt"]
        ci = cis.get(name, {})

        print(f"\n  Duong cheo (ngay sau khi hoc che do do): "
              f"{np.round(stats['diagonal'], 4)}")
        print(f"  Hang cuoi  (model cuoi cung, tren moi che do): "
              f"{np.round(stats['final'], 4)}")
        def band(key: str) -> str:
            lo, hi = ci.get(key, (float("nan"), float("nan")))
            flag = "" if (lo > 0 or hi < 0) else "   [KHONG khac 0]"
            return f"CI95 [{lo:+.4f}, {hi:+.4f}]{flag}"

        print(f"\n  BWT        = {bwt:+.4f}   {band('bwt')}")
        print(f"               ({'QUEN' if bwt > 0 else 'giu duoc / cai thien'}; "
              "duong = te di tren che do cu)")
        print(f"  Forgetting = {forgetting:+.4f}   {band('forgetting')}")
        print(f"  FWT        = {fwt:+.4f}   {band('fwt')}")
        print("               (tren che do CHUA TUNG thay, so voi baseline; "
              "am = chuyen giao duoc)")
        print(f"  (tinh tren {stats['n_old']} che do cu dat nguong {MIN_EXAM} mau)")

        table.to_csv(ROOT / "results" / f"regime_matrix_{task}_{name}.csv")

    # --- does the continual machinery actually reduce forgetting? ----------
    diff = cis.get("diff")
    if diff:
        print(f"\n{'=' * 78}")
        print("  HIEU M3 - M1a  (bootstrap GHEP DOI; am = M3 tot hon)")
        print("=" * 78)
        rows = []
        for key, label in (("bwt", "BWT"), ("forgetting", "Forgetting"),
                           ("fwt", "FWT")):
            mean, lo, hi, pv, _ = diff[key]
            verdict = ("M3 tot hon" if hi < 0 else
                       "M1a tot hon" if lo > 0 else "KHONG phan biet duoc")
            print(f"  {label:<11} {mean:+.4f}  CI95 [{lo:+.4f}, {hi:+.4f}]  "
                  f"p={pv:.3f}  -> {verdict}")
            rows.append({"metric": label, "diff_M3_minus_M1a": mean,
                         "ci_low": lo, "ci_high": hi, "p_value": pv,
                         "verdict": verdict})
        pd.DataFrame(rows).to_csv(
            ROOT / "results" / f"regime_matrix_{task}_diff.csv", index=False
        )

    print(f"\nWrote -> results/regime_matrix_{task}_*.csv")


if __name__ == "__main__":
    main()
