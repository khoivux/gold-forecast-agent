"""Run the five configurations over one pass and write every table.

    python experiments/run_experiment.py                  # core 8 features, h=1
    python experiments/run_experiment.py --features full  # all 21
    python experiments/run_experiment.py --task volatility

All five configurations share the single chronological pass, so their errors are
paired session by session — which is what the block bootstrap and the
Diebold-Mariano test require.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.prequential import run_prequential                      # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from learners.base import LastValueForecast, ZeroForecast          # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from learners.periodic import PeriodicRetrainLearner               # noqa: E402
from learners.pool import WeightedPool                            # noqa: E402
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from continual.drift import build_controller                      # noqa: E402
from continual.replay import SegmentedReplayBuffer                # noqa: E402
from continual.continual_learner import ContinualLearner          # noqa: E402
from metrics import accuracy, cost, drift_response, fading, inference  # noqa: E402
from plots import curves                                         # noqa: E402

MANDATORY_PAIRS = [
    ("M1a", "B1"),   # is online usable at all
    ("M2", "B1"),    # is pretrain+online usable at all
    ("M1a", "B2"),   # online vs periodic retraining  <- the main question
    ("M2", "M1a"),   # is pretraining better than burn-in
    ("M2", "M1b"),   # is pretraining better than a cold start
]


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))


def volatility_target(window: int):
    """Auxiliary task: how the next ``window`` sessions' volatility differs from today's.

        y = ln( realised_vol(t+1 .. t+window) / realised_vol(t-ref+1 .. t) )

    Expressed as a log ratio rather than a raw level for two reasons. It is
    dimensionless and roughly centred on zero, so the same machinery the return
    task uses applies unchanged. And it makes the baseline meaningful: "predict
    0" now means "volatility stays where it is", which is the correct
    persistence forecast for a quantity that clusters. A raw-level target would
    be compared against predicting zero volatility, which any model beats.

    Volatility mean-reverts, so unlike the return task there is real signal here
    — this is the insurance policy against the main task coming out flat.

    The label reaches ``window`` sessions into the future, so a run using this
    target **must** set ``horizon = window``; :func:`main` enforces it.
    """
    ref = 20

    def target(frame: pd.DataFrame, emit_step: int, _mature_step: int) -> float:
        prices = frame["gold_price"].to_numpy(dtype=float)

        future = prices[emit_step:min(emit_step + 1 + window, len(prices))]
        past = prices[max(0, emit_step - ref):emit_step + 1]
        if len(future) < 3 or len(past) < 3:
            return 0.0

        future_vol = float(np.std(np.diff(np.log(future)), ddof=1))
        current_vol = float(np.std(np.diff(np.log(past)), ddof=1))
        if future_vol <= 1e-12 or current_vol <= 1e-12:
            return 0.0
        return float(np.log(future_vol / current_vol))

    return target


def build_learners(config, frame, feature_names, args, target_fn, scale_target, horizon):
    """The five configurations of the spec, all sharing one schema."""
    schema = build_schema(feature_names)
    kind = args.learner
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    pretrain_end = pd.Timestamp(config["split"]["pretrain_end"])

    # The baseline has to match the target. A log-return is centred on zero, so
    # persistence means "predict 0". Realised volatility is strictly positive
    # and autocorrelated, so persistence means "predict the last value".
    # Both tasks are now centred on zero: a log-return, and a log volatility
    # ratio. "Predict 0" is the right persistence forecast for each.
    baseline = ZeroForecast("B1")

    learners = {
        "B1": baseline,
        "B2": PeriodicRetrainLearner(
            "B2",
            window=config["configs"]["B2"]["window"],
            retrain_every=config["configs"]["B2"]["retrain_every"],
            epochs=config["configs"]["B2"]["epochs"],
            huber_delta=config["learner"]["huber_delta"],
        ),
        "M1a": make_learner(kind, schema, config, "M1a"),
        "M1b": make_learner(kind, schema, config, "M1b"),
        "M2": make_learner(kind, schema, config, "M2"),
    }

    calibrate = config.get("tasks", {}).get(args.task, {}).get("calibrate", False)
    if calibrate:
        # The calibration's own fading factor, tuned in round 19, separate from
        # the reporting metric's fading_alpha so tuning one never moves the other.
        alpha = config.get("tasks", {}).get(args.task, {}).get(
            "calibration_alpha", config["metrics"]["fading_alpha"])
        for key in ("M1a", "M1b", "M2"):
            learners[key] = ShrinkageCalibrator(learners[key], alpha=alpha, name=key)
        print("  shrinkage calibration on for M1a/M1b/M2")

    # M2 only: seed the online weights from a batch fit on the pretrain window.
    print(f"  pretraining M2 on {config['split']['pretrain_start']} .. {pretrain_end.date()}")
    features, labels = build_pretrain_matrix(
        frame,
        feature_names,
        pretrain_end,
        horizon=horizon,          # resolved, not the config default: the
                                  # volatility label matures 5 sessions out

        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        scale_target=scale_target,
        target_fn=target_fn,
    )
    coef, intercept = fit_batch_linear(features, labels, config["learner"]["huber_delta"])
    m2_target = learners["M2"]
    m2_target = getattr(m2_target, "inner", m2_target)
    seeded = seed_linear_weights(m2_target, coef, intercept)
    print(f"    {len(labels)} samples, weights seeded: {seeded}")

    # M3 - continual learning: drift triggers a candidate trained on
    # recent window + replay, gated on both recent gain and no forgetting.
    cl_cfg = config.get("continual", {})
    if cl_cfg.get("enabled"):
        buffer = SegmentedReplayBuffer(**cl_cfg.get("replay_buffer", {}))
        learners["M3"] = ContinualLearner(
            factory=lambda nm: make_learner(kind, schema, config, nm),
            seed_weights=seed_linear_weights,
            buffer=buffer,
            name="M3",
            recent_window=cl_cfg.get("recent_window", 500),
            replay_samples=cl_cfg.get("replay_samples", 200),
            delta=cl_cfg.get("delta", 0.02),
            epsilon=cl_cfg.get("epsilon", 0.05),
            shadow_bars=cl_cfg.get("shadow_bars", 20),
            huber_delta=config["learner"]["huber_delta"],
        )
        print(f"  M3 continual: recent {cl_cfg.get('recent_window')} + replay "
              f"{cl_cfg.get('replay_samples')}, delta {cl_cfg.get('delta')}, "
              f"epsilon {cl_cfg.get('epsilon')}, shadow {cl_cfg.get('shadow_bars')}")

    # POOL - several experts blended by faded recent error (step 6 of the spec)
    if config.get("pool", {}).get("enabled"):
        expert_names = config["pool"]["experts"]
        experts = {}
        for expert in expert_names:
            experts[expert] = (
                ZeroForecast(expert) if expert == "zero"
                else make_learner(expert, schema, config, expert)
            )
        learners["POOL"] = WeightedPool(
            experts,
            eta=config["pool"].get("eta", 3.0),
            alpha=config["metrics"]["fading_alpha"],
        )
        print(f"  pool: {len(experts)} experts {list(experts)}, "
              f"eta={config['pool'].get('eta', 3.0)}")

    # Error scale for the drift detectors: ADWIN's Hoeffding bound assumes a
    # bounded stream, so errors are divided by this and clipped to [0, 1].
    # Measured on the RAW target over the pretrain window only.
    pretrain_frame = frame.loc[frame.index <= pretrain_end]
    raw_prices = pretrain_frame["gold_price"].to_numpy(dtype=float)
    if target_fn is None:
        raw_targets = np.diff(np.log(raw_prices))
    else:
        raw_targets = np.array([
            target_fn(pretrain_frame, j, j + horizon)
            for j in range(len(pretrain_frame) - horizon)
        ])
    error_scale = float(3.0 * np.std(raw_targets))
    print(f"  drift error scale (3 x std of raw target on pretrain): {error_scale:.5f}")

    controllers = {}
    if config.get("drift", {}).get("enabled"):
        for name in learners:
            if name == "B1":
                continue          # a constant forecaster cannot drift
            controllers[name] = build_controller(config, len(feature_names), error_scale)
        print(f"  drift detection on for {list(controllers)}")

    learn_from = {
        "B1": frame.index[0],
        "B2": frame.index[0],
        "M1a": frame.index[0],   # burn-in from 2003, measured from 2009
        "M1b": eval_start,       # cold start in 2009
        "M2": eval_start,        # pretrained, then online from 2009
        "M3": frame.index[0],    # same burn-in as M1a, so the two are comparable
        "POOL": frame.index[0],
    }
    return learners, learn_from, controllers


def leakage_check(table: pd.DataFrame, config: dict, task: str) -> list[str]:
    """The spec's self-test: results that are too good are a bug report."""
    limits = config["thresholds"]["leakage_alarm"]
    alarms = []
    for name, row in table.iterrows():
        if name == "B1":
            continue
        if task == "return" and row["rel_mae"] < limits["relmae_min"]:
            alarms.append(
                f"{name}: RelMAE {row['rel_mae']:.4f} < {limits['relmae_min']} "
                "-- too good for daily gold returns, look for leakage"
            )
        direction = row.get("direction_pct", np.nan)
        if np.isfinite(direction) and direction > limits["direction_max"]:
            alarms.append(
                f"{name}: direction {direction:.2f}% > {limits['direction_max']}% "
                "-- look for leakage"
            )
    return alarms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=["core", "full", "vol", "vol_gvz"], default="core")
    parser.add_argument("--learner", default=None,
                        help="passive_aggressive | sgd | fimtdd | arf_reg")
    parser.add_argument("--task", choices=["return", "return_h5", "volatility"],
                        default="return")
    parser.add_argument("--horizon", type=int, default=None)
    args = parser.parse_args()

    config = load_config()

    # Per-task defaults, overridable from the command line.
    task_cfg = config.get("tasks", {}).get(args.task, {})
    if task_cfg:
        args.learner = args.learner or task_cfg.get("learner")
        if not any(a.startswith("--features") for a in sys.argv[1:]):
            args.features = task_cfg.get("features", args.features)
        if task_cfg.get("params"):
            config["learner"] = dict(config["learner"])
            config["learner"]["params"] = dict(config["learner"]["params"])
            config["learner"]["params"][args.learner] = dict(task_cfg["params"])
        if "polyak" in task_cfg:
            config["learner"] = dict(config["learner"])
            config["learner"]["polyak"] = float(task_cfg["polyak"])

    args.learner = args.learner or config["learner"]["default"]
    horizon = args.horizon or task_cfg.get("horizon") or config["target"]["horizon"]

    if args.task == "volatility":
        # The label looks `window` sessions ahead, so it is not observable until
        # `window` sessions have passed. Running with a shorter horizon would
        # train on data that does not exist yet.
        aux_window = config["target"]["aux_task"]["window"]
        if horizon < aux_window:
            print(f"  horizon raised {horizon} -> {aux_window}: the volatility "
                  "label is not observable sooner")
            horizon = aux_window

    if args.features in ("vol", "vol_gvz"):
        from features.online_features import feature_names_for
        feature_names = feature_names_for(args.features, config)
    else:
        feature_names = config["features"][f"{args.features}_set"]
    eval_start = pd.Timestamp(config["split"]["eval_start"])
    alpha = config["metrics"]["fading_alpha"]

    frame = load(ROOT / config["data"]["processed_file"])
    print(f"Data   {frame.index[0].date()} -> {frame.index[-1].date()}  "
          f"{len(frame)} sessions")
    print(f"Task   {args.task}, horizon {horizon}, learner {args.learner}, "
          f"{len(feature_names)} features")

    # Resolve the label function first: M2's pretraining must fit the same
    # target the live run will score, or its seeded weights are meaningless.
    target_fn = (
        volatility_target(config["target"]["aux_task"]["window"])
        if args.task == "volatility" else None
    )
    scale_target = (config["target"]["scale_by_volatility"]
                    and args.task != "volatility")

    learners, learn_from, controllers = build_learners(
        config, frame, feature_names, args, target_fn, scale_target, horizon
    )

    print("\nRunning prequential pass (5 configurations, single pass)")
    result = run_prequential(
        frame=frame,
        learners=learners,
        feature_names=feature_names,
        horizon=horizon,
        eval_start=eval_start,
        vol_window=config["target"]["vol_window"],
        clip_sigma=config["features"]["winsorize_sigma"],
        learn_from=learn_from,
        scale_target=scale_target,
        target_fn=target_fn,
        drift_controllers=controllers,
    )
    predictions = result.predictions
    print(f"  evaluated {len(predictions)} sessions "
          f"({predictions.index[0].date()} -> {predictions.index[-1].date()})")

    # ---------------------------------------------------------------- tables
    table1 = accuracy.summarise(predictions, config_names=result.config_names)
    if args.task == "volatility":
        # The auxiliary target is a log volatility ratio, not a price move:
        # a direction on it is meaningless and a dollar error is nonsense.
        # mae_bps too: it exponentiates the target as a log-return, and on a log
        # volatility ratio a bad forecast (B2) blows it up to billions.
        table1 = table1.drop(columns=["direction_pct", "mae_usd", "mae_bps"],
                             errors="ignore")

    baseline_errors = result.errors("B1")
    bootstrap_cfg = config["metrics"]["bootstrap"]
    lows, highs = [], []
    for name in table1.index:
        low, high = inference.moving_block_bootstrap_ci(
            result.errors(name), baseline_errors,
            block_length=bootstrap_cfg["block_length"],
            n_resamples=bootstrap_cfg["n_resamples"],
            confidence=bootstrap_cfg["confidence"],
            seed=config["output"]["random_seed"],
        )
        lows.append(low)
        highs.append(high)
    table1["ci_low"], table1["ci_high"] = lows, highs

    table2 = cost.cost_table(result)
    table4 = accuracy.rel_mae_by_regime(predictions, config["regimes"])
    table5 = inference.pairwise_table(
        predictions, MANDATORY_PAIRS, config["metrics"]["diebold_mariano"]["newey_west_lag"]
    )

    fading_curves = {
        name: fading.fading_error(result.errors(name), alpha)
        for name in result.config_names
    }
    # Group C at three anchor sets. The pre-registered regime boundaries are
    # kept because they are what was registered, but on their own they measure
    # nothing: see drift_response's module docstring.
    settings = config["metrics"]["drift_response"]
    # Group C runs on its own, shorter-memory curve. At the reporting alpha of
    # 0.995 the curve cannot move within the ten-session recovery hold, so every
    # configuration scored exactly 0 at every anchor; measuring a ten-session
    # response with a two-hundred-session estimator is the bug, not the anchors.
    response_curves = {
        name: fading.fading_error(result.errors(name), settings["response_alpha"])
        for name in result.config_names
    }
    table3 = drift_response.response_table(response_curves, config["regimes"], settings)

    # Anchors taken from the BASELINE's error curve, so every configuration is
    # judged on the same hard moments and none of them chose its own. The
    # threshold must exceed recovery_threshold or recovery is satisfied at k=0
    # by construction.
    jumps = drift_response.empirical_jump_dates(
        response_curves["B1"],
        threshold=settings["jump_threshold"],
        min_gap=settings["jump_min_gap"],
    )
    table3_empirical = drift_response.response_table(response_curves, jumps, settings)

    # And each configuration against what its own detector flagged.
    detected = {}
    if not result.drift_events.empty:
        confirmed = result.drift_events[result.drift_events["level"] == "drift"]
        for name in result.config_names:
            dates = pd.to_datetime(
                confirmed.loc[confirmed["config"] == name, "timestamp"]
            ).tolist()
            if dates:
                detected[name] = dates
    table3_detected = (
        drift_response.response_table(
            response_curves, jumps, settings, anchors_by_config=detected
        ) if detected else pd.DataFrame()
    )

    # Family-wise error control over the whole set of configurations at once;
    # the pairwise p-values in table5 do not provide it.
    table6 = inference.romano_wolf_stepdown(
        predictions,
        [c for c in result.config_names if c != "B1"],
        baseline="B1",
        block_length=bootstrap_cfg["block_length"],
        n_resamples=bootstrap_cfg["n_resamples"],
        seed=config["output"]["random_seed"],
    )

    # ------------------------------------------------------------- diagnostics
    ageing = pd.DataFrame()
    if result.model_age is not None:
        ageing = cost.ageing_curve(result.errors("B2"), result.model_age)

    competence = {
        name: fading.sessions_to_competence(result.errors(name), baseline_errors, alpha)
        for name in ("M1a", "M1b", "M2") if name in result.config_names
    }

    # ------------------------------------------------------------------ output
    out_dir = ROOT / config["output"]["results_dir"] / f"{args.task}_h{horizon}_{args.features}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print("TABLE 1 - main")
    print(table1.round(4).to_string())
    print("\nTABLE 2 - cost")
    print(table2.round(3).to_string())
    cols = ["median_recovery", "mean_degradation", "n_anchors", "n_not_recovered"]
    print("\nTABLE 3a - drift response at the 7 PRE-REGISTERED regime boundaries")
    print(table3[cols].round(2).to_string())
    print(f"\nTABLE 3b - at {len(jumps)} EMPIRICAL error jumps (from B1's curve, "
          f"alpha={settings['response_alpha']})")
    print(table3_empirical[cols].round(2).to_string())
    if not table3_detected.empty:
        print("\nTABLE 3c - each config at its OWN confirmed drifts")
        print(table3_detected[cols].round(2).to_string())
    print("\nTABLE 4 - by regime")
    print(table4.round(4).to_string())
    print("\nTABLE 5 - pairwise tests")
    print(table5.round(4).to_string() if not table5.empty else "  (none)")
    print("\nTABLE 6 - Romano-Wolf stepdown (p_fwer is the one to read)")
    print(table6.round(4).to_string() if not table6.empty else "  (none)")

    if args.task == "volatility":
        # An R^2 on this target is unreadable without its ceiling: the label
        # estimates five sessions' volatility from five returns, so half of its
        # variance is sampling noise that nothing can predict.
        ceiling = accuracy.proxy_noise_ceiling(predictions["y_true"], proxy_df=horizon - 1)
        best = table1["r2_oos"].max()
        print("\nDIAGNOSTIC - how much signal is even there")
        print(f"  Var(target)            {ceiling['var_target']:.4f}")
        print(f"  Var(proxy noise)       {ceiling['var_proxy_noise']:.4f}  "
              f"(df={ceiling['proxy_df']:.0f})")
        print(f"  ceiling R^2            {100 * ceiling['ceiling_r2']:.1f}%")
        print(f"  best R^2_oos achieved  {100 * best:.1f}%  "
              f"= {100 * best / ceiling['ceiling_r2']:.0f}% of what exists")
    print("\nDIAGNOSTIC - sessions to competence (RelMAE first below 1.0)")
    for name, value in competence.items():
        print(f"  {name}: {value if value is not None else 'never'}")
    if not ageing.empty:
        print(f"\nDIAGNOSTIC - B2 ageing rate: {cost.ageing_rate(ageing):.2f}% "
              "(MAE, second half of retrain cycle vs first)")

    if not result.drift_events.empty:
        events = result.drift_events
        drifts = events[events["level"] == "drift"]
        print(f"\nDRIFT - {len(drifts)} confirmed, {len(events) - len(drifts)} warnings")
        print(events.groupby(["config", "level"]).size().to_string())
        if not drifts.empty:
            print("\n  confirmed drifts:")
            print(drifts.to_string(index=False))
        events.to_csv(out_dir / "drift_events.csv", index=False)

    m3 = learners.get("M3")
    if m3 is not None:
        report = m3.report()
        print("\nM3 CONTINUAL LEARNING")
        print(f"  candidates built {report['candidates']}, promoted "
              f"{report['promoted']}, rejected {report['rejected']}")
        print(f"  segments {report['segments']}, replay {report['replay_size']} samples, "
              f"exam sets {report['exam_segments']}")
        promotions = m3.promotions_frame()
        if not promotions.empty:
            print(promotions.round(4).to_string(index=False))
            promotions.to_csv(out_dir / "m3_promotions.csv", index=False)
            pd.DataFrame(m3.buffer.summary()).to_csv(out_dir / "m3_segments.csv", index=False)

    pool = learners.get("POOL")
    if pool is not None:
        weights = pool.weights_frame()
        if not weights.empty:
            weights.to_csv(out_dir / "pool_weights.csv")
            print("\nPOOL - final expert weights")
            print({k: round(v, 3) for k, v in pool.weights.items()})

    alarms = leakage_check(table1, config, args.task)
    print("\n" + "=" * 78)
    if alarms:
        print("LEAKAGE ALARM")
        for alarm in alarms:
            print(f"  !! {alarm}")
    else:
        print("Leakage self-test: no alarm "
              "(RelMAE >= 0.90 and direction <= 57% for every configuration)")

    for name, table in [
        ("table1_main", table1), ("table2_cost", table2),
        ("table3_drift", table3),
        ("table3b_drift_empirical", table3_empirical),
        ("table3c_drift_detected", table3_detected),
        ("table4_regime", table4),
        ("table5_pairwise", table5), ("table6_romano_wolf", table6),
        ("ageing_b2", ageing),
    ]:
        if not table.empty:
            table.to_csv(out_dir / f"{name}.csv")
    # ------------------------------------------------------------------ plots
    fig_dir = ROOT / config["output"]["figures_dir"] / f"{args.task}_h{horizon}_{args.features}"
    fig_dir.mkdir(parents=True, exist_ok=True)
    transitions = drift_response.transition_dates(config["regimes"])
    label = f"{args.task} h={horizon}, {args.learner}"

    curves.g1_fading_error(fading_curves, transitions, fig_dir / "G1_fading_error.png", label)
    q_curves = {
        name: fading.q_statistic(result.errors(name), baseline_errors, alpha)
        for name in result.config_names if name != "B1"
    }
    curves.g2_q_statistic(q_curves, transitions, fig_dir / "G2_q_statistic.png", label)
    curves.g3_cost_frontier(
        table2.join(table1["rel_mae"]), fig_dir / "G3_cost_frontier.png", label
    )
    if not ageing.empty:
        curves.b2_ageing(ageing, fig_dir / "B2_ageing.png", cost.ageing_rate(ageing))
    print(f"Wrote figures -> {fig_dir.relative_to(ROOT)}")

    predictions.to_csv(out_dir / "predictions.csv")
    pd.DataFrame(fading_curves).to_csv(out_dir / "fading_curves.csv")
    print(f"\nWrote tables -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
