"""Final accuracy table for the chosen configuration, M2, against BOTH baselines.

M2 was chosen as the project's configuration: one batch fit on 2003-2008 that
seeds an online learner, which then learns session by session. Every table so
far reported it against B1 only (forecast zero). Round 1 of the overnight loop
showed that, for returns, B1 is the wrong benchmark on a trending asset — all
apparent skill against it was drift, and nothing beat the historical mean B0.

That check was never applied to the volatility task, and it should have been.
Its target, ln(RV_5 future / RV_20 past), does not average zero: a standard
deviation estimated from five returns is biased low relative to one from
twenty, so the ratio's log has a negative mean. A constant equal to that mean
could take a share of what has been reported as the volatility model's skill.

Columns follow the metric set agreed with the user: MAE, RMSE, R^2 and a
p-value, with every baseline as a row; plus the block-bootstrap CI of the MAE
ratio and the Clark-West test against B0, which is the literature's test for
that benchmark.

    python experiments/final_metrics.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from core.prequential import run_prequential                       # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.regime_library import task_setup                  # noqa: E402
from experiments.run_experiment import build_learners              # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast                       # noqa: E402
from metrics import inference                                      # noqa: E402
from learners.har_online import run_har_iv                         # noqa: E402

TASKS = (("return", "Return h=1 (san pham cuoi)", True),
         ("return_h5", "Return h=5", True),
         ("volatility", "Bien dong h=5", False))


def run(task, config, frame):
    cfg, names, kind, target_fn, scale, _ = task_setup(task, config)
    horizon = (cfg["target"]["aux_task"]["window"] if task == "volatility"
               else cfg["tasks"][task].get("horizon") or cfg["target"]["horizon"])
    args = SimpleNamespace(learner=kind, task=task, features="")
    learners, learn_from, controllers = build_learners(
        cfg, frame, names, args, target_fn, scale, horizon)
    learners = {"B1": learners["B1"], "B0": CausalMeanForecast("B0"), "M2": learners["M2"]}
    learn_from = {"B1": learn_from["B1"], "B0": frame.index[0], "M2": learn_from["M2"]}
    controllers = {k: v for k, v in controllers.items() if k == "M2"}
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=horizon,
        eval_start=pd.Timestamp(cfg["split"]["eval_start"]),
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    lag = max(cfg["metrics"]["diebold_mariano"]["newey_west_lag"], horizon)
    return result.predictions, lag, cfg


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    boot = config["metrics"]["bootstrap"]

    rows = []
    for task, label, pct in TASKS:
        pred, lag, cfg = run(task, config, frame)
        arms = ("B1", "B0", "M2")
        if task == "volatility" and cfg["tasks"]["volatility"].get("chosen_model") == "har_iv_online":
            # Round 28: the chosen volatility model, HAR + GVZ learned online (RLS).
            from experiments.gvz_volatility import add_gvz   # local: avoids an import cycle
            g = add_gvz(frame)
            online = run_har_iv(g["gold_price"].to_numpy(), g["gvz_raw"].to_numpy(),
                                g["gvz_raw"].shift(5).to_numpy())
            pred["HG"] = online[frame.index.get_indexer(pred.index)]
            pred = pred.dropna(subset=["HG"])
            arms = ("B1", "B0", "M2", "HG")
        y = pred["y_true"]
        scale = 100.0 if pct else 1.0
        unit = "%" if pct else "(log ty so)"
        print(f"\n{'=' * 96}\n  {label}   {len(pred)} quan sat  "
              f"{pred.index[0].date()} -> {pred.index[-1].date()}\n{'=' * 96}")
        print(f"  {'':<4} {'MAE ' + unit:>16} {'RMSE ' + unit:>17} {'R2':>8} "
              f"{'p vs B1':>8} {'p vs B0':>8} {'CW vs B0':>9}")
        for arm in arms:
            e = y - pred[arm]
            row = {"task": label, "arm": arm,
                   "mae": scale * float(e.abs().mean()),
                   "rmse": scale * float(np.sqrt((e ** 2).mean())),
                   "r2": 1 - float((e ** 2).sum()) / float(((y - y.mean()) ** 2).sum())}
            for ref in ("B1", "B0"):
                if arm == ref:
                    row[f"p_vs_{ref}"] = np.nan
                    continue
                dm = inference.diebold_mariano(e, y - pred[ref], lag)
                row[f"p_vs_{ref}"] = dm["p_value"]
                row[f"wins_vs_{ref}"] = bool(dm["mean_diff"] < 0)
                lo, hi = inference.moving_block_bootstrap_ci(
                    e, y - pred[ref], block_length=boot["block_length"],
                    n_resamples=boot["n_resamples"], confidence=boot["confidence"],
                    seed=config["output"]["random_seed"])
                row[f"ratio_vs_{ref}"] = float(e.abs().mean() / (y - pred[ref]).abs().mean())
                row[f"ci_vs_{ref}"] = (lo, hi)
            row["cw_vs_B0"] = (np.nan if arm == "B0" else inference.clark_west(
                y.to_numpy(), pred["B0"].to_numpy(), pred[arm].to_numpy(), lag)["p_value"])
            rows.append(row)

            def fmt(p, k):
                if np.isnan(p):
                    return f"{'--':>9}"
                return f"{p:8.4f}" + ("+" if row.get(k) else "-")

            cw = row["cw_vs_B0"]
            cw_txt = f"{'--':>9}" if np.isnan(cw) else f"{cw:9.4f}"
            print(f"  {arm:<4} {row['mae']:16.4f} {row['rmse']:17.4f} {row['r2']:8.4f} "
                  f"{fmt(row['p_vs_B1'], 'wins_vs_B1')} {fmt(row['p_vs_B0'], 'wins_vs_B0')}"
                  f"{cw_txt}")
        for m2 in rows[-(len(arms) - 2):]:
            print(f"\n  {m2['arm']} / B1 = {m2['ratio_vs_B1']:.4f}  CI95 [{m2['ci_vs_B1'][0]:.4f}, "
                  f"{m2['ci_vs_B1'][1]:.4f}]")
            print(f"  {m2['arm']} / B0 = {m2['ratio_vs_B0']:.4f}  CI95 [{m2['ci_vs_B0'][0]:.4f}, "
                  f"{m2['ci_vs_B0'][1]:.4f}]")
        if "HG" in arms:
            e_hg, e_m2 = y - pred["HG"], y - pred["M2"]
            dm = inference.diebold_mariano(e_hg, e_m2, lag)
            print(f"  HG vs M2: MAE {100 * (1 - e_hg.abs().mean() / e_m2.abs().mean()):+.2f}% "
                  f"(DM p={dm['p_value']:.4f}); MSE "
                  f"{100 * (1 - (e_hg ** 2).mean() / (e_m2 ** 2).mean()):+.2f}%")
        if task == "volatility":
            # Patton (2011): with a noisy volatility proxy only MSE and QLIKE rank
            # forecasts correctly; MAE on a log ratio does not. Both on the
            # variance scale, after the causal level correction used since round
            # 20 (a log-ratio forecast is a median of the variance, not its mean).
            from experiments.compare_har import H, qlike     # local: import cycle
            from experiments.literature_rv import hac_dm
            sd20 = (np.log(frame["gold_price"]).diff().rolling(20).std(ddof=1)
                    .reindex(pred.index).to_numpy())
            rv = (sd20 * np.exp(y.to_numpy())) ** 2
            losses = {}
            for arm in arms:
                fv = (sd20 * np.exp(pred[arm].to_numpy())) ** 2
                level = pd.Series(rv / fv).expanding().mean().shift(H).fillna(1.0).to_numpy()
                losses[arm] = {"mse_var": (rv - fv * level) ** 2, "qlike": qlike(rv, fv * level)}
            print("\n  Thuoc do ben (Patton 2011), thang phuong sai, sau hieu chinh muc nhan qua:")
            for row in rows[-len(arms):]:
                arm, parts = row["arm"], []
                for loss in ("mse_var", "qlike"):
                    row[loss] = float(losses[arm][loss].mean())
                    for ref in ("B1", "B0"):
                        if arm == ref:
                            continue
                        row[f"{loss}_ratio_vs_{ref}"] = row[loss] / float(losses[ref][loss].mean())
                        row[f"{loss}_p_vs_{ref}"] = hac_dm(losses[arm][loss], losses[ref][loss], lag)
                        parts.append(f"{'MSE' if loss == 'mse_var' else 'QLIKE'} x {ref} "
                                     f"{row[f'{loss}_ratio_vs_{ref}']:.4f} (p={row[f'{loss}_p_vs_{ref}']:.4f})")
                print(f"  {arm:<4} " + (" | ".join(parts) if parts else "--"))
            if "HG" in arms:
                for loss in ("mse_var", "qlike"):
                    gain = 1 - losses["HG"][loss].mean() / losses["M2"][loss].mean()
                    p = hac_dm(losses["HG"][loss], losses["M2"][loss], lag)
                    print(f"  HG vs M2 {'MSE' if loss == 'mse_var' else 'QLIKE'}: {100 * gain:+.2f}% (p={p:.4f})")
        print("  (dau + / - sau p: thang / thua baseline do)")

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "final_metrics.csv", index=False)
    print("\nWrote -> results/final_metrics.csv")


if __name__ == "__main__":
    main()
