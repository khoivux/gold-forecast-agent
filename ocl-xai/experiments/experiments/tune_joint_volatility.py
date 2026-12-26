"""Round 19: joint, robust hyperparameter tuning of the deployed volatility model.

The volatility model in use — SGD on 29 features with shrinkage calibration —
was never tuned as itself. Its learning rate was chosen earlier, on 21 features
and WITHOUT calibration, on a grid with one point per decade (0.001 scored
0.9422, 0.01 scored 1.1745, nothing in between was tried). The HAR features
and the calibration were then added on top with the learning rate held fixed.
The two knobs that touch calibration and smoothing most directly, the
calibration fading factor and the Polyak decay, were never tuned at all.

Design, fixed in ``results/preregistration.log`` (round 19) before writing this:

* 45 configurations: eta0 x Polyak decay x calibration alpha, on the deployed
  feature set; the current configuration is one of them.
* Selection on the pretrain window only (warm up 2003-2004, score 2005-2008),
  never on 2009-2026.
* Selection is ROBUST rather than best-overall. The pretrain window holds the
  2008 crisis, and a best-overall score can be won by handling a few weeks
  after Lehman well. A configuration is eligible only if it ranks in the top
  quarter in BOTH 2005-2007 and 2008; if none is, the current one is kept.
* The winner is evaluated once, on 2009-2026, in the production M2 form
  (seeded from the pretrain batch fit). It replaces the current configuration
  only if it is better with Diebold-Mariano p < 0.05.
* Afterwards, all 45 are run on 2009-2026 purely to ask whether the pretrain
  ranking predicts the evaluation ranking at all. That run does not feed the
  choice.

    python experiments/tune_joint_volatility.py
"""

from __future__ import annotations

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from continual.drift import build_controller                       # noqa: E402
from core.prequential import run_prequential                       # noqa: E402
from core.pretrain import build_pretrain_matrix, fit_batch_linear  # noqa: E402
from data_io.align import load                                     # noqa: E402
from experiments.regime_library import HORIZON, task_setup         # noqa: E402
from experiments.regime_library_control import error_scale         # noqa: E402
from features.online_features import OnlineFeatureBuilder          # noqa: E402
from learners.base import CausalMeanForecast, ZeroForecast         # noqa: E402
from learners.calibration import ShrinkageCalibrator               # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from metrics import inference                                      # noqa: E402

ETA0 = (0.0005, 0.001, 0.002, 0.003, 0.005)
POLYAK = (0.90, 0.95, 0.98)
CALIB = (0.99, 0.995, 0.998)
CURRENT = (0.001, 0.95, 0.995)
TOP_SHARE = 0.25
CALM = ("2005-01-01", "2007-12-31")
CRISIS = ("2008-01-01", "2008-12-31")


def tag(c) -> str:
    return f"eta{c[0]:g}|p{c[1]:g}|a{c[2]:g}"


def build(cfg, schema, combo, name, seed=None):
    eta0, decay, calib = combo
    c = yaml.safe_load(yaml.safe_dump(cfg))
    c["learner"]["polyak"] = decay
    c["learner"]["params"]["sgd"] = {"eta0": eta0, "learning_rate": "constant",
                                     "alpha": 0.01}
    inner = make_learner("sgd", schema, c, f"{name}:in")
    if seed is not None:
        seed_linear_weights(inner, *seed)
    return ShrinkageCalibrator(inner, alpha=calib, name=name)


def run(frame, cfg, names, target_fn, scale, eval_start, learn_start, seed):
    schema = build_schema(names)
    grid = list(itertools.product(ETA0, POLYAK, CALIB))
    learners = {"B1": ZeroForecast("B1"), "B0": CausalMeanForecast("B0")}
    for combo in grid:
        learners[tag(combo)] = build(cfg, schema, combo, tag(combo), seed)
    err = error_scale(frame, cfg, target_fn)
    controllers = {n: build_controller(cfg, len(names), err)
                   for n in learners if n not in ("B1", "B0")}
    learn_from = {n: (frame.index[0] if n in ("B1", "B0") else learn_start)
                  for n in learners}
    result = run_prequential(
        frame=frame, learners=learners, feature_names=names, horizon=HORIZON,
        eval_start=eval_start, vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"], learn_from=learn_from,
        scale_target=scale, target_fn=target_fn,
        builder=OnlineFeatureBuilder(names, vol_window=cfg["target"]["vol_window"]),
        drift_controllers=controllers,
    )
    return result.predictions, grid


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    frame = load(ROOT / config["data"]["processed_file"])
    cfg, names, _, target_fn, scale, _ = task_setup("volatility", config)
    pretrain_end = pd.Timestamp(cfg["split"]["pretrain_end"])
    lag = max(cfg["metrics"]["diebold_mariano"]["newey_west_lag"], HORIZON)

    # ------------------------------------------------ 1. select on pretrain
    pre = frame.loc[frame.index <= pretrain_end]
    pred, grid = run(pre, cfg, names, target_fn, scale,
                     eval_start=pd.Timestamp(CALM[0]), learn_start=pre.index[0],
                     seed=None)
    y = pred["y_true"]
    rows = []
    for combo in grid:
        e = (y - pred[tag(combo)]).abs()
        rows.append({"config": tag(combo), "eta0": combo[0], "polyak": combo[1],
                     "calib": combo[2],
                     "mae_calm": float(e[CALM[0]:CALM[1]].mean()),
                     "mae_crisis": float(e[CRISIS[0]:CRISIS[1]].mean()),
                     "mae_pre": float(e.mean())})
    pre_tab = pd.DataFrame(rows)
    for col in ("mae_calm", "mae_crisis", "mae_pre"):
        pre_tab[f"rank_{col[4:]}"] = pre_tab[col].rank().astype(int)
    pre_tab["rank_mean"] = (pre_tab["rank_calm"] + pre_tab["rank_crisis"]) / 2
    cut = int(np.floor(TOP_SHARE * len(grid)))
    eligible = pre_tab[(pre_tab["rank_calm"] <= cut) & (pre_tab["rank_crisis"] <= cut)]

    cur = tag(CURRENT)
    print(f"Pretrain: {len(pred)} quan sat cham diem 2005-2008, {len(grid)} cau hinh")
    print(f"Cau hinh hien tai {cur}: hang yen {int(pre_tab.set_index('config').loc[cur, 'rank_calm'])}"
          f", hang khung hoang {int(pre_tab.set_index('config').loc[cur, 'rank_crisis'])}"
          f", hang gop {int(pre_tab.set_index('config').loc[cur, 'rank_pre'])}")
    print(f"\nDu dieu kien (top {cut}/{len(grid)} o CA HAI giai doan): {len(eligible)}")
    if not eligible.empty:
        print(eligible.sort_values("rank_mean")[
            ["config", "rank_calm", "rank_crisis", "rank_pre"]].to_string(index=False))

    if eligible.empty:
        chosen = CURRENT
        reason = "khong cau hinh nao du dieu kien -> GIU hien tai"
    else:
        best = eligible["rank_mean"].min()
        tied = eligible[eligible["rank_mean"] == best].copy()
        # Tie-break: smallest change from the current configuration.
        tied["dist"] = (np.abs(np.log(tied["eta0"] / CURRENT[0]))
                        + np.abs(tied["polyak"] - CURRENT[1]) * 10
                        + np.abs(tied["calib"] - CURRENT[2]) * 100)
        row = tied.sort_values("dist").iloc[0]
        chosen = (row["eta0"], row["polyak"], row["calib"])
        reason = "hang trung binh thap nhat trong so du dieu kien"
    print(f"\n  -> CHON {tag(chosen)}  ({reason})")
    pre_tab.to_csv(ROOT / "results" / "tune_joint_pretrain.csv", index=False)

    # ------------------------------------------------ 2. evaluate once
    feats, labels = build_pretrain_matrix(
        frame, names, pretrain_end, horizon=HORIZON,
        vol_window=cfg["target"]["vol_window"],
        clip_sigma=cfg["features"]["winsorize_sigma"],
        scale_target=scale, target_fn=target_fn)
    seed = fit_batch_linear(feats, labels, cfg["learner"]["huber_delta"])
    eval_start = pd.Timestamp(cfg["split"]["eval_start"])
    ev, _ = run(frame, cfg, names, target_fn, scale, eval_start=eval_start,
                learn_start=eval_start, seed=seed)
    y = ev["y_true"]
    b1 = float((y - ev["B1"]).abs().mean())
    b0 = float((y - ev["B0"]).abs().mean())

    def mae(c):
        return float((y - ev[tag(c)]).abs().mean())

    print(f"\n{'=' * 84}\n  DANH GIA MOT LAN 2009-2026 (kieu M2: seed + hoc online)\n{'=' * 84}")
    for label, c in (("hien tai", CURRENT), ("da chon", chosen)):
        print(f"  {label:<9} {tag(c):<22} RelMAE vs B1 {mae(c) / b1:.4f}   vs B0 {mae(c) / b0:.4f}")

    if tag(chosen) == cur:
        verdict = "GIU cau hinh hien tai (cau hinh duoc chon trung voi hien tai)"
        p, d = np.nan, 0.0
    else:
        dm = inference.diebold_mariano(y - ev[tag(chosen)], y - ev[cur], lag)
        p, d = dm["p_value"], dm["mean_diff"]
        verdict = ("DOI sang cau hinh da chon" if (d < 0 and p < 0.05) else
                   "GIU cau hinh hien tai (khac biet nam trong nhieu)")
        print(f"  da chon - hien tai: mean diff {d:+.6f}, p={p:.4f}")

    # ------------------------------------------------ 3. transferability
    ev_mae = pd.Series({tag(c): mae(c) for c in grid})
    pre_tab["mae_eval"] = pre_tab["config"].map(ev_mae)
    pre_tab["rel_eval_B1"] = pre_tab["mae_eval"] / b1
    pre_tab["rank_eval"] = pre_tab["mae_eval"].rank().astype(int)
    rho_pre = stats.spearmanr(pre_tab["rank_pre"], pre_tab["rank_eval"])[0]
    rho_rob = stats.spearmanr(pre_tab["rank_mean"], pre_tab["rank_eval"])[0]
    best_eval = pre_tab.sort_values("mae_eval").iloc[0]
    pre_tab.to_csv(ROOT / "results" / "tune_joint_volatility.csv", index=False)

    print(f"\n  HAU KIEM chuyen giao (khong dung de chon):")
    print(f"    Spearman hang pretrain gop  vs hang 2009-2026: {rho_pre:+.2f}")
    print(f"    Spearman hang ben (TB 2 gd) vs hang 2009-2026: {rho_rob:+.2f}")
    print(f"    Tot nhat NEU nhin truoc 2009-2026: {best_eval['config']} "
          f"RelMAE {best_eval['rel_eval_B1']:.4f} (hang pretrain {int(best_eval['rank_pre'])})")
    print(f"    Khoang RelMAE cua ca 45 cau hinh tren 2009-2026: "
          f"{pre_tab['rel_eval_B1'].min():.4f} - {pre_tab['rel_eval_B1'].max():.4f}")

    print(f"\n{'=' * 84}\n  PHAN QUYET THEO TIEU CHI DA DANG KY\n{'=' * 84}")
    print(f"  -> {verdict}")
    print("\nWrote -> results/tune_joint_pretrain.csv, results/tune_joint_volatility.csv")


if __name__ == "__main__":
    main()
