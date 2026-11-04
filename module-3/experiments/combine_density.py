"""Combine the direction forecast and the magnitude forecast into one density.

The project's two tasks are the mean and the scale of a single predictive
distribution, and they are measured over the same five sessions, so they can be
joined with no free parameter:

    sigma_hat_daily = RV_20_past * exp(y_hat_vol)
    sigma_hat_5day  = sigma_hat_daily * sqrt(5)
    mu_hat          = y_hat_return

The run is a 2 x 4 grid, which is the design that answers the question rather
than merely producing numbers: two choices of location (the zero forecast, and
the best return model) crossed with four choices of scale (persistence, and the
three volatility models). If the directional task really has no skill and the
volatility task really has some, the table must show the columns moving and the
rows standing still.

Everything is reported under a Gaussian law and under filtered historical
simulation. Five-session gold returns are fat-tailed, so a Gaussian 95%
interval will under-cover and Kupiec will reject it for reasons that have
nothing to do with the model; a conclusion is only called a conclusion when it
survives both.

    python experiments/combine_density.py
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

from data_io.align import load                      # noqa: E402
from metrics import density, inference              # noqa: E402

RETURN_RUN = "return_h5_core"
VOL_RUN = "volatility_h5_vol"
HORIZON = 5
REF_WINDOW = 20          # must match volatility_target's `ref`
LEVELS = (0.80, 0.95)


def realised_vol_20(frame: pd.DataFrame) -> pd.Series:
    """``RV_20`` as the volatility target's denominator defines it.

    Twenty daily returns ending at ``t``, so it is known at ``t`` and carries no
    look-ahead. It has to be recomputed here rather than read from a results
    file because it is the denominator the forecast ratio is relative to —
    getting it wrong would silently rescale every interval.
    """
    prices = frame["gold_price"].to_numpy(dtype=float)
    out = np.full(len(prices), np.nan)
    for t in range(REF_WINDOW, len(prices)):
        window = prices[t - REF_WINDOW:t + 1]
        out[t] = np.std(np.diff(np.log(window)), ddof=1)
    return pd.Series(out, index=frame.index, name="rv20")


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "config/online_config.yaml").read_text(encoding="utf-8")
    )
    seed = config["output"]["random_seed"]

    ret = pd.read_csv(ROOT / f"results/{RETURN_RUN}/predictions.csv",
                      index_col=0, parse_dates=True)
    vol = pd.read_csv(ROOT / f"results/{VOL_RUN}/predictions.csv",
                      index_col=0, parse_dates=True)
    frame = load(ROOT / config["data"]["processed_file"])
    rv20 = realised_vol_20(frame)

    index = ret.index.intersection(vol.index).intersection(
        rv20.dropna().index
    )
    ret, vol, rv20 = ret.loc[index], vol.loc[index], rv20.loc[index]
    y = ret["y_true"].to_numpy(dtype=float)       # realised 5-session log return
    scale0 = rv20.to_numpy(dtype=float) * np.sqrt(HORIZON)

    print(f"Ghep {RETURN_RUN} + {VOL_RUN}")
    print(f"  {len(index)} phien  {index[0].date()} -> {index[-1].date()}")
    print(f"  sd(y_5) thuc te = {y.std():.4f}   sigma persistence TB = {scale0.mean():.4f}")

    locations = {
        "mu=0": np.zeros(len(index)),
        "mu=M1a": ret["M1a"].to_numpy(dtype=float),
    }
    scales = {"sig=RV20": scale0}
    for name in ("M1a", "M2", "M3"):
        if name in vol.columns:
            scales[f"sig={name}"] = (
                rv20.to_numpy(dtype=float)
                * np.exp(vol[name].to_numpy(dtype=float))
                * np.sqrt(HORIZON)
            )

    # The log-score split below shows every scale forecast is too narrow, so each
    # one also appears variance-calibrated. Without this the table would report
    # that sharper intervals are better while quietly under-covering.
    for name in [k for k in list(scales) if k != "sig=RV20"]:
        scales[f"{name}+cal"] = density.variance_calibration(
            y, scales[name], alpha=config["metrics"]["fading_alpha"]
        )

    # Reference cell: no direction, volatility persistence. This is the honest
    # density baseline - "gold is a coin flip and next week looks like last
    # month" - and every other cell is measured against it.
    base_crps = density.crps_gaussian(y, locations["mu=0"], scales["sig=RV20"])

    # ------------------------------------------------------- the 2 x 4 grid
    rows = []
    for lname, mu in locations.items():
        for sname, sigma in scales.items():
            crps = density.crps_gaussian(y, mu, sigma)
            parts = density.log_score_parts(y, mu, sigma)
            # CRPS is non-negative, so the existing DM and bootstrap helpers --
            # which take absolute values internally -- give exactly the paired
            # test and the CI on RelCRPS with no modification.
            dm = inference.diebold_mariano(
                pd.Series(crps), pd.Series(base_crps),
                config["metrics"]["diebold_mariano"]["newey_west_lag"],
            )
            lo, hi = inference.moving_block_bootstrap_ci(
                pd.Series(crps), pd.Series(base_crps),
                block_length=config["metrics"]["bootstrap"]["block_length"],
                n_resamples=config["metrics"]["bootstrap"]["n_resamples"],
                confidence=config["metrics"]["bootstrap"]["confidence"],
                seed=seed,
            )
            rows.append({
                "location": lname, "scale": sname,
                "rel_crps": density.rel_crps(crps, base_crps),
                "ci_low": lo, "ci_high": hi, "dm_p": dm["p_value"],
                "log_score": parts["log_score"],
                "scale_term": parts["scale_term"],
                "location_term": parts["location_term"],
                "mean_z2": parts["mean_z2"],
            })

    grid = pd.DataFrame(rows)
    print(f"\n{'=' * 86}")
    print("  RelCRPS  (vs mu=0, sig=RV20;  <1 tot hon,  THAP la TOT)")
    print("=" * 86)
    print(grid.pivot(index="location", columns="scale",
                     values="rel_crps").round(4).to_string())
    print("\n  Chi tiet:")
    print(grid.set_index(["location", "scale"])[
        ["rel_crps", "ci_low", "ci_high", "dm_p"]].round(4).to_string())

    # ------------------------------------- where does the gain come from?
    print(f"\n{'=' * 86}")
    print("  TACH LOG SCORE:  -log p = [do lon] + [huong]   (thap la tot)")
    print("=" * 86)
    print(grid.set_index(["location", "scale"])[
        ["log_score", "scale_term", "location_term", "mean_z2"]
    ].round(4).to_string())
    print("\n  mean_z2 ~ 1 la hieu chuan dung; >1 khoang qua hep, <1 qua rong")

    ref = grid[(grid.location == "mu=0") & (grid.scale == "sig=RV20")].iloc[0]
    best = grid.loc[grid["rel_crps"].idxmin()]
    d_scale = best["scale_term"] - ref["scale_term"]
    d_loc = best["location_term"] - ref["location_term"]
    total = d_scale + d_loc
    # No percentage shares here: the two terms can have opposite signs and nearly
    # cancel, and a share of a near-zero net is an arbitrarily large number.
    print(f"\n  O tot nhat theo CRPS: {best['location']} / {best['scale']}")
    print(f"    hang DO LON thay doi : {d_scale:+.4f}   "
          f"({'tot hon' if d_scale < 0 else 'te hon'})")
    print(f"    hang HUONG  thay doi : {d_loc:+.4f}   "
          f"({'tot hon' if d_loc < 0 else 'te hon'})")
    print(f"    rong             : {total:+.4f}")
    if d_scale < 0 < d_loc:
        print("    -> sac net hon nhung phu thieu hon: hai hang trien tieu nhau.")
        print("       Day la ly do phai co cot '+cal'.")

    # --------------------------------------------------- intervals, Gaussian
    print(f"\n{'=' * 86}")
    print("  KHOANG DU BAO -- Gaussian")
    print("=" * 86)
    interval_rows = []
    from scipy import stats as sps
    for sname, sigma in scales.items():
        for level in LEVELS:
            z = sps.norm.ppf(0.5 + level / 2.0)
            rep = density.interval_report(y, -z * sigma, z * sigma, level,
                                          horizon=HORIZON)
            interval_rows.append({"law": "gauss", "scale": sname, **rep})
    intervals = pd.DataFrame(interval_rows)
    print(intervals.set_index(["scale", "nominal"])[
        ["coverage", "kupiec_p", "christoffersen_p", "mean_width", "interval_score"]
    ].round(4).to_string())

    # ------------------------------------------------------- intervals, FHS
    print(f"\n{'=' * 86}")
    print("  KHOANG DU BAO -- Filtered Historical Simulation (khong gia dinh phan phoi)")
    print("=" * 86)
    fhs_rows, fhs_crps = [], {}
    for sname, sigma in scales.items():
        standardised = y / np.maximum(sigma, 1e-12)
        draws = density.fhs_draws(standardised, sigma, np.zeros(len(y)),
                                  n_draws=1000, warmup=250, seed=seed)
        valid = np.isfinite(draws[:, 0])
        fhs_crps[sname] = (valid, density.crps_ensemble(y[valid], draws[valid]))
        for level in LEVELS:
            q = np.nanquantile(draws[valid],
                               [0.5 - level / 2, 0.5 + level / 2], axis=1)
            rep = density.interval_report(y[valid], q[0], q[1], level,
                                          horizon=HORIZON)
            fhs_rows.append({"law": "fhs", "scale": sname, **rep})
    fhs = pd.DataFrame(fhs_rows)
    print(fhs.set_index(["scale", "nominal"])[
        ["coverage", "kupiec_p", "christoffersen_p", "mean_width", "interval_score"]
    ].round(4).to_string())

    base_valid, base_fhs = fhs_crps["sig=RV20"]
    print("\n  RelCRPS duoi FHS (de so voi Gaussian o tren):")
    for sname, (valid, crps) in fhs_crps.items():
        shared = valid & base_valid
        print(f"    {sname:<11} {density.rel_crps(crps[shared[valid]], base_fhs[shared[base_valid]]):.4f}")

    # -------------------------------------------------- direction, retested
    print(f"\n{'=' * 86}")
    print("  HUONG: Cumby-Modest (co tinh do lon), so voi hit rate thuan")
    print("=" * 86)
    dir_rows = []
    for name in ("M1a", "M1b", "M2", "M3"):
        if name not in ret.columns:
            continue
        pred = ret[name].to_numpy(dtype=float)
        cm = density.cumby_modest(
            y, pred, config["metrics"]["diebold_mariano"]["newey_west_lag"]
        )
        mask = y != 0
        hit = 100.0 * float(np.mean(np.sign(pred[mask]) == np.sign(y[mask])))
        share_up = float(np.mean(y[mask] > 0))
        dir_rows.append({
            "config": name, "hit_pct": hit,
            "base_rate": 100.0 * max(share_up, 1 - share_up),
            "skill": hit - 100.0 * max(share_up, 1 - share_up),
            "cm_b": cm["b"], "cm_t": cm["t_stat"], "cm_p": cm["p_value"],
        })
    direction = pd.DataFrame(dir_rows).set_index("config")
    print(direction.round(4).to_string())
    print("\n  cm_b = loi suat TB thu duoc moi lan doi theo tin hieu (don vi log-return)")
    print("  cm_p < 0.05 moi la co ky nang dinh huong that")

    out = ROOT / "results"
    grid.to_csv(out / "density_grid.csv", index=False)
    pd.concat([intervals, fhs]).to_csv(out / "density_intervals.csv", index=False)
    direction.to_csv(out / "density_direction.csv")
    print("\nWrote -> results/density_grid.csv, density_intervals.csv, "
          "density_direction.csv")


if __name__ == "__main__":
    main()
