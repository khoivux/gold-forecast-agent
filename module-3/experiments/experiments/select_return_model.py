"""Round 29: pick ONE daily log-return model, by a rule fixed in advance, on assets not used to pick it.

The user wants a single model whose log-return forecast gives every metric
(direction accuracy, MAE, RMSE, R^2). On gold the metrics disagree — M2 has the
lowest MAE, the historical mean the lowest RMSE, a two-year trend the best
direction accuracy — and gold 2009-2026 has been looked at too often to settle
it. Three candidates are fixed beforehand (results/preregistration.log):

    B0    expanding historical mean of log returns (the benchmark)
    M2    the project's configuration (PassiveAggressive, 8 core features)
    R504  rolling 504-session mean — B2's window, in the config since the start

and judged on ten futures markets the selection never used: silver (raw
price), platinum, palladium, copper, WTI, natural gas, corn, wheat, soybeans,
coffee. Each replaces ``gold_price`` in the ORIGINAL dataset; the exogenous
series stay. A candidate replaces B0 only if its pooled direction accuracy is
better with p < 0.05 (sign test on the days the two disagree) and its pooled
MAE and RMSE are within 0.5% of B0. Gold is reported for reference only.

Post-hoc (after the pre-registered run): Yahoo's platinum and palladium series
go stale for days at a time in 2008-2009 and then jump. The pipeline scales
returns by the 20-session volatility, which collapses towards zero on stale
stretches, so the scaled mean that B0 learns blows up (B0 forecast 8% a day for
platinum in 2009). ``--exclude`` reruns the pooled test without such assets;
the data-quality columns (share of zero returns, largest |B0| forecast) are
printed for every asset.

    python experiments/select_return_model.py
    python experiments/select_return_model.py --exclude "bach kim,palladium"
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from data_io.align import load                                     # noqa: E402
from experiments.fix_scaling import run_task                       # noqa: E402
from metrics import inference                                      # noqa: E402

ORIGINAL = ROOT / "data" / "processed" / "v1_truoc_vong27" / "gold_daily.csv"
ASSETS = {"bac": "silver.csv", "bach kim": "holdout_platinum.csv", "palladium": "holdout_palladium.csv",
          "dong": "holdout_copper.csv", "dau WTI": "holdout_wti.csv", "khi tu nhien": "holdout_natgas.csv",
          "ngo": "holdout_corn.csv", "lua mi": "holdout_wheat.csv", "dau tuong": "holdout_soybean.csv",
          "ca phe": "holdout_coffee.csv"}
WINDOW = 504
CANDIDATES = ("M2", "R504")


def asset_frame(base: pd.DataFrame, file: str | None) -> pd.DataFrame:
    if file is None:
        return base
    raw = pd.read_csv(ROOT / "data" / "raw" / file, index_col=0, parse_dates=True).iloc[:, 0]
    raw = raw[raw > 0].sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    frame = base.copy()
    frame["gold_price"] = raw.reindex(base.index, method="ffill")
    return frame.dropna(subset=["gold_price"])


def forecasts(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    pred, _ = run_task("return", config, frame, None)
    r = np.log(frame["gold_price"]).diff()
    pred["R504"] = r.rolling(WINDOW).mean().reindex(pred.index)   # known at emission
    return pred[["y_true", "B1", "B0", "M2", "R504"]].dropna()


def metrics(pred: pd.DataFrame) -> dict:
    y = pred["y_true"].to_numpy()
    out = {"n": len(y), "up": float((y > 0).mean())}
    for arm in ("B0",) + CANDIDATES:
        f = pred[arm].to_numpy()
        e = y - f
        out[arm] = {"sae": float(np.abs(e).sum()), "sse": float((e ** 2).sum()),
                    "hit": int(((f > 0) == (y > 0)).sum())}
        if arm != "B0":
            b0 = (pred["B0"].to_numpy() > 0) == (y > 0)
            hit = (f > 0) == (y > 0)
            out[arm]["wins"] = int((hit & ~b0).sum())        # arm right, B0 wrong
            out[arm]["loses"] = int((~hit & b0).sum())
            out[arm]["dm_mae_p"] = inference.diebold_mariano(
                pd.Series(e), pd.Series(y - pred["B0"].to_numpy()), 5)["p_value"]
    return out


def main() -> None:
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    base = load(ORIGINAL)
    exclude = set()
    if "--exclude" in sys.argv:
        exclude = {a.strip() for a in sys.argv[sys.argv.index("--exclude") + 1].split(",")}
    rows, pooled = [], {a: {"sae": 0.0, "sse": 0.0, "hit": 0, "wins": 0, "loses": 0} for a in ("B0",) + CANDIDATES}
    n_total = 0
    for asset, file in [("VANG (tham khao)", None)] + list(ASSETS.items()):
        pred = forecasts(asset_frame(base, file), config)
        m = metrics(pred)
        line = {"asset": asset, "n": m["n"], "up_share": m["up"],
                "zero_return_share": float((pred["y_true"] == 0).mean()),
                "max_abs_b0_pct": float(100 * pred["B0"].abs().max())}
        for arm in ("B0",) + CANDIDATES:
            line[f"{arm}_mae"] = 100 * m[arm]["sae"] / m["n"]
            line[f"{arm}_rmse"] = 100 * np.sqrt(m[arm]["sse"] / m["n"])
            line[f"{arm}_da"] = 100 * m[arm]["hit"] / m["n"]
            if arm != "B0":
                line[f"{arm}_r2oos"] = 100 * (1 - m[arm]["sse"] / m["B0"]["sse"])
                line[f"{arm}_dm_mae_p"] = m[arm]["dm_mae_p"]
        rows.append(line)
        print(f"{asset:<16} n={m['n']:>4} tang {100*m['up']:4.1f}% | DA B0 {line['B0_da']:5.2f} M2 {line['M2_da']:5.2f} "
              f"R504 {line['R504_da']:5.2f} | MAE/B0 M2 {line['M2_mae']/line['B0_mae']:.4f} R504 "
              f"{line['R504_mae']/line['B0_mae']:.4f} | R2oos M2 {line['M2_r2oos']:+.2f}% R504 {line['R504_r2oos']:+.2f}%"
              f" | ngay r=0 {100*line['zero_return_share']:.1f}% max|B0| {line['max_abs_b0_pct']:.2f}%")
        if file is None or asset in exclude:
            continue
        n_total += m["n"]
        for arm in ("B0",) + CANDIDATES:
            for k in ("sae", "sse", "hit"):
                pooled[arm][k] += m[arm][k]
            if arm != "B0":
                pooled[arm]["wins"] += m[arm]["wins"]
                pooled[arm]["loses"] += m[arm]["loses"]

    print(f"\nGOP 10 tai san ({n_total} phien):")
    chosen, best_da = "B0", None
    for arm in CANDIDATES:
        p = pooled[arm]
        da = p["hit"] / n_total
        da0 = pooled["B0"]["hit"] / n_total
        p_sign = binomtest(p["wins"], p["wins"] + p["loses"], 0.5, alternative="greater").pvalue
        mae_r = p["sae"] / pooled["B0"]["sae"]
        rmse_r = np.sqrt(p["sse"] / pooled["B0"]["sse"])
        ok = da > da0 and p_sign < 0.05 and mae_r <= 1.005 and rmse_r <= 1.005
        print(f"  {arm:<5} DA {100*da:.2f}% vs B0 {100*da0:.2f}% (dung khi B0 sai {p['wins']}, sai khi B0 dung "
              f"{p['loses']}, p={p_sign:.4f}) | MAE/B0 {mae_r:.4f} | RMSE/B0 {rmse_r:.4f} -> {'DAT' if ok else 'khong dat'}")
        if ok and (best_da is None or da > best_da):
            chosen, best_da = arm, da
    print(f"\n=> MO HINH LOG RETURN CHOT (theo dang ky): {chosen}")
    suffix = "_loai_loi" if exclude else ""
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"select_return_model{suffix}.csv", index=False)
    print(f"Wrote -> results/select_return_model{suffix}.csv")


if __name__ == "__main__":
    main()
