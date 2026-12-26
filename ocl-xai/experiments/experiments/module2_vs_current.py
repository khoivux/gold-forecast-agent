"""Round 34: module-2's models against the current model, on module-2's own data.

Module-2 (branch fix/module1-module2-compatibility, commit 6fa4144) trains six
batch regressors - linear regression, random forest, gradient boosting,
AdaBoost, XGBoost, LightGBM - on data-pipeline's feature store
(features_point_in_time: 22 features, next-session simple return, 2018 ->),
with a 5-fold TimeSeriesSplit, refitting on each fold. The parquet itself is
not in the repository, so it is rebuilt here with data-pipeline's own formulas
(features/*.py, data_agent/cleaner.py, config.py) from ocl-xai's raw files,
which come from the same sources (Yahoo, FRED, GPR). Three forced
differences, also in results/preregistration.log, round 34:

* FEDFUNDS (monthly) is the monthly mean of the NY Fed EFFR - which is how
  FEDFUNDS is defined - with data-pipeline's 30-day lag;
* the three news columns are 0, which is what data-pipeline writes when no news
  has been back-filled;
* CPI year-on-year uses the full CPI history, so 2018 is not NaN.

Everything is scored on the same days: the union of the five test folds.
Arms: B1 (zero), B0 (expanding mean of the target, data-pipeline data only),
"always up", module-2's six models with their own parameters, the project's
chosen M2 (PassiveAggressive on 8 core inputs, pretrained 2003-2008, online),
and M2's online recipe on data-pipeline's 22 features ("ONL-22": causal
standardisation, target divided by vol20, PassiveAggressive with Polyak
averaging, seeded on module-2's first training fold) - which separates the
model from the data. Then three diagnostics for *why* module-2 loses.

    python experiments/module2_vs_current.py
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

from core.normalizer import RunningStandardizer                    # noqa: E402
from core.pretrain import fit_batch_linear                         # noqa: E402
from data_io.align import load                                     # noqa: E402
from data_io.drivers import load_effr                              # noqa: E402
from experiments.fix_scaling import compare, run_task              # noqa: E402
from experiments.select_return_model import ORIGINAL               # noqa: E402
from learners.online import build_schema, make_learner, seed_linear_weights  # noqa: E402
from metrics import inference                                      # noqa: E402

RAW = ROOT / "data" / "raw"
START = pd.Timestamp("2018-01-01")          # data-pipeline DATA_START_DATE
FFILL_LIMIT = 3
LEVEL_FEATURES = ["gold_silver_ratio", "tips_real_yield", "yield_curve_slope", "cpi_yoy_latest",
                  "fed_funds_rate", "gold_rsi_14", "gold_macd_diff", "gold_volatility_30d"]


# ----------------------------------------------------------------- data-pipeline data

def _raw(name: str) -> pd.Series:
    s = pd.read_csv(RAW / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0].astype(float)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _asof(series: pd.Series, anchor: pd.DatetimeIndex, lag_days: int) -> pd.Series:
    """data-pipeline load_macro_point_in_time: available = date + lag, merge_asof backward."""
    avail = series.copy()
    avail.index = avail.index + pd.Timedelta(days=lag_days)
    avail = avail[~avail.index.duplicated(keep="last")].sort_index()
    return avail.reindex(avail.index.union(anchor)).ffill().reindex(anchor)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def _macd_diff(close: pd.Series) -> pd.Series:
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return macd - macd.ewm(span=9, adjust=False).mean()


def module1_features() -> pd.DataFrame:
    """data-pipeline's features_point_in_time, rebuilt (see module docstring)."""
    gold = _raw("gold")
    gold = gold[gold.index >= START]
    wide = pd.DataFrame({"gold_close": gold})
    for name in ("dxy", "vix", "oil", "sp500", "silver"):
        wide[f"{name}_close"] = _raw(name).reindex(wide.index.union(_raw(name).index)).reindex(wide.index)
    wide = wide.ffill(limit=FFILL_LIMIT)
    anchor = wide.index

    us10y, us02y = _asof(_raw("nominal_10y"), anchor, 1), _asof(_raw("nominal_2y"), anchor, 1)
    tips = _asof(_raw("real_yield"), anchor, 1)
    effr = load_effr(RAW / "nguon_moi" / "fedfunds" / "effr_nyfed.csv")
    fedfunds = effr.resample("MS").mean()                  # FEDFUNDS = monthly mean of EFFR
    fed = _asof(fedfunds, anchor, 30)
    # 252 gold sessions back, so the year before 2018 comes from gold's own calendar
    long_anchor = _raw("gold").index
    long_anchor = long_anchor[long_anchor >= START - pd.Timedelta(days=500)]
    cpi = _asof(_raw("cpi"), long_anchor, 45).pct_change(252, fill_method=None).reindex(anchor)
    gprd = _asof(_raw("gpr"), anchor, 1)

    g = wide["gold_close"]
    f = pd.DataFrame(index=anchor)
    f["gold_return_24h"] = g.pct_change()
    f["gold_momentum_7d"] = g.pct_change(5)
    f["gold_volatility_30d"] = np.log(g).diff().rolling(21).std()
    f["gold_rsi_14"] = _rsi(g)
    f["gold_macd_diff"] = _macd_diff(g)
    f["dxy_return_24h"] = wide["dxy_close"].pct_change()
    f["dxy_momentum_7d"] = wide["dxy_close"].pct_change(5)
    f["dxy_volatility_14d"] = wide["dxy_close"].pct_change().rolling(10).std()
    f["vix_change_24h"] = wide["vix_close"].pct_change()
    f["sp500_return_24h"] = wide["sp500_close"].pct_change()
    f["oil_return_24h"] = wide["oil_close"].pct_change()
    f["silver_return_24h"] = wide["silver_close"].pct_change()
    f["gold_silver_ratio"] = g / wide["silver_close"]
    f["us10y_yield_change_24h"] = us10y.diff()
    f["tips_real_yield"] = tips
    f["yield_curve_slope"] = us10y - us02y
    f["cpi_yoy_latest"] = cpi
    f["fed_funds_rate"] = fed
    lo, hi = gprd.expanding().min(), gprd.expanding().max()
    f["geopolitical_risk_score"] = ((gprd - lo) / (hi - lo)).clip(0, 1)
    f["russia_us_conflict_intensity"] = 0.0
    f["news_sentiment_mean"] = 0.0
    f["news_volume"] = 0
    f["target_return"] = g.shift(-1) / g - 1
    f["gold_close"] = g
    f = f.iloc[30:]                                         # data-pipeline drops the rolling warm-up
    return f.dropna()


# --------------------------------------------------------------- module-2 models

def module2_models(capacity: str = "module2") -> dict:
    """The six factories of module-2/models/*.py, parameters copied verbatim."""
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import (AdaBoostRegressor, GradientBoostingRegressor,
                                  RandomForestRegressor)
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    if capacity == "small":   # diagnostic: same families, far less capacity
        return {
            "RandomForest": lambda: RandomForestRegressor(200, max_depth=3, min_samples_leaf=50,
                                                          random_state=42, n_jobs=-1),
            "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=2,
                                                                  learning_rate=0.01, random_state=42),
            "XGBoost": lambda: xgb.XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.01,
                                                random_state=42, n_jobs=-1, verbosity=0),
        }
    return {
        "LinearRegression": lambda: LinearRegression(),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "GradientBoosting": lambda: GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                                              learning_rate=0.05, random_state=42),
        "AdaBoost": lambda: AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4, random_state=42),
                                              n_estimators=200, learning_rate=0.05, random_state=42),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                                            colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                            random_state=42, n_jobs=-1, verbosity=0),
        "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                                              colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                                              random_state=42, n_jobs=-1, verbose=-1),
    }


def walk_forward(data: pd.DataFrame, features: list[str], models: dict,
                 shuffle_labels: bool = False) -> pd.DataFrame:
    """module-2's protocol: TimeSeriesSplit(5), refit every fold, no scaling."""
    from sklearn.model_selection import TimeSeriesSplit
    rng = np.random.default_rng(0)
    out = pd.DataFrame(index=data.index, columns=list(models), dtype=float)
    out["fold"] = np.nan
    for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=5).split(data)):
        x_tr, x_te = data.iloc[tr][features], data.iloc[te][features]
        y_tr = data.iloc[tr]["target_return"].to_numpy()
        if shuffle_labels:
            y_tr = rng.permutation(y_tr)
        for name, factory in models.items():
            model = factory()
            model.fit(x_tr, y_tr)
            out.iloc[te, out.columns.get_loc(name)] = model.predict(x_te)
        out.iloc[te, out.columns.get_loc("fold")] = fold
    return out.dropna(subset=["fold"])


# ------------------------------------------------------- M2's online recipe on M1

def online_on_module1(data: pd.DataFrame, first_test: pd.Timestamp) -> pd.Series:
    """ONL-22: M2's online recipe (no drift controller) on data-pipeline's 22 features."""
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    tcfg = config["tasks"]["return"]
    config["learner"]["params"]["passive_aggressive"] = dict(tcfg["params"])
    features = [c for c in data.columns if c not in ("target_return", "gold_close")]
    x_all = data[features].to_numpy(dtype=float)
    gold = _raw("gold")
    sigma = (np.log(gold).diff().rolling(20).std(ddof=1)        # vol20 known at t
             .reindex(data.index).clip(lower=1e-4).to_numpy())
    y_log = np.log1p(data["target_return"].to_numpy())
    clip = config["features"]["winsorize_sigma"]

    scaler = RunningStandardizer(len(features), clip_sigma=clip)
    pre = data.index < first_test
    rows = []
    for i in np.flatnonzero(pre):                     # causal standardisation of the seed set
        rows.append(scaler.transform(x_all[i]))
        scaler.update(x_all[i])
    seed_x, seed_y = np.vstack(rows), y_log[pre] / sigma[pre]
    learner = make_learner("passive_aggressive", build_schema(features), config, "ONL-22")
    coef, intercept = fit_batch_linear(seed_x, seed_y, config["learner"]["huber_delta"])
    seed_linear_weights(learner, coef, intercept)

    preds = {}
    pending = None
    for i in np.flatnonzero(~pre):
        if pending is not None:                       # yesterday's label has matured: learn it
            learner.learn(*pending)
        z = scaler.transform(x_all[i])
        preds[data.index[i]] = np.expm1(learner.predict(z) * sigma[i])
        scaler.update(x_all[i])
        pending = (z, y_log[i] / sigma[i])
    return pd.Series(preds, name="ONL-22")


def chosen_m2() -> pd.Series:
    """The project's chosen log-return model, as a simple-return forecast."""
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    pred, _ = run_task("return", config, load(ORIGINAL), None)
    return np.expm1(pred["M2"]).rename("M2 (hien tai)")


# --------------------------------------------------------------------- scoring

def score(y: np.ndarray, table: pd.DataFrame, b0: np.ndarray, ref: np.ndarray,
          price: np.ndarray) -> pd.DataFrame:
    up = y > 0
    rows = []
    for arm in table.columns:
        f = table[arm].to_numpy(dtype=float)
        e = y - f
        usd = price * e                      # simple-return error x P_t = error of the implied price
        hit = (f > 0) == up
        w, l = int((hit & ~up).sum()), int((~hit & up).sum())
        row = {"arm": arm, "MAE %": 100 * np.mean(np.abs(e)), "MSE %^2": 1e4 * np.mean(e ** 2),
               "RMSE %": 100 * np.sqrt(np.mean(e ** 2)),
               "MAE USD": np.mean(np.abs(usd)), "MSE USD^2": np.mean(usd ** 2), "RMSE USD": np.sqrt(np.mean(usd ** 2)),
               "R2oos vs B0 %": 100 * inference.r2_oos_vs(y, b0, f), "DA %": 100 * hit.mean(),
               "p DA vs luon tang": binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else np.nan,
               "do lon du bao %": 100 * np.mean(np.abs(f))}
        if arm != "B0":
            row["p MAE vs B0"] = compare(y, f, b0, 5)["p_mae"]
        if arm != "M2 (hien tai)":
            c = compare(y, f, ref, 5)
            row["MAE vs M2 %"] = -100 * c["mae_gain"]       # + = worse than the current model
            row["p MAE vs M2"] = c["p_mae"]
            row["MSE vs M2 %"] = -100 * c["mse_gain"]
            row["p MSE vs M2"] = c["p_mse"]
            ref_hit = (ref > 0) == up
            w2, l2 = int((hit & ~ref_hit).sum()), int((~hit & ref_hit).sum())
            row["p DA vs M2"] = binomtest(w2, w2 + l2, 0.5).pvalue if w2 + l2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("arm")


def main() -> None:
    data = module1_features()
    features = [c for c in data.columns if c not in ("target_return", "gold_close")]
    print(f"Du lieu kieu data-pipeline: {len(data)} dong x {len(features)} feature, "
          f"{data.index[0].date()} -> {data.index[-1].date()}")

    m2_models = module2_models()
    preds = walk_forward(data, features, m2_models)
    test_days = preds.index
    first_test = test_days[0]
    y = data.loc[test_days, "target_return"].to_numpy()
    past_mean = data["target_return"].expanding().mean().shift(1)     # B0: only data-pipeline data, causal
    table = pd.DataFrame(index=test_days)
    table["B1"] = 0.0
    table["B0"] = past_mean.reindex(test_days).to_numpy()
    for name in m2_models:
        table[name] = preds[name]
    table["M2 (hien tai)"] = chosen_m2().reindex(test_days)
    table["ONL-22"] = online_on_module1(data, first_test).reindex(test_days)
    # Other ocl-xai log-return models, from their own runs on the original dataset
    # (rounds 31 and 33): converted to simple returns like M2.
    other = pd.read_csv(ROOT / "results" / "pretrain_2017_predictions.csv", index_col=0, parse_dates=True)
    table["M2 pretrain 2017"] = np.expm1(other["M2-P17"]).reindex(test_days)
    table["RF-OL (ARF)"] = np.expm1(other["RF-P08"]).reindex(test_days)
    keep = table.notna().all(axis=1)
    table, y = table[keep], data.loc[table.index[keep], "target_return"].to_numpy()

    print(f"Ngay test chung (hop 5 fold): {len(y)} phien {table.index[0].date()} -> {table.index[-1].date()}"
          f" | luon tang {100 * np.mean(y > 0):.2f}%")
    price = data.loc[table.index, "gold_close"].to_numpy()
    main_table = score(y, table, table["B0"].to_numpy(), table["M2 (hien tai)"].to_numpy(), price)
    error_cols = ["MAE %", "MSE %^2", "RMSE %", "MAE USD", "MSE USD^2", "RMSE USD", "DA %", "R2oos vs B0 %"]
    print("\nSai so va dung huong (B0 doan 'tang' moi ngay => DA cua B0 = 'luon tang'):")
    print(main_table[error_cols].round(4).to_string())
    print("\nKiem dinh (DM HAC lag 5 cho MAE/MSE; dau cho DA):")
    test_cols = ["MAE vs M2 %", "p MAE vs M2", "MSE vs M2 %", "p MSE vs M2", "p DA vs M2", "p MAE vs B0",
                 "p DA vs luon tang", "do lon du bao %"]
    print(main_table[test_cols].round(4).to_string())

    # module-2's own report: metrics averaged over the folds, no baseline
    folds = preds.loc[table.index, "fold"].to_numpy()
    own = {}
    for name in m2_models:
        e = y - table[name].to_numpy()
        own[name] = {"MAE % (TB fold)": np.mean([100 * np.mean(np.abs(e[folds == k])) for k in range(5)]),
                     "DA % (TB fold)": np.mean([100 * np.mean((table[name].to_numpy()[folds == k] > 0)
                                                              == (y[folds == k] > 0)) for k in range(5)])}
    print("\nCach module-2 tu bao cao (trung binh 5 fold, khong baseline):")
    print(pd.DataFrame(own).T.round(4).to_string())

    # diagnostics: why module-2 loses
    print("\nCHAN DOAN (vi sao kem):")
    b0 = table["B0"].to_numpy()
    no_level = [f for f in features if f not in LEVEL_FEATURES]
    diag = {"(i) bo 8 feature muc": walk_forward(data, no_level, m2_models),
            "(ii) do phuc tap nho": walk_forward(data, features, module2_models("small")),
            "(iii) nhan bi xao tron": walk_forward(data, features, m2_models, shuffle_labels=True)}
    rows = []
    for label, d in diag.items():
        for name in [c for c in d.columns if c != "fold"]:
            f = d.loc[table.index, name].to_numpy()
            rows.append({"chan doan": label, "model": name, "MAE %": 100 * np.mean(np.abs(y - f)),
                         "MAE goc %": 100 * np.mean(np.abs(y - table[name].to_numpy())) if name in table else np.nan,
                         "MAE / B0": np.mean(np.abs(y - f)) / np.mean(np.abs(y - b0))})
    diag_table = pd.DataFrame(rows)
    print(diag_table.round(4).to_string(index=False))

    main_table.to_csv(ROOT / "results" / "module2_vs_current.csv")
    diag_table.to_csv(ROOT / "results" / "module2_vs_current_diag.csv", index=False)
    print("\nWrote -> results/module2_vs_current.csv, results/module2_vs_current_diag.csv")


if __name__ == "__main__":
    main()
