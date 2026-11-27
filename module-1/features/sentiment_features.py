"""Feature địa chính trị/bất định: GPR (luôn có) + nhánh OPTIONAL GDELT Events daily & EPU (USE_NEWS_FEATURES)."""
import pandas as pd

from data_agent import config


def normalize_gpr(gprd: pd.Series) -> pd.Series:
    """Chuẩn hóa expanding min-max: tại t chỉ dùng min/max quá khứ => không rò rỉ."""
    lo, hi = gprd.expanding().min(), gprd.expanding().max()
    return ((gprd - lo) / (hi - lo)).clip(0, 1)


def build_sentiment_features(p: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=p.index)
    f["geopolitical_risk_score"] = normalize_gpr(p["gprd"]) if "gprd" in p else float("nan")
    f["gpr_threat_score"] = normalize_gpr(p["gprd_threat"]) if "gprd_threat" in p else float("nan")
    f["gpr_act_score"] = normalize_gpr(p["gprd_act"]) if "gprd_act" in p else float("nan")
    if not config.USE_NEWS_FEATURES:
        return f  # chỉ số dựng từ báo chí (GDELT Events, EPU) là optional (xem config.USE_NEWS_FEATURES)
    for col in ("gdelt_tone_mean", "gdelt_goldstein_mean", "gdelt_conflict_share", "gdelt_rus_usa_conflict_share"):
        if col in p:
            f[col] = p[col]
    if "epu_daily" in p:
        # z-score expanding (causal): chỉ dùng quá khứ tới t
        mu, sd = p["epu_daily"].expanding(60).mean(), p["epu_daily"].expanding(60).std()
        f["epu_zscore"] = (p["epu_daily"] - mu) / sd
    return f
