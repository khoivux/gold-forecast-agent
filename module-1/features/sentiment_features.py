import re
import logging
import pandas as pd

from data_agent import config
from data_agent.storage import read_sql

logger = logging.getLogger(__name__)

# Biến toàn cục lưu FinBERT pipeline (lazy-loading: chỉ nạp khi cần)
_FINBERT_PIPELINE = None

def get_finbert_pipeline():
    """Khởi tạo và cache mô hình FinBERT."""
    global _FINBERT_PIPELINE
    if _FINBERT_PIPELINE is None:
        try:
            from transformers import BertForSequenceClassification, BertTokenizer, pipeline
            model_name = "ProsusAI/finbert"
            logger.info("⏳ Đang nạp mô hình FinBERT (%s)...", model_name)
            tokenizer = BertTokenizer.from_pretrained(model_name)
            model = BertForSequenceClassification.from_pretrained(model_name)
            _FINBERT_PIPELINE = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, return_all_scores=True)
            logger.info("✅ FinBERT đã sẵn sàng!")
        except Exception as e:
            logger.warning("Không thể nạp FinBERT (%s). Dùng fallback lexicon.", e)
            _FINBERT_PIPELINE = False
    return _FINBERT_PIPELINE if _FINBERT_PIPELINE is not False else None


CONFLICT_LEXICON: dict[str, float] = {
    "sanction": 0.25, "missile": 0.50, "nuclear": 0.80, "escalat": 0.40,
    "attack": 0.45, "war": 0.50, "troops": 0.30, "invasion": 0.70, "strike": 0.40,
}
SUPERPOWERS = ("russia", "kremlin", "moscow", "putin", "united states", "u.s.", "washington",
               "pentagon", "nato", "white house")

POS_WORDS = ("rise", "rally", "gain", "surge", "record", "ease", "cut", "boost", "recover")
NEG_WORDS = ("fall", "drop", "plunge", "crisis", "fear", "war", "sanction", "slump", "hike", "tension")


def _has(word: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(word)}", text) is not None


def headline_conflict_score(headline: str) -> float:
    t = headline.lower()
    if not any(sp in t for sp in SUPERPOWERS):
        return 0.0
    return min(sum(w for k, w in CONFLICT_LEXICON.items() if _has(k, t)), 1.0)


def headline_sentiment(headline: str) -> float:
    """Chấm điểm sắc thái bằng FinBERT (thang [-1, 1]). Fallback sang lexicon nếu chưa có thư viện."""
    pipe = get_finbert_pipeline()
    if pipe:
        try:
            # FinBERT chỉ nhận tối đa 512 tokens, cắt ngắn an toàn
            res = pipe(headline[:400])[0]
            scores = {item["label"]: item["score"] for item in res}
            # Điểm phân cực = P(positive) - P(negative)
            return round(float(scores.get("positive", 0.0) - scores.get("negative", 0.0)), 4)
        except Exception as e:
            logger.debug("Lỗi chấm điểm FinBERT trên headline '%s': %s", headline[:30], e)

    # Fallback Lexicon
    t = headline.lower()
    pos = sum(_has(w, t) for w in POS_WORDS)
    neg = sum(_has(w, t) for w in NEG_WORDS)
    return 0.0 if pos + neg == 0 else round((pos - neg) / (pos + neg), 4)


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
        return f  # feature tin tức là optional (xem config.USE_NEWS_FEATURES)
    for col in ("gdelt_tone_mean", "gdelt_goldstein_mean", "gdelt_conflict_share", "gdelt_rus_usa_conflict_share"):
        if col in p:
            f[col] = p[col]
    if "epu_daily" in p:
        # z-score expanding (causal): chỉ dùng quá khứ tới t
        mu, sd = p["epu_daily"].expanding(60).mean(), p["epu_daily"].expanding(60).std()
        f["epu_zscore"] = (p["epu_daily"] - mu) / sd

    news = read_sql("SELECT date, risk_score, tone, headline FROM news_evidence")
    if news.empty:
        f["russia_us_conflict_intensity"] = 0.0
        f["news_sentiment_mean"] = 0.0
        f["news_volume"] = 0
        return f
    # Dùng luôn risk_score và tone đã được tính và lưu trong news_evidence khi nạp
    if "risk_score" not in news.columns or news["risk_score"].isnull().all():
        news["risk_score"] = news["headline"].map(headline_conflict_score)
    if "tone" not in news.columns or news["tone"].isnull().all():
        news["tone"] = news["headline"].map(headline_sentiment)
    daily = news.groupby("date").agg(
        russia_us_conflict_intensity=("risk_score", "max"),
        news_sentiment_mean=("tone", "mean"),
        news_volume=("headline", "count"),
    )
    daily.index = pd.to_datetime(daily.index)
    f = f.join(daily, how="left")
    # Ngày không có tin => trung lập (không bfill)
    return f.fillna({"russia_us_conflict_intensity": 0.0, "news_sentiment_mean": 0.0, "news_volume": 0})
