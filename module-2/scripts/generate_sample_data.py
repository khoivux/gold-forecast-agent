"""
Script tạo dữ liệu mẫu (synthetic) để test toàn bộ training pipeline.
Dữ liệu mô phỏng hourly gold price + các features kinh tế/kỹ thuật.

Chạy: python scripts/generate_sample_data.py
Output: data/sample_gold_data.csv

Sau khi M1 chuẩn bị dữ liệu thật, chỉ cần thay file CSV → fit ngay.
"""

import pandas as pd
import numpy as np
from pathlib import Path


def generate_gold_price(n_hours: int = 2000,
                        start_price: float = 1900.0,
                        seed: int = 42) -> np.ndarray:
    """
    Mô phỏng giá vàng bằng Geometric Brownian Motion (GBM).
    Realistic hơn random walk đơn thuần.
    """
    rng = np.random.default_rng(seed)

    # Params mô phỏng sát thực tế (hourly)
    mu = 0.00002       # drift nhẹ (vàng có xu hướng tăng dài hạn)
    sigma = 0.003      # volatility hourly ~0.3%

    returns = rng.normal(mu, sigma, n_hours)
    price = start_price * np.cumprod(1 + returns)

    return price


def generate_technical_features(price: np.ndarray,
                                rng: np.random.Generator) -> dict:
    """Tạo các chỉ báo kỹ thuật từ giá vàng."""

    # Moving Averages
    price_series = pd.Series(price)
    sma_7 = price_series.rolling(7).mean()
    sma_24 = price_series.rolling(24).mean()
    sma_72 = price_series.rolling(72).mean()
    ema_12 = price_series.ewm(span=12).mean()
    ema_26 = price_series.ewm(span=26).mean()

    # RSI (14 periods)
    delta = price_series.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_14 = 100 - (100 / (1 + rs))

    # MACD
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9).mean()

    # Bollinger Bands
    bb_mid = sma_24
    bb_std = price_series.rolling(24).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_width = (bb_upper - bb_lower) / bb_mid

    # Volatility (rolling std of returns)
    returns = price_series.pct_change()
    volatility_24h = returns.rolling(24).std()
    volatility_72h = returns.rolling(72).std()

    # Price momentum
    momentum_1h = returns
    momentum_6h = price_series.pct_change(6)
    momentum_24h = price_series.pct_change(24)

    return {
        'sma_7': sma_7,
        'sma_24': sma_24,
        'sma_72': sma_72,
        'ema_12': ema_12,
        'ema_26': ema_26,
        'rsi_14': rsi_14,
        'macd': macd,
        'macd_signal': macd_signal,
        'bb_width': bb_width,
        'volatility_24h': volatility_24h,
        'volatility_72h': volatility_72h,
        'momentum_1h': momentum_1h,
        'momentum_6h': momentum_6h,
        'momentum_24h': momentum_24h,
    }


def generate_macro_features(n_hours: int,
                            rng: np.random.Generator) -> dict:
    """
    Tạo features kinh tế vĩ mô giả lập.
    Trong thực tế M1 sẽ crawl từ API, nhưng cấu trúc tương tự.
    """

    # DXY (Dollar Index) — nghịch tương quan với vàng
    dxy_base = 104.0
    dxy = dxy_base + np.cumsum(rng.normal(0, 0.05, n_hours))

    # US 10Y Treasury Yield — ảnh hưởng mạnh đến vàng
    yield_10y = 4.5 + np.cumsum(rng.normal(0, 0.002, n_hours))
    yield_10y = np.clip(yield_10y, 2.0, 7.0)

    # VIX (Fear Index) — tương quan thuận với vàng
    vix = 18.0 + np.cumsum(rng.normal(0, 0.1, n_hours))
    vix = np.clip(vix, 10.0, 50.0)

    # Crude Oil — tương quan nhẹ với vàng
    oil = 75.0 + np.cumsum(rng.normal(0, 0.08, n_hours))
    oil = np.clip(oil, 40.0, 120.0)

    # SP500 — nghịch tương quan nhẹ
    sp500 = 4500.0 + np.cumsum(rng.normal(0.01, 0.5, n_hours))

    # Fed Fund Rate (thay đổi ít, step-wise)
    fed_rate = np.full(n_hours, 5.25)
    # Giả lập 1 lần cắt giảm lãi suất giữa dataset
    fed_rate[n_hours // 2:] = 5.00

    return {
        'dxy': dxy,
        'us_10y_yield': yield_10y,
        'vix': vix,
        'crude_oil': oil,
        'sp500': sp500,
        'fed_rate': fed_rate,
    }


def generate_sentiment_features(n_hours: int,
                                rng: np.random.Generator) -> dict:
    """
    Tạo features tâm lý thị trường giả lập.
    Sẽ được thay bằng dữ liệu thật từ NLP pipeline sau.
    """

    # Sentiment score (-1 đến 1)
    sentiment = np.clip(rng.normal(0.05, 0.3, n_hours), -1, 1)

    # News volume (số tin tức/giờ)
    news_volume = rng.poisson(5, n_hours).astype(float)

    # Social media buzz
    social_buzz = rng.poisson(20, n_hours).astype(float)

    return {
        'sentiment_score': sentiment,
        'news_volume': news_volume,
        'social_buzz': social_buzz,
    }


def generate_time_features(timestamps: pd.DatetimeIndex) -> dict:
    """Features dựa trên thời gian — cyclical encoding."""

    hour = timestamps.hour
    day_of_week = timestamps.dayofweek

    return {
        'hour_sin': np.sin(2 * np.pi * hour / 24),
        'hour_cos': np.cos(2 * np.pi * hour / 24),
        'dow_sin': np.sin(2 * np.pi * day_of_week / 7),
        'dow_cos': np.cos(2 * np.pi * day_of_week / 7),
        'is_weekend': (day_of_week >= 5).astype(int),
    }


def main():
    """Tạo dataset mẫu hoàn chỉnh."""
    n_hours = 2000
    seed = 42
    rng = np.random.default_rng(seed)

    # 1. Timestamp
    timestamps = pd.date_range(
        start='2024-01-01',
        periods=n_hours,
        freq='h'
    )

    # 2. Giá vàng
    gold_price = generate_gold_price(n_hours, seed=seed)

    # 3. Tạo tất cả features
    tech_feats = generate_technical_features(gold_price, rng)
    macro_feats = generate_macro_features(n_hours, rng)
    sentiment_feats = generate_sentiment_features(n_hours, rng)
    time_feats = generate_time_features(timestamps)

    # 4. Build DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'gold_price': gold_price,
        **tech_feats,
        **macro_feats,
        **sentiment_feats,
        **time_feats,
    })

    # 5. Drop NaN rows (do rolling indicators)
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Dropped {initial_len - len(df)} NaN rows (from rolling indicators)")

    # 6. Save
    output_dir = Path(__file__).resolve().parent.parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "sample_gold_data.csv"
    df.to_csv(csv_path, index=False)

    print(f"\n✅ Sample dataset saved to: {csv_path}")
    print(f"   Rows: {len(df)}")
    print(f"   Columns: {len(df.columns)}")
    print(f"   Features: {[c for c in df.columns if c not in ['timestamp', 'gold_price']]}")
    print(f"\n📊 Gold price range: ${df['gold_price'].min():.2f} - ${df['gold_price'].max():.2f}")
    print(f"   Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")


if __name__ == "__main__":
    main()
