"""
Script test DB + demo luong truy xuat nguon event.

Demo:
1. Init DB
2. Luu market data
3. Luu event dia chinh tri kem sources (URL, bai bao goc)
4. Luu prediction + explanation
5. Truy xuat: event -> sources -> bai bao goc
6. Merge event features vao predict pipeline

Chay: python scripts/run_db_test.py
"""

import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from db.models import init_db, get_engine, get_session
from db.repository import MarketDataRepo, EventDataRepo, PredictionRepo


def main():
    # ========== STEP 1: Init DB ==========
    print("=" * 70)
    print("STEP 1: Initialize Database")
    print("=" * 70)

    db_path = project_root / "data" / "gold_xai.db"
    db_url = f"sqlite:///{db_path}"

    engine = init_db(db_url)
    session = get_session(engine)

    market_repo = MarketDataRepo(session)
    event_repo = EventDataRepo(session)
    pred_repo = PredictionRepo(session)

    print(f"  DB created at: {db_path}")

    # ========== STEP 2: Luu market data ==========
    print("\n" + "=" * 70)
    print("STEP 2: Save market data")
    print("=" * 70)

    now = datetime.now(timezone.utc)
    market_repo.save(
        timestamp=now,
        gold_price=1920.50,
        features={
            "dxy": 103.2,
            "us_10y_yield": 4.35,
            "vix": 18.5,
            "sp500": 4510.0,
            "rsi_14": 55.0,
            "sentiment_score": 0.12,
        }
    )
    print("  Saved 1 market data record")

    latest = market_repo.get_latest(1)
    print(f"  Latest: gold=${latest[0].gold_price}, features={latest[0].features}")

    # ========== STEP 3: Luu event dia chinh tri + sources ==========
    print("\n" + "=" * 70)
    print("STEP 3: Save geopolitical event with sources")
    print("=" * 70)

    event = event_repo.save_event(
        timestamp=now,
        event_type="geopolitical",
        feature_name="gpr_index",
        value=82.0,
        summary="Leo thang cang thang quan su tai Trung Dong - anh huong den gia vang",
        region="middle_east",
        severity="high",
        expires_at=now + timedelta(hours=48),
        sources=[
            {
                "source_type": "news",
                "provider": "reuters",
                "title": "Military tensions escalate in Middle East region",
                "url": "https://reuters.com/world/middle-east/tensions-2024-01-15",
                "content_snippet": "Military forces have been deployed... Gold prices surged...",
                "published_at": now - timedelta(hours=2),
                "sentiment": -0.8,
            },
            {
                "source_type": "news",
                "provider": "bloomberg",
                "title": "Gold Hits 3-Month High on Geopolitical Fears",
                "url": "https://bloomberg.com/news/gold-surges-2024",
                "content_snippet": "Spot gold climbed 2.1% as investors seek safe haven...",
                "published_at": now - timedelta(hours=1),
                "sentiment": -0.6,
            },
            {
                "source_type": "api_data",
                "provider": "gpr_caldara",
                "title": "GPR Index Daily Update",
                "url": "https://www.matteoiacoviello.com/gpr.htm",
                "content_snippet": "GPR Index: 82.0 (elevated, +15 from previous day)",
                "published_at": now,
                "sentiment": None,
            },
        ]
    )
    print(f"  Event saved: {event}")
    print(f"  Sources: {len(event.sources)} links")

    # Them 1 event ve xung dot
    event2 = event_repo.save_event(
        timestamp=now,
        event_type="geopolitical",
        feature_name="conflict_intensity",
        value=65.0,
        summary="Cuong do xung dot tang cao tai Ukraine",
        region="europe",
        severity="high",
        sources=[
            {
                "source_type": "api_data",
                "provider": "gdelt",
                "title": "GDELT Conflict Index - Ukraine",
                "url": "https://api.gdeltproject.org/api/v2/doc/doc?query=ukraine+conflict",
                "content_snippet": "Conflict intensity index: 65/100",
                "published_at": now,
            },
        ]
    )
    print(f"  Event 2 saved: {event2}")

    # ========== STEP 4: Truy xuat nguon ==========
    print("\n" + "=" * 70)
    print("STEP 4: Truy xuat nguon goc su kien (TRACEBACK)")
    print("=" * 70)

    # Lay event voi sources
    traced = event_repo.get_event_with_sources(event.id)
    print(f"\n  Event: {traced.feature_name} = {traced.value}")
    print(f"  Summary: {traced.summary}")
    print(f"  Severity: {traced.severity}")
    print(f"  Region: {traced.region}")
    print(f"  Sources:")
    for src in traced.sources:
        print(f"    [{src.provider}] {src.title}")
        print(f"      URL: {src.url}")
        print(f"      Published: {src.published_at}")
        if src.sentiment is not None:
            print(f"      Sentiment: {src.sentiment}")

    # ========== STEP 5: Lay feature values tu events ==========
    print("\n" + "=" * 70)
    print("STEP 5: Get latest event-driven feature values")
    print("=" * 70)

    latest_events = event_repo.get_latest_feature_values()
    print(f"  Latest event features: {latest_events}")
    print("  -> Merge vao features dict truoc khi predict")

    # ========== STEP 6: Luu prediction ==========
    print("\n" + "=" * 70)
    print("STEP 6: Save prediction + explanation")
    print("=" * 70)

    explanation_obj = {
        "prediction": {"expected_return": 0.023, "direction": "bullish"},
        "contexts": [
            {
                "name": "Geopolitical Risk",
                "strength": "strong",
                "score": 0.85,
                "evidence": ["GPR Index CAO (82.0) - cang thang quoc te"],
            }
        ],
        "uncertainty": 0.15,
    }

    pred = pred_repo.save_prediction(
        timestamp=now,
        expected_return=0.023,
        direction="bullish",
        explanation_object=explanation_obj,
        natural_language="Gia vang du kien tang 2.3% do cang thang dia chinh tri...",
        uncertainty=0.15,
        model_version="v1",
        algorithm="XGBRegressor",
    )
    print(f"  Prediction saved: {pred}")

    # ========== STEP 7: Query lich su ==========
    print("\n" + "=" * 70)
    print("STEP 7: Query prediction history")
    print("=" * 70)

    recent = pred_repo.get_recent(5)
    for p in recent:
        print(f"  [{p.timestamp}] {p.direction} {p.expected_return:+.4f} "
              f"(uncertainty={p.uncertainty})")

    # ========== STEP 8: Demo toan bo luong ==========
    print("\n" + "=" * 70)
    print("STEP 8: DEMO - Full traceability flow")
    print("=" * 70)

    print("""
    User hoi: "Tai sao model du doan vang tang?"

    1. Lay prediction moi nhat:
       → Prediction: bullish +2.3%

    2. Xem explanation_object.contexts:
       → Geopolitical Risk (STRONG, score=0.85)
       → Evidence: "GPR Index CAO (82.0)"

    3. Truy xuat event data:
       → gpr_index = 82.0 tai {timestamp}
       → summary: "Leo thang cang thang quan su tai Trung Dong"

    4. Truy xuat sources:
       → [Reuters] "Military tensions escalate in Middle East region"
         URL: https://reuters.com/world/middle-east/tensions-2024-01-15
       → [Bloomberg] "Gold Hits 3-Month High on Geopolitical Fears"
         URL: https://bloomberg.com/news/gold-surges-2024
       → [GPR Caldara] "GPR Index Daily Update"
         URL: https://www.matteoiacoviello.com/gpr.htm

    => User co the CLICK VAO xem bai bao goc!
    """.format(timestamp=now))

    # ========== DONE ==========
    print("=" * 70)
    print("DB TEST COMPLETE - ALL STEPS PASSED")
    print("=" * 70)
    print(f"\n  Database file: {db_path}")
    print(f"  Tables: market_data, event_data, event_sources, predictions")

    session.close()


if __name__ == "__main__":
    main()
