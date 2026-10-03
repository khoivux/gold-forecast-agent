"""
Database Repository — CRUD operations cho DB.

Cung cấp:
- Lưu/đọc market data
- Lưu/đọc event data + sources (truy xuất nguồn)
- Lưu/đọc prediction + explanation
- Query events theo thời gian, loại, feature

Ref: Dùng bởi API routes, training pipeline, và XAI explanation
"""

from datetime import datetime, timezone, timedelta
from sqlalchemy.orm import Session

from db.models import MarketData, EventData, EventSource, Prediction, get_session, init_db


class MarketDataRepo:
    """CRUD cho dữ liệu thị trường."""

    def __init__(self, session: Session):
        self.session = session

    def save(self, timestamp: datetime, gold_price: float, features: dict) -> MarketData:
        """Lưu 1 row market data."""
        record = MarketData(
            timestamp=timestamp,
            gold_price=gold_price,
            features=features,
        )
        self.session.merge(record)
        self.session.commit()
        return record

    def save_batch(self, records: list[dict]) -> int:
        """Lưu batch market data. Mỗi dict cần: timestamp, gold_price, features."""
        count = 0
        for r in records:
            self.session.merge(MarketData(
                timestamp=r['timestamp'],
                gold_price=r['gold_price'],
                features=r['features'],
            ))
            count += 1
        self.session.commit()
        return count

    def get_latest(self, n: int = 1) -> list[MarketData]:
        """Lấy n records mới nhất."""
        return (
            self.session.query(MarketData)
            .order_by(MarketData.timestamp.desc())
            .limit(n)
            .all()
        )

    def get_by_range(self, start: datetime, end: datetime) -> list[MarketData]:
        """Lấy data trong khoảng thời gian."""
        return (
            self.session.query(MarketData)
            .filter(MarketData.timestamp.between(start, end))
            .order_by(MarketData.timestamp)
            .all()
        )


class EventDataRepo:
    """
    CRUD cho dữ liệu sự kiện.
    Hỗ trợ truy xuất nguồn gốc (EventSource).
    """

    def __init__(self, session: Session):
        self.session = session

    def save_event(self,
                   timestamp: datetime,
                   event_type: str,
                   feature_name: str,
                   value: float,
                   summary: str = None,
                   region: str = None,
                   severity: str = None,
                   expires_at: datetime = None,
                   sources: list[dict] = None) -> EventData:
        """
        Lưu 1 sự kiện + các nguồn tin liên quan.

        Args:
            sources: list of dicts, mỗi dict có keys:
                source_type, provider, title, url, content_snippet, published_at, sentiment
        """
        event = EventData(
            timestamp=timestamp,
            event_type=event_type,
            feature_name=feature_name,
            value=value,
            summary=summary,
            region=region,
            severity=severity,
            expires_at=expires_at,
        )
        self.session.add(event)
        self.session.flush()  # Để lấy event.id

        # Lưu sources
        if sources:
            for src in sources:
                source = EventSource(
                    event_id=event.id,
                    source_type=src.get('source_type', 'news'),
                    provider=src.get('provider', 'unknown'),
                    title=src.get('title'),
                    url=src.get('url'),
                    content_snippet=src.get('content_snippet'),
                    published_at=src.get('published_at'),
                    sentiment=src.get('sentiment'),
                )
                self.session.add(source)

        self.session.commit()
        return event

    def get_active_events(self, at_time: datetime = None) -> list[EventData]:
        """
        Lấy các sự kiện còn hiệu lực tại thời điểm cho trước.
        Event hết hạn (expires_at < at_time) sẽ bị loại.
        """
        if at_time is None:
            at_time = datetime.now(timezone.utc)

        return (
            self.session.query(EventData)
            .filter(
                (EventData.expires_at.is_(None)) |
                (EventData.expires_at >= at_time)
            )
            .order_by(EventData.timestamp.desc())
            .all()
        )

    def get_events_by_type(self, event_type: str,
                           hours_back: int = 24) -> list[EventData]:
        """Lấy events theo loại trong N giờ gần nhất."""
        since = datetime.now(timezone.utc) - timedelta(hours=hours_back)
        return (
            self.session.query(EventData)
            .filter(
                EventData.event_type == event_type,
                EventData.timestamp >= since,
            )
            .order_by(EventData.timestamp.desc())
            .all()
        )

    def get_events_for_feature(self, feature_name: str,
                               hours_back: int = 24) -> list[EventData]:
        """Lấy events cho 1 feature cụ thể."""
        since = datetime.now(timezone.utc) - timedelta(hours=hours_back)
        return (
            self.session.query(EventData)
            .filter(
                EventData.feature_name == feature_name,
                EventData.timestamp >= since,
            )
            .order_by(EventData.timestamp.desc())
            .all()
        )

    def get_event_with_sources(self, event_id: int) -> EventData | None:
        """Lấy event kèm sources — dùng để truy xuất nguồn."""
        return (
            self.session.query(EventData)
            .filter(EventData.id == event_id)
            .first()
        )

    def get_latest_feature_values(self) -> dict[str, float]:
        """
        Lấy giá trị mới nhất của mỗi event-driven feature.
        Dùng để merge vào features trước khi predict.

        Returns:
            {feature_name: latest_value, ...}
        """
        from sqlalchemy import func

        # Subquery: max timestamp per feature
        subq = (
            self.session.query(
                EventData.feature_name,
                func.max(EventData.timestamp).label('max_ts')
            )
            .group_by(EventData.feature_name)
            .subquery()
        )

        results = (
            self.session.query(EventData)
            .join(
                subq,
                (EventData.feature_name == subq.c.feature_name) &
                (EventData.timestamp == subq.c.max_ts)
            )
            .all()
        )

        return {r.feature_name: r.value for r in results}


class PredictionRepo:
    """CRUD cho predictions + explanations."""

    def __init__(self, session: Session):
        self.session = session

    def save_prediction(self,
                        timestamp: datetime,
                        expected_return: float,
                        direction: str,
                        explanation_object: dict = None,
                        natural_language: str = None,
                        uncertainty: float = None,
                        model_version: str = None,
                        algorithm: str = None,
                        market_data_id: int = None) -> Prediction:
        """Lưu kết quả prediction + explanation."""
        pred = Prediction(
            timestamp=timestamp,
            expected_return=expected_return,
            direction=direction,
            explanation_object=explanation_object,
            natural_language=natural_language,
            uncertainty=uncertainty,
            model_version=model_version,
            algorithm=algorithm,
            market_data_id=market_data_id,
        )
        self.session.add(pred)
        self.session.commit()
        return pred

    def update_actual(self, prediction_id: int, actual_return: float) -> Prediction:
        """
        Cập nhật actual return sau khi có dữ liệu thực tế.
        Dùng để đánh giá model performance theo thời gian.
        """
        pred = self.session.query(Prediction).get(prediction_id)
        if pred:
            pred.actual_return = actual_return
            pred.is_direction_correct = (
                (actual_return > 0 and pred.direction == "bullish") or
                (actual_return <= 0 and pred.direction == "bearish")
            )
            self.session.commit()
        return pred

    def get_recent(self, n: int = 10) -> list[Prediction]:
        """Lấy N predictions gần nhất."""
        return (
            self.session.query(Prediction)
            .order_by(Prediction.timestamp.desc())
            .limit(n)
            .all()
        )

    def get_by_range(self, start: datetime, end: datetime) -> list[Prediction]:
        """Lấy predictions trong khoảng thời gian."""
        return (
            self.session.query(Prediction)
            .filter(Prediction.timestamp.between(start, end))
            .order_by(Prediction.timestamp)
            .all()
        )

    def get_accuracy_stats(self, days: int = 30) -> dict:
        """
        Tính accuracy stats trong N ngày gần nhất.
        Chỉ tính trên các predictions đã có actual_return.
        """
        since = datetime.now(timezone.utc) - timedelta(days=days)
        preds = (
            self.session.query(Prediction)
            .filter(
                Prediction.timestamp >= since,
                Prediction.actual_return.isnot(None),
            )
            .all()
        )

        if not preds:
            return {"total": 0, "evaluated": 0}

        correct = sum(1 for p in preds if p.is_direction_correct)
        return {
            "total": len(preds),
            "evaluated": len(preds),
            "direction_accuracy": correct / len(preds) * 100,
            "avg_error": sum(abs(p.expected_return - p.actual_return) for p in preds) / len(preds),
        }
