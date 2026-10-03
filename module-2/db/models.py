"""
Database Models — SQLAlchemy ORM.

Lưu trữ:
1. MarketData: Dữ liệu thị trường (features) theo giờ
2. EventData: Dữ liệu sự kiện địa chính trị/tài chính (event-driven features)
3. Prediction: Kết quả dự đoán + explanation object
4. EventSource: Nguồn gốc sự kiện (URL, nội dung gốc) → truy xuất lại

Ref: final_document.md — Data Storage
"""

from datetime import datetime, timezone
from sqlalchemy import (
    create_engine, Column, Integer, Float, String, Text,
    DateTime, Boolean, JSON, ForeignKey, Index
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


# ══════════════════════════════════════════════════════════════
# 1. MARKET DATA — Dữ liệu thị trường theo giờ
# ══════════════════════════════════════════════════════════════

class MarketData(Base):
    """Dữ liệu thị trường (features) tại mỗi timestamp."""
    __tablename__ = 'market_data'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True, unique=True)

    # Giá vàng
    gold_price = Column(Float, nullable=False)

    # Tất cả features lưu dạng JSON để linh hoạt
    # Khi M1 thêm feature mới, không cần migrate DB
    features = Column(JSON, nullable=False, comment="Dict of all feature values")

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    predictions = relationship("Prediction", back_populates="market_data")

    def __repr__(self):
        return f"<MarketData {self.timestamp} gold={self.gold_price}>"


# ══════════════════════════════════════════════════════════════
# 2. EVENT DATA — Sự kiện địa chính trị / tài chính
# ══════════════════════════════════════════════════════════════

class EventData(Base):
    """
    Dữ liệu sự kiện (event-driven features).
    Mỗi row = 1 sự kiện đã được chuẩn hóa thành chỉ số.

    Ví dụ:
        event_type='geopolitical', feature_name='gpr_index', value=82.0
        → sources: [EventSource(..., url='https://...', title='Chiến sự...')]
    """
    __tablename__ = 'event_data'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True)

    # Loại sự kiện → khớp với concept trong YAML
    event_type = Column(String(100), nullable=False, index=True,
                        comment="geopolitical, financial_news, crisis, ...")

    # Feature đã chuẩn hóa
    feature_name = Column(String(100), nullable=False, index=True,
                          comment="gpr_index, conflict_intensity, fed_speech_score, ...")
    value = Column(Float, nullable=False, comment="Giá trị đã chuẩn hóa (0-100 hoặc -1 to 1)")

    # Metadata
    region = Column(String(100), comment="Khu vực liên quan: middle_east, europe, ...")
    severity = Column(String(20), comment="low, moderate, high, critical")
    summary = Column(Text, comment="Tóm tắt sự kiện bằng text")
    expires_at = Column(DateTime, comment="Thời điểm sự kiện hết hiệu lực")

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships — truy xuất nguồn gốc
    sources = relationship("EventSource", back_populates="event", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<EventData {self.event_type}/{self.feature_name}={self.value} at {self.timestamp}>"

    def to_feature_dict(self) -> dict:
        """Chuyển thành dict {feature_name: value} để merge vào features."""
        return {self.feature_name: self.value}


# ══════════════════════════════════════════════════════════════
# 3. EVENT SOURCE — Nguồn gốc sự kiện (TRUY XUẤT LẠI)
# ══════════════════════════════════════════════════════════════

class EventSource(Base):
    """
    Nguồn gốc của sự kiện — để khi XAI giải thích, user có thể
    click vào xem bài báo/nguồn tin gốc.

    Ví dụ:
        event_id=1 (gpr_index=82)
        → source_type='news', title='Căng thẳng leo thang ở...',
          url='https://reuters.com/...', published_at=...
    """
    __tablename__ = 'event_sources'

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(Integer, ForeignKey('event_data.id'), nullable=False, index=True)

    source_type = Column(String(50), nullable=False,
                         comment="news, social_media, official_report, api_data")
    provider = Column(String(100), comment="reuters, gdelt, newsapi, gpr_caldara, ...")
    title = Column(Text, comment="Tiêu đề bài viết / sự kiện")
    url = Column(Text, comment="URL nguồn gốc")
    content_snippet = Column(Text, comment="Đoạn trích nội dung liên quan")
    published_at = Column(DateTime, comment="Thời điểm nguồn tin xuất bản")
    sentiment = Column(Float, comment="Sentiment score của nguồn tin (-1 to 1)")

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    event = relationship("EventData", back_populates="sources")

    def __repr__(self):
        return f"<EventSource '{self.title}' from {self.provider}>"


# ══════════════════════════════════════════════════════════════
# 4. PREDICTION — Kết quả dự đoán + explanation (lịch sử)
# ══════════════════════════════════════════════════════════════

class Prediction(Base):
    """
    Lưu mỗi lần prediction + explanation object.
    Để audit, review, so sánh prediction vs actual.
    """
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, index=True,
                       comment="Thời điểm prediction được tạo")
    market_data_id = Column(Integer, ForeignKey('market_data.id'), nullable=True)

    # Prediction result
    expected_return = Column(Float, nullable=False)
    direction = Column(String(20), nullable=False, comment="bullish / bearish")
    horizon = Column(String(20), default="24h")
    model_version = Column(String(50))
    algorithm = Column(String(100))

    # Explanation Object — lưu nguyên JSON
    explanation_object = Column(JSON, comment="Full explanation object from ExplanationGenerator")
    natural_language = Column(Text, comment="LLM-generated explanation text")

    # Uncertainty
    uncertainty = Column(Float)

    # Actual result (fill sau khi có dữ liệu thực tế)
    actual_return = Column(Float, comment="Return thực tế sau horizon — fill sau")
    is_direction_correct = Column(Boolean, comment="Dự đoán đúng chiều không?")

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    market_data = relationship("MarketData", back_populates="predictions")

    def __repr__(self):
        return f"<Prediction {self.direction} {self.expected_return:+.4f} at {self.timestamp}>"


# ══════════════════════════════════════════════════════════════
# INDEXES — Tối ưu truy vấn
# ══════════════════════════════════════════════════════════════

# Composite index cho event lookup
Index('idx_event_type_timestamp', EventData.event_type, EventData.timestamp)
Index('idx_event_feature_timestamp', EventData.feature_name, EventData.timestamp)


# ══════════════════════════════════════════════════════════════
# DATABASE SETUP
# ══════════════════════════════════════════════════════════════

def get_engine(db_url: str = "sqlite:///data/gold_xai.db"):
    """Tạo SQLAlchemy engine."""
    return create_engine(db_url, echo=False)


def get_session(engine=None):
    """Tạo session."""
    if engine is None:
        engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()


def init_db(db_url: str = "sqlite:///data/gold_xai.db"):
    """Tạo tất cả tables."""
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    print(f"Database initialized at: {db_url}")
    return engine
