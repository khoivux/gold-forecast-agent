"""Feature lịch sự kiện (FOMC/CPI/NFP). Lịch công bố biết trước nên hợp lệ point-in-time."""
from __future__ import annotations

import pandas as pd

CALENDAR_COLUMNS = ("is_fomc_day", "is_cpi_day", "is_nfp_day", "days_to_next_event")


def build_calendar_features(p: pd.DataFrame) -> pd.DataFrame:
    """Lấy các cột lịch đã được cleaner căn chỉnh vào panel (nếu bảng event_calendar có dữ liệu)."""
    cols = [c for c in CALENDAR_COLUMNS if c in p]
    return p[cols].copy() if cols else pd.DataFrame(index=p.index)
