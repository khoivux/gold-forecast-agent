"""Evidence (chuyển từ ``module-2/xai/evidence.py``): giá trị feature → câu dễ đọc, theo template trong YAML.

Chọn template ``positive`` / ``negative`` theo DẤU CỦA GIÁ TRỊ feature (như module-2), không theo dấu đóng góp:
"Vàng giảm 0,5% phiên gần nhất" phải đúng với dữ liệu dù mô hình coi tín hiệu đó là tốt hay xấu cho vàng.
Riêng ``unit: ratio`` (tỉ số so với mức nền) thì mốc là 1.
"""

from __future__ import annotations


def generate_evidence(feature: str, value: float | None, template: dict | None) -> str:
    """Một câu evidence. Không có template (hoặc lỗi định dạng) thì trả ``feature = value``."""
    if value is None:
        return f"{feature}: chưa có dữ liệu"
    fallback = f"{feature} = {value:+.4f}"
    if not template:
        return fallback
    pivot = 1.0 if template.get("unit") == "ratio" else 0.0
    key = "positive" if value >= pivot else "negative"
    text = template.get(key)
    if not text:
        return fallback
    # Câu "giảm {value:.2%}" in trị tuyệt đối (tránh "giảm -0.50%"); template có dấu tường minh "{value:+...}"
    # thì giữ nguyên dấu.
    shown = value if "{value:+" in text or pivot else abs(value)
    try:
        return text.format(value=shown, abs_value=abs(value), abs_pct=abs(value) * 100)
    except (KeyError, ValueError, IndexError):
        return fallback
