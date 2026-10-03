"""
LLM Explanation Generator.

Chuyển Explanation Object (JSON) thành đoạn văn ngôn ngữ tự nhiên.

Quy tắc quan trọng (từ final_document.md):
- LLM KHÔNG tự tạo ra insight mới
- LLM chỉ diễn đạt lại những gì Context Engine đã tính toán
- KHÔNG tự thêm số liệu không có trong dữ liệu
- KHÔNG đưa ra lời khuyên đầu tư
- Phải đề cập uncertainty
- Phải có disclaimer

Ref: final_document.md §5.2 Bước 4
     Member2.md Task 4
"""

import json
from openai import OpenAI


# ══════════════════════════════════════════════════════════════
# SYSTEM PROMPT — Quy tắc cho LLM
# ══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Bạn là một chuyên gia phân tích thị trường vàng.
Dựa HOÀN TOÀN vào Explanation Object bên dưới, hãy viết một bản giải thích
ngắn gọn, dễ hiểu cho người dùng.

Quy tắc NGHIÊM NGẶT:
1. KHÔNG tự thêm số liệu hoặc nguyên nhân không có trong dữ liệu JSON
2. KHÔNG đưa ra lời khuyên đầu tư
3. Phải đề cập uncertainty / độ tin cậy
4. Phải phân biệt rõ "model explanation" vs "investment advice"
5. Trình bày theo thứ tự: Prediction → Context chính → Evidence → Uncertainty → Disclaimer
6. Chỉ liệt kê contexts có strength "strong" hoặc "moderate" chi tiết;
   contexts "weak" chỉ đề cập tóm tắt nếu cần
7. Viết bằng tiếng Việt, ngắn gọn, mạch lạc

Format output:
**Dự đoán:** [prediction summary]
**Bối cảnh thị trường:** [contexts + evidence]
**Độ tin cậy:** [uncertainty assessment]
⚠️ [disclaimer]
"""

USER_PROMPT_TEMPLATE = """Explanation Object:
{explanation_json}

Hãy diễn giải kết quả dự đoán trên cho người dùng."""


class LLMExplanationGenerator:
    """
    LLM-based natural language explanation generator.

    M2 thiết kế prompt template, quy tắc, test chất lượng output.
    M1 sẽ tích hợp module này vào Agent.
    """

    def __init__(self,
                 api_key: str | None = None,
                 model: str = "gpt-4o-mini",
                 system_prompt: str | None = None):
        """
        Args:
            api_key: OpenAI API key (hoặc compatible API)
            model: Model name
            system_prompt: Custom system prompt (None = dùng default)
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    def generate_explanation(self, explanation_object: dict) -> str:
        """
        Gửi Explanation Object cho LLM, nhận về natural language explanation.

        Args:
            explanation_object: JSON-serializable Explanation Object

        Returns:
            Natural language explanation string
        """
        explanation_json = json.dumps(explanation_object, indent=2, ensure_ascii=False)

        user_prompt = USER_PROMPT_TEMPLATE.format(explanation_json=explanation_json)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,  # Low temperature cho consistency
            max_tokens=800,
        )

        return response.choices[0].message.content

    def validate_output(self, explanation_text: str, explanation_object: dict) -> dict:
        """
        Validate LLM output — kiểm tra hallucination.

        Checks:
        1. Có đề cập uncertainty không?
        2. Có disclaimer không?
        3. Có số liệu prediction không?
        """
        checks = {
            "has_uncertainty": any(
                kw in explanation_text.lower()
                for kw in ["uncertainty", "tin cậy", "không chắc chắn", "độ tin"]
            ),
            "has_disclaimer": any(
                kw in explanation_text.lower()
                for kw in ["⚠️", "disclaimer", "không phải lời khuyên", "cảnh báo",
                           "không phải bằng chứng"]
            ),
            "mentions_prediction": str(
                explanation_object["prediction"]["expected_return"]
            )[:4] in explanation_text,
        }

        checks["all_passed"] = all(checks.values())
        return checks


# ══════════════════════════════════════════════════════════════
# FALLBACK: Template-based explanation (không cần LLM API)
# Dùng khi LLM API không available hoặc để test offline
# ══════════════════════════════════════════════════════════════

def generate_template_explanation(explanation_object: dict) -> str:
    """
    Fallback: tạo explanation bằng template (không cần LLM).
    Dùng cho testing hoặc khi API không available.
    """
    pred = explanation_object["prediction"]
    contexts = explanation_object["contexts"]
    uncertainty = explanation_object["uncertainty"]

    direction_vi = "tăng" if pred["direction"] == "bullish" else "giảm"
    return_pct = abs(pred["expected_return"] * 100)

    lines = [
        f"**Dự đoán:** Giá vàng dự kiến {direction_vi} khoảng {return_pct:.1f}% "
        f"trong {pred['horizon']} tới (mô hình {pred['algorithm']} {pred['model_version']}).",
        "",
        "**Bối cảnh thị trường:**",
    ]

    for i, ctx in enumerate(contexts, 1):
        if ctx["strength"] == "weak":
            continue
        strength_vi = {"strong": "mạnh", "moderate": "vừa phải"}[ctx["strength"]]
        evidence_str = "; ".join(ctx.get("evidence", []))
        lines.append(f"{i}. **{ctx['name']} ({strength_vi}):** {evidence_str}")

    # Uncertainty
    if uncertainty < 0.3:
        unc_label = "Cao"
    elif uncertainty < 0.6:
        unc_label = "Trung bình"
    else:
        unc_label = "Thấp"

    lines.extend([
        "",
        f"**Độ tin cậy:** {unc_label} (uncertainty = {uncertainty}).",
        "",
        "⚠️ *Đây là giải thích cách mô hình sử dụng các tín hiệu thị trường, "
        "không phải lời khuyên đầu tư hay bằng chứng nhân quả.*",
    ])

    return "\n".join(lines)
