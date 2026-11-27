"""XAI của module-3: phần XAI + concept mapping chuyển từ module-2, áp vào mô hình online SGD + P3.

Module-2 bỏ phần model riêng (XGBoost/LightGBM + TreeSHAP); chỉ giữ lại các ý tưởng XAI của nó và đặt ở đây:

    module-2/xai/concept_mapper.py  → final/xai/concepts.py        (đọc final/config/concepts.yaml)
    module-2/xai/shap_explainer.py  → final/xai/attribution.py     (SHAP chính xác cho mô hình tuyến tính)
    module-2/xai/context_engine.py  → final/xai/context_engine.py  (gom SHAP theo concept, strength)
    module-2/xai/evidence.py        → final/xai/evidence.py        (câu evidence từ template YAML)
    module-2/xai/explanation.py     → final/xai/explanation.py     (Explanation Object, hợp đồng v1.0 với M1)
    module-2/xai/llm_explanation.py → final/xai/llm.py             (Claude diễn giải + kiểm tra số liệu + fallback)

Luồng: dự báo (SGD + P3) → attribution φ_i → concept → evidence → Explanation Object → LLM → web (M1).
Gói này không phụ thuộc CapyMOA: mọi hàm nhận trọng số và vector feature, nên test được không cần Java.
"""
