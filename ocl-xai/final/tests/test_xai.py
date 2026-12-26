"""XAI của ocl-xai (``final/xai``) và API cho web: kiểm tra kỹ thuật, không cần CapyMOA / Java / mạng.

- concepts.yaml phủ đúng 21 feature đã chốt, mỗi feature thuộc một concept;
- attribution cộng đủ: Σ φ_i + base_value = dự báo (thang log return);
- contexts: tỉ phần cộng bằng 1, sắp theo |điểm|, strength theo ngưỡng; evidence đúng chiều dữ liệu;
- so với lý thuyết: trọng số trái dấu expected_sign → explanation_drift;
- độ bất định và khoảng 95% từ sai số gần đây;
- LLM: câu có số lạ bị loại → template; từ chối → template; không có key → template;
- API: các endpoint M1 gọi trả đúng hình dạng hợp đồng; retrain chạy nền và báo trạng thái.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from final.features.schema import feature_names
from final.xai.concepts import load_concepts, validate_mapping
from final.xai.context_engine import STRENGTH_THRESHOLDS
from final.xai.evidence import generate_evidence
from final.xai.explanation import build_explanation, uncertainty_from_errors
from final.xai.llm import CONCEPT_VI, explain_in_words, llm_payload, template_explanation, ungrounded_numbers

NAMES = list(feature_names())


def _explanation(weights=None, seed=0, **kw):
    rng = np.random.default_rng(seed)
    n = len(NAMES)
    w = rng.normal(0, 0.05, n) if weights is None else weights
    x = rng.normal(0, 1, n)
    raw = rng.normal(0, 0.01, n)
    obj = build_explanation(weights=w, intercept=0.01, x_scaled=x, x_raw=raw, feature_names=NAMES, sigma=0.012,
                            recent_errors=rng.normal(0, 0.01, 60), as_of="2026-11-06", gold_price=2700.0, **kw)
    return obj, w, x


def test_mapping_covers_locked_features():
    report = validate_mapping(NAMES, load_concepts())
    assert report["ok"], report
    assert len(NAMES) == 21 and len(load_concepts()) == 10


def test_attribution_adds_up_to_forecast():
    obj, w, x = _explanation()
    expected = float((x @ w + 0.01) * 0.012)
    total = sum(f["shap"] for c in obj["contexts"] for f in c["contributing_features"])
    assert obj["prediction"]["log_return"] == pytest.approx(expected, rel=1e-12)
    assert total + obj["metadata"]["base_value"] == pytest.approx(expected, rel=1e-12)
    assert obj["prediction"]["expected_return"] == pytest.approx(np.expm1(expected))
    assert obj["prediction"]["direction"] == ("bullish" if expected > 0 else "bearish")


def test_contexts_shape_and_strength():
    obj, _, _ = _explanation()
    ctx = obj["contexts"]
    assert len(ctx) == 10
    assert sum(c["normalized_score"] for c in ctx) == pytest.approx(1.0)
    assert [abs(c["score"]) for c in ctx] == sorted((abs(c["score"]) for c in ctx), reverse=True)
    for c in ctx:
        share = c["normalized_score"]
        want = ("strong" if share >= STRENGTH_THRESHOLDS["strong"]
                else "moderate" if share >= STRENGTH_THRESHOLDS["moderate"] else "weak")
        assert c["strength"] == want
        assert len(c["evidence"]) == len(c["contributing_features"]) > 0
        assert all(isinstance(e, str) for e in c["evidence"])
    for key in ("contract_version", "prediction_id", "prediction", "contexts", "uncertainty", "disclaimer"):
        assert key in obj
    json.dumps(obj, allow_nan=False)


def test_evidence_follows_data_direction():
    c = load_concepts()
    momentum, gpr, ry = c["Market Momentum"], c["Geopolitical Risk"], c["Real Yield Pressure"]
    assert generate_evidence("ret_1", -0.005, momentum.templates["ret_1"]) == "Vàng giảm 0.50% phiên gần nhất"
    assert generate_evidence("ret_1", 0.012, momentum.templates["ret_1"]) == "Vàng tăng 1.20% phiên gần nhất"
    assert "0.80 lần" in generate_evidence("gpr_ratio_30", 0.8, gpr.templates["gpr_ratio_30"])
    assert "chỉ bằng" in generate_evidence("gpr_ratio_30", 0.8, gpr.templates["gpr_ratio_30"])
    assert "-0.05" in generate_evidence("real_yield_diff_1", -0.05, ry.templates["real_yield_diff_1"])
    assert generate_evidence("unknown", 0.1, None) == "unknown = +0.1000"


def test_weight_against_theory_flags_explanation_drift():
    w = np.zeros(len(NAMES))
    w[NAMES.index("dxy_ret_1")] = 0.3          # lý thuyết: DXY tăng → vàng giảm (expected_sign = −1)
    w[NAMES.index("silver_ret_5")] = 0.2       # lý thuyết: +1, cùng dấu
    obj, _, _ = _explanation(weights=w)
    flagged = {x["concept"]: x["features"] for x in obj["explanation_drift"]["concepts_against_theory"]}
    assert obj["explanation_drift"]["detected"]
    assert flagged == {"USD Strength": ["dxy_ret_1"]}
    by_name = {c["name"]: c for c in obj["contexts"]}
    assert by_name["USD Strength"]["agrees_with_theory"] is False
    assert by_name["Precious Metals"]["agrees_with_theory"] is True
    assert by_name["Market Momentum"]["agrees_with_theory"] is None     # mọi feature expected_sign = 0


def test_uncertainty_from_recent_errors():
    u, ci, rmse = uncertainty_from_errors(0.001, np.full(60, 0.01))
    assert rmse == pytest.approx(0.01)
    assert ci[0] < 0.001 < ci[1]
    assert u == pytest.approx(1 - 0.001 / (1.959964 * 0.01), abs=1e-3)
    assert uncertainty_from_errors(0.05, np.full(60, 0.001))[0] == 0.0
    assert uncertainty_from_errors(0.001, None) == (1.0, None, None)


# ───────────────────────────────────────── LLM ──

class FakeClient:
    """Thay Claude: trả câu cố định (không gọi mạng)."""

    def __init__(self, text: str, stop_reason: str = "end_turn"):
        self.calls = []
        response = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])

        def create(**kwargs):
            self.calls.append(kwargs)
            return response
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def _grounded_text(obj):
    p = obj["prediction"]
    top = obj["contexts"][0]
    return (f"**Dự đoán:** vàng {'tăng' if p['log_return'] > 0 else 'giảm'} khoảng "
            f"{abs(p['expected_return']) * 100:.2f}%.\n**Bối cảnh thị trường:** {top['name']} "
            f"({top['share_pct']}%): {top['evidence'][0]}\n**Độ tin cậy:** thấp, uncertainty {obj['uncertainty']}.\n"
            f"⚠️ {obj['disclaimer']}")


def test_llm_grounded_answer_is_used():
    obj, _, _ = _explanation()
    client = FakeClient(_grounded_text(obj))
    out = explain_in_words(obj, client=client)
    assert out["llm_used"], out["validation"]
    assert out["validation"]["all_passed"]
    sent = client.calls[0]
    assert sent["model"] and "fallbacks" in sent["extra_body"]
    assert "Explanation Object" in sent["messages"][0]["content"]


def test_llm_invented_number_falls_back_to_template():
    obj, _, _ = _explanation()
    out = explain_in_words(obj, client=FakeClient(_grounded_text(obj) + "\nFed sẽ cắt 75 điểm cơ bản, vàng lên 3150."))
    assert not out["llm_used"]
    assert out["natural_language"] == template_explanation(obj)


def test_llm_refusal_and_no_llm_use_template():
    obj, _, _ = _explanation()
    assert not explain_in_words(obj, client=FakeClient("x", stop_reason="refusal"))["llm_used"]
    out = explain_in_words(obj, use_llm=False)
    text = out["natural_language"]
    assert not out["llm_used"] and "không phải lời khuyên đầu tư" in text
    assert not any(en in text for en in CONCEPT_VI)
    assert "uncertainty" not in text.lower() and "khoảng 95%" not in text.lower()
    assert not ungrounded_numbers(text, llm_payload(obj) | {"ci": [
        v * 100 for v in obj["prediction"]["confidence_interval_95"]]})


# ───────────────────────────────────────── API ──

def _body():
    from final.experiment.forecast_xai import combine
    obj, _, _ = _explanation()
    base = {"generated_at": obj["timestamp_utc"], "as_of": "2026-11-06", "champion_model": "sgd_p3",
            "drift_detected": False, "signals": {"D1": "ok", "D2": "ok", "D3": "n/a", "D4": "n/a"},
            "forecast": {"log_return": obj["prediction"]["log_return"]}, "drift": {"events_total": 0}}
    obj["drift_status"] = {"drift_detected": False, "signals": base["signals"]}
    return combine(base, obj, explain_in_words(obj, use_llm=False))


def test_api_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from final.experiment.api import ForecastService, create_app

    calls = []

    def compute():
        calls.append(1)
        return _body()

    service = ForecastService(tmp_path / "forecast_xai_latest.json", compute=compute, use_llm=False)
    client = TestClient(create_app(service))

    exp = client.post("/api/v1/xai/explain", json={"features": {"anything": 1.0}}).json()
    assert exp["contract_version"] == "1.0" and exp["natural_language"]
    assert {"expected_return", "direction", "horizon", "model_version"} <= set(exp["prediction"])
    assert all({"name", "score", "strength", "evidence"} <= set(c) for c in exp["contexts"])
    assert (tmp_path / "forecast_xai_latest.json").exists() and len(calls) == 1   # tính một lần rồi ghi cache

    natural = client.get("/api/v1/xai/explain/natural").json()
    assert natural["explanation_object"]["prediction_id"] == exp["prediction_id"]
    assert client.get("/api/v1/predict").json()["direction"] == exp["prediction"]["direction"]

    drift = client.get("/api/v1/continual/drift-status").json()
    assert drift["champion_model"] == "sgd_p3" and "detected" in drift["explanation_drift"]

    task = client.post("/api/v1/continual/retrain")
    assert task.status_code == 202
    status = client.get(f"/api/v1/continual/retrain/{task.json()['task_id']}").json()
    assert status["status"] == "SUCCESS" and len(calls) == 2
    assert client.get("/api/v1/continual/retrain/none").status_code == 404
    assert client.get("/health").json()["cache_exists"]


def test_api_without_cache_or_compute_returns_503(tmp_path):
    from fastapi.testclient import TestClient
    from final.experiment.api import ForecastService, create_app

    client = TestClient(create_app(ForecastService(tmp_path / "missing.json")))
    assert client.get("/api/v1/xai/explain").status_code == 503
    assert client.post("/api/v1/continual/retrain").status_code == 501


# ───────────────────────────────────────── dashboard (cho web của data-pipeline) ──

def test_dashboard_for_web(tmp_path):
    from fastapi.testclient import TestClient
    from final.experiment.api import ForecastService, create_app

    service = ForecastService(tmp_path / "f.json", compute=_body, use_llm=False)
    client = TestClient(create_app(service))
    d = client.get("/api/v1/dashboard").json()
    assert {"prediction", "contexts", "natural_language", "drift", "disclaimer"} <= set(d)
    assert d["prediction"]["implied_price"] is not None


def test_retrain_skips_when_no_new_session_unless_forced(tmp_path):
    from fastapi.testclient import TestClient
    from final.experiment.api import ForecastService, create_app

    calls = []

    def compute():
        calls.append(1)
        return _body()

    service = ForecastService(tmp_path / "f.json", compute=compute, use_llm=False,
                              is_current=lambda body: body["as_of"] == "2026-11-06")
    client = TestClient(create_app(service))

    def retrain(path="/api/v1/continual/retrain"):
        task = client.post(path).json()
        return client.get(f"/api/v1/continual/retrain/{task['task_id']}").json()

    first = retrain()                                        # chưa có cache: phải tính
    assert first["status"] == "SUCCESS" and first["skipped"] is False and len(calls) == 1
    again = retrain()                                        # cache đã dựa trên phiên cuối: bỏ qua
    assert again["status"] == "SUCCESS" and again["skipped"] is True and len(calls) == 1
    forced = retrain("/api/v1/continual/retrain?force=true")
    assert forced["skipped"] is False and len(calls) == 2
    service.is_current = lambda body: False                  # có phiên mới: tính lại
    assert retrain()["skipped"] is False and len(calls) == 3
