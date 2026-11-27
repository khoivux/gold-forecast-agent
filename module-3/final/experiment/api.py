"""FastAPI endpoint cho module-1 (AI Agent) đọc dự báo + giải thích từ module-3.

Hai cách dùng:

1. **File mode (mặc định)**: đọc ``forecast_xai_latest.json`` đã được ``forecast_xai.py`` ghi mỗi sáng.
   Không cần CapyMOA / Java. Thích hợp cho production demo khi module-3 chạy theo lịch trình riêng.

2. **Live mode** (``--live``): mỗi request gọi lại ``run_forecast + build_explanation`` tức thì.
   Cần CapyMOA + Java trong cùng process. Chậm hơn (~5 giây/request) nhưng luôn fresh.

Chạy từ module-3/::

    # file mode (đọc JSON đã cache)
    python -m final.experiment.api

    # live mode (tính lại mỗi request, cần Java)
    python -m final.experiment.api --live

    # snapshot mode (dùng dữ liệu luận văn, không cần dữ liệu sống)
    python -m final.experiment.api --snapshot

Endpoints:
    GET /forecast          Dự báo + XAI đầy đủ
    GET /forecast/latest   Alias của /forecast
    GET /explanation        Chỉ Explanation Object (nhẹ hơn)
    GET /concept-weights    W_c = Σ w_i theo concept (theo dõi drift trọng số)
    GET /drift-status       Trạng thái drift của P3 (D1/D2/D3/D4 theo schema M1)
    GET /health             Kiểm tra service sống

Tất cả trả JSON. Schema khớp ``module-1/docs/m1_m2_collaboration_spec.md`` ở các trường
``champion_model``, ``drift_detected``, ``signals``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# FastAPI / uvicorn — cài bằng: pip install fastapi uvicorn
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
except ImportError as exc:
    sys.exit(
        f"Thiếu dependency: {exc}\n"
        "Cài bằng: pip install fastapi uvicorn"
    )

from final.experiment.config import FINAL

OUT_DIR  = FINAL / "data" / "processed"
XAI_FILE = OUT_DIR / "forecast_xai_latest.json"
SNAP_FILE = OUT_DIR / "forecast_xai_snapshot.json"


# ───────────────────────────────────────── helpers ──

def _load_json(path: Path) -> dict[str, Any]:
    """Đọc JSON; ném 503 nếu chưa có file."""
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Chưa có file dự báo: {path.name}. "
                   "Chạy: python -m final.experiment.forecast_xai",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ───────────────────────────────────────── App ──

def create_app(*, live: bool = False, snapshot: bool = False) -> FastAPI:
    """Dựng FastAPI app.

    Args:
        live: True thì mỗi request tính lại (cần CapyMOA).
        snapshot: True thì đọc forecast_xai_snapshot.json thay vì file sống.
    """
    app = FastAPI(
        title="Module-3 Forecast + XAI API",
        description=(
            "Dự báo log return vàng (SGD + P3) kèm Explanation Object.\n\n"
            "Dùng cho AI Agent của module-1 (LangGraph). "
            "Mọi dự báo chỉ giải thích cơ chế mô hình, **không phải lời khuyên đầu tư**."
        ),
        version="1.0.0",
    )

    # CORS cho frontend Streamlit / React của M1
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    # Chọn file JSON đọc
    cache_path = SNAP_FILE if snapshot else XAI_FILE

    # ── live mode: import model engine ──
    if live:
        from final.experiment.config import load_detectors, load_experiment, load_tuned
        from final.experiment.data import Dataset
        from final.experiment.explain import load_concepts
        from final.experiment.forecast import run_forecast
        from final.experiment.forecast_xai import explanation_for, concept_weights_for
        from final.experiment.forecast import payload, _json_safe
        from final.experiment.explain import load_concepts

        _config    = load_experiment()
        _tuned     = load_tuned()
        _detectors = load_detectors()
        _concepts  = load_concepts()

        def _fresh_payload() -> dict:
            """Chạy lại toàn bộ pipeline và build XAI."""
            import pandas as pd
            import numpy as np
            from final.data_pipeline.download_raw import load_config as _ldc
            from final.data_pipeline.snapshot import load_snapshot

            if snapshot:
                dataset = Dataset.load(_config)
                gold, _, _ = load_snapshot(_config["data"]["snapshot"])
                source = f"snapshot {_config['data']['snapshot']}"
            else:
                dataset = Dataset.load_live(_config)
                gold = pd.read_csv(
                    FINAL / _ldc()["data"]["processed_file"],
                    parse_dates=["timestamp"], index_col="timestamp",
                )
                source = "dữ liệu sống"

            from final.experiment.forecast import run_forecast as _rf, payload as _p, _json_safe as _js
            fc = _rf(dataset, _config, _tuned, _detectors)
            price = gold["gold_price"].get(fc.as_of)
            gp = None if price is None or (isinstance(price, float) and np.isnan(price)) else float(price)
            base = _p(fc, source, gp)
            expl = explanation_for(fc, dataset, _concepts)
            cw   = concept_weights_for(fc, _concepts)
            drift_flags = [
                {"concept": c["name"], "expected_sign": c["expected_sign"],
                 "actual_direction": "positive" if c["signed_sum"] > 0 else "negative"}
                for c in expl["concepts"]
                if c["expected_sign"] != 0 and not c["agrees_with_theory"]
            ]
            return _js({**base, "explanation": expl, "concept_weights": cw,
                        "explanation_drift_flags": drift_flags})

    # ── routes ──

    @app.get("/health")
    def health():
        """Kiểm tra service sống."""
        mode = "live" if live else ("snapshot" if snapshot else "file")
        return {"status": "ok", "mode": mode, "time": _now_iso()}

    @app.get("/forecast")
    @app.get("/forecast/latest")
    def get_forecast():
        """Dự báo + Explanation Object đầy đủ.

        Trả toàn bộ ``forecast_xai_latest.json``.
        Trường quan trọng cho module-1::

            champion_model      tên model (ví dụ: sgd_p3)
            drift_detected      bool — P3 đang trong adapt_sessions
            signals.D1          "ok" | "warning"  (feature drift KS)
            signals.D2          "ok" | "drift"    (concept drift theo |sai số|)
            forecast.log_return float
            forecast.direction  "up" | "down" | "flat"
            explanation         Explanation Object (xem /explanation)
        """
        if live:
            return _fresh_payload()
        return _load_json(cache_path)

    @app.get("/explanation")
    def get_explanation():
        """Chỉ Explanation Object (nhẹ hơn /forecast).

        Trả ``explanation`` field từ JSON đầy đủ. Cấu trúc::

            prediction.log_return   float
            prediction.direction    "up" | "down" | "flat"
            concepts[]              danh sách concept theo đóng góp giảm dần
              .name                 tên concept
              .share_pct            tỉ phần đóng góp (%)
              .strength             "strong" | "moderate" | "weak"
              .signed_sum           tổng attribution có dấu
              .expected_sign        +1 / -1 / 0 theo lý thuyết kinh tế
              .agrees_with_theory   bool
              .features[]           danh sách feature chi tiết với attribution + evidence
            top_attributions[]      top-8 feature theo |attribution|
            note                    disclaimer
        """
        if live:
            return _fresh_payload().get("explanation", {})
        return _load_json(cache_path).get("explanation", {})

    @app.get("/concept-weights")
    def get_concept_weights():
        """Tổng trọng số theo concept W_c = Σ w_i (đơn vị σ20 / 1σ feature).

        Dùng để theo dõi đường đi trọng số (hình 3 chương kết quả).
        W_c trái dấu với expected_sign là bằng chứng concept drift.

        Trả dict {concept_name: weight_sum}.
        """
        if live:
            return _fresh_payload().get("concept_weights", {})
        return _load_json(cache_path).get("concept_weights", {})

    @app.get("/drift-status")
    def get_drift_status():
        """Trạng thái drift của P3 theo schema M1 (``module-1/docs/m1_m2_collaboration_spec.md``).

        Các trường chính::

            drift_detected      bool
            signals.D1          "ok" | "warning"
            signals.D2          "ok" | "drift"
            drift.adapting      bool
            drift.last_event    {date, kinds, sessions_ago} | null
            drift.events_total  int
            explanation_drift_flags[]   concept nào trái chiều lý thuyết
        """
        if live:
            body = _fresh_payload()
        else:
            body = _load_json(cache_path)
        return {
            "drift_detected":          body.get("drift_detected"),
            "signals":                 body.get("signals"),
            "drift":                   body.get("drift"),
            "explanation_drift_flags": body.get("explanation_drift_flags", []),
            "as_of":                   body.get("as_of"),
            "generated_at":            body.get("generated_at"),
        }

    return app


# ───────────────────────────────────────── entry point ──

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live",     action="store_true", help="tính lại mỗi request (cần CapyMOA)")
    parser.add_argument("--snapshot", action="store_true", help="dùng snapshot luận văn")
    parser.add_argument("--host",     default="0.0.0.0")
    parser.add_argument("--port",     type=int, default=8001)
    parser.add_argument("--reload",   action="store_true", help="auto-reload khi sửa code (dev)")
    args = parser.parse_args()

    if args.live and args.snapshot:
        sys.exit("--live và --snapshot không dùng cùng nhau")

    # Dựng app rồi chạy uvicorn
    app = create_app(live=args.live, snapshot=args.snapshot)

    print(
        f"Module-3 XAI API starting on http://{args.host}:{args.port}\n"
        f"  Mode: {'live' if args.live else 'snapshot' if args.snapshot else 'file'}\n"
        f"  Docs: http://{args.host}:{args.port}/docs\n"
        f"  Schema: http://{args.host}:{args.port}/redoc"
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
