"""API của ocl-xai cho web và Agent (data-pipeline): dự báo SGD + P3 kèm giải thích theo concept và lời giải thích của LLM.

Luồng: web (data-pipeline) → API này → dự báo (học online + continual trên dữ liệu hằng ngày) → XAI (attribution → concept →
evidence) → Claude diễn giải → trả về dự báo + giải thích.

Chạy từ ``ocl-xai/``::

    python -m final.experiment.api                # đọc forecast_xai_latest.json; chưa có thì tự tính (cần CapyMOA)
    python -m final.experiment.api --snapshot     # dùng snapshot luận văn (forecast_xai_snapshot.json)
    python -m final.experiment.api --recompute    # tính lại ngay khi khởi động

Phía M1 trỏ cả hai biến về service này (cổng mặc định 8001)::

    M2_XAI_URL=http://localhost:8001         # get_xai_explanation / get_gold_prediction
    M3_CONTINUAL_URL=http://localhost:8001   # check_drift_status / trigger_retrain_task

Endpoints (hợp đồng ``docs/data-pipeline/m1_m2_collaboration_spec.md``):

    POST|GET /api/v1/xai/explain            Explanation Object v1.0 + natural_language
    POST|GET /api/v1/xai/explain/natural    {explanation_object, natural_language, llm_used, validation}
    GET      /api/v1/predict                chỉ phần prediction
    GET      /api/v1/forecast               toàn bộ JSON dự báo + giải thích
    GET      /api/v1/continual/drift-status champion_model, drift_detected, signals D1–D4, drift
    POST     /api/v1/continual/retrain      202 + task_id: chạy lại dự báo (học lại từ đầu trên dữ liệu mới)
    GET      /api/v1/continual/retrain/{id} trạng thái tác vụ
    GET      /health
    (cũ, giữ tương thích: /forecast, /explanation, /concept-weights, /drift-status)

Body của ``POST /api/v1/xai/explain`` (``{"features": {...}}`` từ M1) được nhận nhưng không dùng: mô hình của
ocl-xai dùng 21 feature của chính nó, dự báo cho phiên cuối đã có dữ liệu.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    from fastapi import BackgroundTasks, Body, FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
except ImportError as exc:  # pragma: no cover
    sys.exit(f"Thiếu dependency: {exc}\nCài bằng: pip install fastapi uvicorn")

from final.experiment.forecast_xai import output_path, write_payload
from final.xai.llm import explain_in_words

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ForecastService:
    """Giữ bản dự báo + giải thích mới nhất, đọc từ file cache hoặc tính lại bằng ``compute``.

    ``compute()`` trả nội dung JSON (mặc định gọi ``forecast_xai.compute_payload``); test thay bằng
    hàm giả để không cần CapyMOA.
    """

    def __init__(self, cache: Path, compute: Callable[[], dict] | None = None, use_llm: bool = True,
                 is_current: Callable[[dict], bool] | None = None):
        self.cache = cache
        self.compute = compute
        self.is_current = is_current       # bản cache đã dựa trên phiên cuối chưa? (True => bỏ qua khi không ép)
        self.use_llm = use_llm
        self._body: dict | None = None
        self._mtime: float | None = None
        self._lock = threading.Lock()
        self.tasks: dict[str, dict] = {}

    def _load(self) -> dict | None:
        if self.cache.exists():
            self._mtime = self.cache.stat().st_mtime
            return json.loads(self.cache.read_text(encoding="utf-8"))
        return None

    def _stale(self) -> bool:
        """File cache đã được ghi lại (lịch chạy hằng ngày) sau lần đọc trước."""
        return self.cache.exists() and self.cache.stat().st_mtime != self._mtime

    def body(self) -> dict:
        """Bản hiện tại; lần đầu đọc cache, chưa có cache thì tính (nếu được)."""
        with self._lock:
            if self._body is None or self._stale():
                self._body = self._load()
            if self._body is None and self.compute is not None:
                self._body = self._refresh_locked()
            if self._body is None:
                raise HTTPException(503, f"Chưa có dự báo ({self.cache.name}). Chạy: "
                                         "python -m final.experiment.forecast_xai")
            if not self._body.get("natural_language"):
                # file cũ chưa có lời giải thích: sinh một lần rồi giữ trong bộ nhớ
                self._body.update(self._words(self._body["explanation"]))
            return self._body

    def _words(self, explanation: dict) -> dict:
        w = explain_in_words(explanation, use_llm=self.use_llm)
        return {"natural_language": w["natural_language"], "llm_used": w["llm_used"],
                "llm_validation": w["validation"]}

    def _refresh_locked(self) -> dict:
        body = self.compute()
        write_payload(body, self.cache)
        self._mtime = self.cache.stat().st_mtime
        return body

    def refresh(self, force: bool = True) -> tuple[dict, bool]:
        """Tính lại và ghi cache. Trả về (nội dung, đã tính lại?).

        ``force=False``: nếu cache đã dựa trên phiên cuối của dữ liệu (``is_current``) thì giữ nguyên, không học và
        không gọi LLM.
        """
        if self.compute is None:
            raise RuntimeError("service không có hàm tính lại")
        with self._lock:
            if not force and self.is_current is not None:
                cached = self._load()
                if cached is not None and self.is_current(cached):
                    self._body = cached
                    return cached, False
            self._body = self._refresh_locked()
            return self._body, True

    def run_task(self, task_id: str, force: bool = True) -> None:
        """Tác vụ nền của ``POST /retrain``."""
        self.tasks[task_id].update(status="RUNNING", started_at=_now())
        try:
            body, ran = self.refresh(force=force)
            self.tasks[task_id].update(status="SUCCESS", finished_at=_now(), as_of=body.get("as_of"),
                                       skipped=not ran)
        except Exception as e:  # noqa: BLE001 - báo lỗi về cho người gọi qua endpoint trạng thái
            logger.exception("retrain lỗi")
            self.tasks[task_id].update(status="FAILURE", finished_at=_now(), error=str(e))


def drift_view(body: dict) -> dict:
    """Phần trạng thái drift (M1 đọc ``champion_model``, ``drift_detected``, ``signals``)."""
    return {
        "timestamp_utc": body.get("generated_at"),
        "as_of": body.get("as_of"),
        "champion_model": body.get("champion_model"),
        "drift_detected": body.get("drift_detected"),
        "signals": body.get("signals"),
        "drift": body.get("drift"),
        "explanation_drift": body.get("explanation", {}).get("explanation_drift"),
        "recent_performance": body.get("recent_performance"),
    }


def explain_view(body: dict) -> dict:
    """Explanation Object + lời giải thích (cho ``/api/v1/xai/explain``)."""
    return {**body["explanation"], "natural_language": body.get("natural_language"),
            "llm_used": body.get("llm_used", False)}


def create_app(service: ForecastService) -> FastAPI:
    """Dựng FastAPI app trên một ``ForecastService``. Trang web nằm ở data-pipeline, gọi ``/api/v1/dashboard``."""
    app = FastAPI(
        title="ocl-xai Forecast + XAI API",
        description="Dự báo lợi suất vàng phiên kế tiếp (SGD + P3, online + continual) kèm giải thích theo concept "
                    "thị trường và lời giải thích của LLM. Không phải lời khuyên đầu tư.",
        version="2.0.0",
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/api/v1/dashboard")
    def dashboard():
        """Mọi thứ trang web cần trong một lần gọi: dự báo + giải thích (không gồm nến)."""
        body = service.body()
        exp = body["explanation"]
        return {"as_of": body.get("as_of"), "generated_at": body.get("generated_at"),
                "prediction": exp["prediction"], "uncertainty": exp.get("uncertainty"),
                "contexts": exp["contexts"], "explanation_drift": exp.get("explanation_drift"),
                "natural_language": body.get("natural_language"), "llm_used": body.get("llm_used", False),
                "drift": drift_view(body), "forecasts": body.get("forecasts"),
                "model": body.get("model"), "data": body.get("data"), "disclaimer": exp.get("disclaimer")}

    @app.get("/health")
    def health():
        cached = service.cache.exists()
        return {"status": "ok", "time": _now(), "cache": service.cache.name, "cache_exists": cached,
                "can_recompute": service.compute is not None}

    @app.post("/api/v1/xai/explain")
    @app.get("/api/v1/xai/explain")
    def xai_explain(request: Any = Body(default=None)):
        return explain_view(service.body())

    @app.post("/api/v1/xai/explain/natural")
    @app.get("/api/v1/xai/explain/natural")
    def xai_explain_natural(request: Any = Body(default=None)):
        body = service.body()
        return {"explanation_object": body["explanation"], "natural_language": body.get("natural_language"),
                "llm_used": body.get("llm_used", False), "validation": body.get("llm_validation")}

    @app.get("/api/v1/predict")
    def predict():
        body = service.body()
        return {**body["explanation"]["prediction"], "as_of": body.get("as_of"),
                "uncertainty": body["explanation"].get("uncertainty")}

    @app.get("/api/v1/forecast")
    @app.get("/forecast")
    @app.get("/forecast/latest")
    def forecast():
        return service.body()

    @app.get("/api/v1/continual/drift-status")
    @app.get("/drift-status")
    def drift_status():
        return drift_view(service.body())

    @app.post("/api/v1/continual/retrain", status_code=202)
    def retrain(background: BackgroundTasks, force: bool = False):
        """Học các phiên mới trong ``features_daily`` (tăng dần, không học lại từ đầu) rồi dự báo.

        Chưa có phiên mới thì bỏ qua (``skipped: true``); ``?force=true`` để tính lại.
        """
        if service.compute is None:
            raise HTTPException(501, "service đang chạy ở chế độ chỉ đọc cache, không tính lại được")
        running = [t for t, v in service.tasks.items() if v["status"] in ("PENDING", "RUNNING")]
        if running:
            return {"task_id": running[0], **service.tasks[running[0]]}
        task_id = f"retrain_{uuid.uuid4().hex[:12]}"
        service.tasks[task_id] = {"status": "PENDING", "submitted_at": _now()}
        background.add_task(service.run_task, task_id, force)
        return {"task_id": task_id, **service.tasks[task_id]}

    @app.get("/api/v1/continual/retrain/{task_id}")
    def retrain_status(task_id: str):
        if task_id not in service.tasks:
            raise HTTPException(404, f"không có tác vụ {task_id}")
        return {"task_id": task_id, **service.tasks[task_id]}

    @app.get("/explanation")
    def explanation():
        return service.body()["explanation"]

    @app.get("/concept-weights")
    def concept_weights():
        return service.body().get("concept_weights", {})

    return app


def build_service(snapshot: bool = False, use_llm: bool = True, cache: Path | None = None) -> ForecastService:
    """Service mặc định: cache trong ``final/data/processed``, tính lại bằng ``forecast_xai.compute_payload``."""
    def compute() -> dict:
        from final.experiment.forecast_xai import compute_payload
        return compute_payload(snapshot=snapshot, use_llm=use_llm)[0]
    from final.experiment.forecast_xai import cache_is_current
    return ForecastService(cache or output_path(snapshot), compute=compute, use_llm=use_llm,
                           is_current=None if snapshot else cache_is_current)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", action="store_true", help="dùng snapshot luận văn")
    parser.add_argument("--recompute", action="store_true", help="tính lại dự báo ngay khi khởi động (cần CapyMOA)")
    parser.add_argument("--no-llm", action="store_true", help="không gọi Claude, chỉ template")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    import uvicorn

    logging.basicConfig(level=logging.INFO)
    service = build_service(snapshot=args.snapshot, use_llm=not args.no_llm)
    if args.recompute:
        service.refresh(force=False)
    print(f"API: http://{args.host}:{args.port}/docs   (cache: {service.cache})", flush=True)
    uvicorn.run(create_app(service), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
