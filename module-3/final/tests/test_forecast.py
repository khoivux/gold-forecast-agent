"""Lệnh dự báo hằng ngày ``final.experiment.forecast``: kiểm tra kỹ thuật, không thuộc protocol.

Khác ``test_experiment.py`` (kiểm tra trước khi chạy, chỉ dùng dữ liệu đến hết 2008), file này đọc snapshot sau
2008 để đối chiếu với kết quả ĐÃ LƯU của thiết kế B, giống ``run --extract-models``: chạy lại tất định rồi so,
không ghi gì vào ``final/results/`` và không dùng để ra quyết định nào.

- dự báo phiên cuối chỉ dùng dữ liệu đến phiên đó: cắt snapshot ở một phiên năm 2025 và xoá nhãn của nó thì dự
  báo P1, P2, P3 trùng hệt lượt chạy B đầy đủ ở phiên đó; đường dự báo và các mốc drift trước đó cũng trùng;
- phiên cuối đã có nhãn thì từ chối dự báo;
- JSON có đủ hai trường Agent của M1 đang đọc (``champion_model``, ``drift_detected``) và nhất quán bên trong;
- nhật ký: chạy lại cùng phiên thì thay dòng cũ, ``actual`` được điền khi phiên đó đã có nhãn;
- học tăng dần: lưu model, hôm sau nạp lại, học 1 phiên mới rồi dự báo (kể cả học bù nhiều phiên) ra dự báo trùng
  hệt lượt chạy liền mạch đã lưu; chạy lại cùng ngày không học thêm.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from final.experiment.config import RESULTS_DIR, load_detectors, load_experiment, load_tuned
from final.experiment.data import Dataset
from final.experiment.forecast import (MODEL, PIPELINE, RECENT, forecast_live, load_state, log_record, payload,
                                       run_forecast, update_log)
from final.experiment.runner import PIPELINES

CUT = pd.Timestamp("2025-06-30")                 # một phiên giữa đoạn test của thiết kế B
STORED = RESULTS_DIR / "B" / MODEL / "seed1"     # lượt chạy B đã lưu của model dùng cho demo
TOL = {"rtol": 1e-8, "atol": 1e-14}              # CSV kết quả ghi 10 chữ số có nghĩa (như run.verify_same)


@pytest.fixture(scope="module")
def config() -> dict:
    """Cấu hình thật."""
    return load_experiment()


@pytest.fixture(scope="module")
def cut(config) -> Dataset:
    """Snapshot đến hết phiên ``CUT``, xoá nhãn phiên cuối: giống dữ liệu sống sáng hôm sau phiên đó."""
    data = Dataset.load(config).until(CUT)
    y = data.y.copy()
    y[-1] = np.nan
    return Dataset(data.dates, data.feature_names, data.X_raw, data.sigma, y)


@pytest.fixture(scope="module")
def forecast(cut, config):
    """Một lần dự báo trên dữ liệu đã cắt."""
    return run_forecast(cut, config, load_tuned(), load_detectors())


@pytest.fixture(scope="module")
def stored() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dự báo và mốc drift đã lưu của lượt chạy B."""
    predictions = pd.read_csv(STORED / "predictions.csv", index_col="timestamp", parse_dates=True)
    drift = pd.read_csv(STORED / "drift_events.csv", parse_dates=["timestamp"])
    return predictions, drift


def test_forecast_equals_full_run_at_cut(forecast, stored):
    """Dự báo cho phiên sau CUT, chỉ với dữ liệu đến CUT, trùng dự báo của lượt chạy đầy đủ ở phiên CUT."""
    predictions, _ = stored
    assert forecast.as_of == CUT
    for pipeline, value in forecast.forecasts.items():
        assert np.isclose(value, predictions.loc[CUT, pipeline], **TOL), pipeline


def test_path_and_drift_before_cut_match_stored_run(forecast, stored):
    """Đường dự báo 2024 → trước CUT và các lần drift trước CUT trùng lượt chạy đã lưu."""
    predictions, drift = stored
    path = forecast.result.predictions
    assert path.index[0] == predictions.index[0] and path.index[-1] < CUT
    assert path.index.equals(predictions.loc[:path.index[-1]].index)
    for pipeline in ("p1", "p2", "p3"):
        assert np.allclose(path[pipeline], predictions.loc[path.index, pipeline], **TOL), pipeline
    before = drift[drift["timestamp"] < CUT]
    assert forecast.result.drift_events["timestamp"].tolist() == before["timestamp"].tolist()
    assert forecast.result.drift_events["kinds"].tolist() == before["kinds"].tolist()


def test_refuses_when_last_session_is_labelled(config):
    """Phiên cuối đã có nhãn (dữ liệu chưa đến phiên mới nhất) thì không dự báo."""
    with pytest.raises(ValueError, match="đã có nhãn"):
        run_forecast(Dataset.load(config).until(CUT), config, load_tuned(), load_detectors())


def test_payload_has_m1_fields_and_is_consistent(forecast):
    """JSON hợp lệ, có ``champion_model`` / ``drift_detected``, các trường khớp nhau."""
    body = payload(forecast, "test", gold_price=2000.0)
    json.dumps(body, allow_nan=False)
    assert body["as_of"] == str(CUT.date())
    assert body["champion_model"] == f"{MODEL}_{PIPELINE}"
    assert isinstance(body["drift_detected"], bool) and body["drift_detected"] == body["drift"]["adapting"]
    value = body["forecast"]["log_return"]
    assert value == forecast.forecasts[PIPELINE] and body["forecasts"] == forecast.forecasts
    assert body["forecast"]["direction"] == ("up" if value > 0 else "down")
    assert math.isclose(body["forecast"]["implied_price"], 2000.0 * math.exp(value))
    assert body["signals"]["D3"] == body["signals"]["D4"] == "n/a"
    last = body["drift"]["last_event"]
    if last is not None:
        assert last["sessions_ago"] >= 1
        assert body["drift"]["adapting"] == (last["sessions_ago"] < body["drift"]["adapt_sessions"])
    perf = body["recent_performance"]
    frame = forecast.result.predictions.iloc[-RECENT:]
    assert perf["sessions"] == RECENT and perf["to"] == str(frame.index[-1].date())
    assert math.isclose(perf["mae"]["p3"], float(np.mean(np.abs(frame["y"] - frame["p3"]))))


def test_log_replaces_same_session_and_fills_actual(forecast, cut, tmp_path):
    """Chạy lại cùng phiên thì thay dòng; phiên đã có nhãn được điền ``actual``, phiên cuối thì chưa."""
    path = tmp_path / "forecast_log.csv"
    body = payload(forecast, "test", gold_price=None)
    earlier = {**log_record(body), "as_of": str(cut.dates[-2].date()), "p3": 0.001}
    update_log(path, earlier, cut)
    update_log(path, log_record(body), cut)
    log = update_log(path, {**log_record(body), "p3": 0.5}, cut)
    assert log["as_of"].tolist() == [earlier["as_of"], body["as_of"]]
    assert log["p3"].tolist() == [0.001, 0.5]
    assert math.isclose(log["actual"].iloc[0], cut.y[-2])
    assert np.isnan(log["actual"].iloc[1])
    assert len(pd.read_csv(path)) == 2


def _cut(full: Dataset, day: pd.Timestamp) -> Dataset:
    """Snapshot đến hết ``day``, xoá nhãn phiên cuối."""
    data = full.until(day)
    y = data.y.copy()
    y[-1] = np.nan
    return Dataset(data.dates, data.feature_names, data.X_raw, data.sigma, y)


def test_incremental_learning_matches_continuous_run(config, stored, tmp_path):
    """Lưu model, hôm sau nạp lại, học phiên mới rồi dự báo: trùng hệt lượt chạy liền mạch đã lưu."""
    predictions, drift = stored
    full = Dataset.load(config)
    days = full.dates[full.dates >= CUT][:8]
    path = tmp_path / "state.pkl.gz"
    tuned, detectors = load_tuned(), load_detectors()
    fc, update = forecast_live(_cut(full, days[0]), config, tuned, detectors, path)
    assert update["mode"] == "rebuild" and path.exists()
    learned = update["sessions_learned_total"]
    for day, new in ((days[1], 1), (days[2], 1), (days[3], 1), (days[7], 4)):   # 4 = bỏ lỡ 3 ngày rồi học bù
        fc, update = forecast_live(_cut(full, day), config, tuned, detectors, path)
        assert update["mode"] == "incremental" and update["learned_now"] == new, update
        learned += new
        assert update["sessions_learned_total"] == learned == load_state(path).learned
        for p in PIPELINES:
            assert np.isclose(fc.forecasts[p], predictions.loc[day, p], **TOL), (day, p)
        assert fc.result.drift_events["timestamp"].tolist() == drift.loc[drift["timestamp"] < day, "timestamp"].tolist()
    json.dumps(payload(fc, "test", None, update), allow_nan=False)
    again, update = forecast_live(_cut(full, days[7]), config, tuned, detectors, path)
    assert update["mode"] == "incremental" and update["learned_now"] == 0 and again.forecasts == fc.forecasts
