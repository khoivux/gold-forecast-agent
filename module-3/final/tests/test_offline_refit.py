"""Kiểm tra cho ``final/experiment/offline_refit.py`` (OFF-R: học lại theo lô mỗi phiên, bổ sung sau kết quả).

- chống rò rỉ: dự báo phiên t không đổi khi đổi nhãn của mọi phiên ≥ t; OFF-R không học phiên đề thi D5;
- học lại có dùng nhãn mới: đổi nhãn một phiên ngay trước t thì dự báo phiên t đổi;
- BatchHuber tới đúng cực tiểu của hàm mục tiêu SGD (gradient ≈ 0), thấp hơn hàm mục tiêu của P1;
- kết quả đã ghi (nếu có) khớp đúng phiên test, nhãn và P1/P2/P3 của lượt chính.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from final.experiment import offline_batch as ob
from final.experiment import offline_refit as orf
from final.experiment.config import load_experiment
from final.experiment.data import Dataset, Design, prepare
from final.experiment.evaluate import read_predictions

PARAMS = {"sgd": {"alpha": 1.0}, "pa": {"C": 0.001}, "arf": {"min_samples_leaf": 0.05},
          "sgbr": {"n_estimators": 10, "max_depth": 1, "learning_rate": 0.05}}


@pytest.fixture(scope="module")
def prepared():
    config = load_experiment()
    return prepare(Dataset.load(config), Design.from_config("A", config), config)


def _with_labels(prepared, labels):
    return dataclasses.replace(prepared, y_scaled=labels)


@pytest.mark.parametrize("model", ob.MODELS)
def test_future_labels_do_not_change_forecast(prepared, model):
    steps = prepared.test_idx[100:103]
    base, _, _ = orf.refit_forecasts(model, PARAMS[model], prepared, seed=1, steps=steps)
    for i, t in enumerate(steps):
        noisy = prepared.y_scaled.copy()
        noisy[t:] = np.random.default_rng(i).normal(0, 50, noisy.size - t)     # nhãn của phiên ≥ t: chưa biết
        again, _, _ = orf.refit_forecasts(model, PARAMS[model], _with_labels(prepared, noisy), seed=1,
                                          steps=np.array([t]))
        assert again[0] == pytest.approx(base[i], abs=1e-10)


def test_exam_sessions_are_never_learned(prepared):
    assert prepared.exam.any()
    mask = orf.learnable_mask(prepared)
    assert not (mask & prepared.exam).any()
    t = prepared.test_idx[500]
    before = prepared.test_idx[prepared.test_idx < t]
    exams = before[prepared.exam[before]]
    noisy = prepared.y_scaled.copy()
    noisy[exams] = 99.0                                                          # đổi nhãn phiên đề thi
    a, _, _ = orf.refit_forecasts("sgd", PARAMS["sgd"], prepared, seed=1, steps=np.array([t]))
    b, _, _ = orf.refit_forecasts("sgd", PARAMS["sgd"], _with_labels(prepared, noisy), seed=1, steps=np.array([t]))
    assert a[0] == pytest.approx(b[0], abs=1e-10)


def test_refit_uses_newest_known_label(prepared):
    t = prepared.test_idx[200]
    s = int(np.flatnonzero(orf.learnable_mask(prepared)[:t])[-1])               # phiên học được gần t nhất
    assert t - s <= 2
    up, down = prepared.y_scaled.copy(), prepared.y_scaled.copy()
    up[s], down[s] = 500.0, -500.0          # Huber: ngoài vùng δ gradient chỉ theo dấu, nên đổi dấu mới chắc đổi
    a, _, _ = orf.refit_forecasts("sgd", PARAMS["sgd"], _with_labels(prepared, up), seed=1, steps=np.array([t]))
    b, _, _ = orf.refit_forecasts("sgd", PARAMS["sgd"], _with_labels(prepared, down), seed=1, steps=np.array([t]))
    assert abs(a[0] - b[0]) > 1e-8


def test_batch_huber_reaches_optimum_of_sgd_objective(prepared):
    X, y = prepared.X[prepared.offline_idx], prepared.y_scaled[prepared.offline_idx]
    model = ob.BatchHuber(alpha=1e-4).fit(X, y)
    _, grad = model._objective(np.append(model.coef_, model.intercept_), X, y)
    assert np.max(np.abs(grad)) < 1e-6                                          # điểm dừng: gradient ≈ 0
    from final.experiment.config import load_tuned
    from final.experiment.models import build_model, model_params
    params = model_params(load_experiment()["models"]["sgd"], load_tuned()["models"]["sgd"])
    sgd = build_model("sgd", params, prepared.n_features, 1)
    sgd.fit(X, y)                                                                # P1 của protocol: SGD 5 vòng
    w, b = sgd.prediction_weights()
    value = lambda coef, icpt: model._objective(np.append(coef, icpt), X, y)[0]
    assert value(model.coef_, model.intercept_) < value(w, b)                   # theo lô khớp train tốt hơn SGD


@pytest.mark.parametrize("design", ob.DESIGNS)
def test_saved_predictions_align_with_main_run(design):
    for model in ob.MODELS:
        path = orf.OUT_DIR / design / model / "seed1" / "predictions.csv"
        main = read_predictions(design, model, 1)
        if not path.exists() or main is None:
            pytest.skip("chưa chạy offline_refit hoặc lượt chính")
        saved = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        assert saved.index.equals(main.index)
        for column in ("y", "p1", "p2", "p3"):
            assert np.allclose(saved[column], main[column])
