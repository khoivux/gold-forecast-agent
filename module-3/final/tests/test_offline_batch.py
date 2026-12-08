"""Kiểm tra cho ``final/experiment/offline_batch.py`` (offline truyền thống theo lô, bổ sung sau kết quả).

- chống rò rỉ: đổi nhãn ngoài cửa sổ train không đổi dự báo; tune không đọc dữ liệu sau 2008;
- đúng nghĩa "theo lô": thứ tự các mẫu train không đổi kết quả (khác SGD học từng mẫu);
- quy tắc chọn: ``rule`` là bộ đầu tiên trong vùng hoà 0,1%, ``argmin`` là MAE nhỏ nhất;
- kết quả đã ghi (nếu có) khớp đúng phiên và nhãn của lượt chính.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from final.experiment import offline_batch as ob
from final.experiment.config import load_experiment
from final.experiment.data import Dataset, Design, prepare
from final.experiment.evaluate import read_predictions


@pytest.fixture(scope="module")
def setup():
    config = load_experiment()
    data = Dataset.load(config)
    return config, data, prepare(data, Design.from_config("A", config), config)


FAST = {"sgd": {"alpha": 1.0}, "pa": {"C": 0.001}, "arf": {"min_samples_leaf": 0.05},
        "sgbr": {"n_estimators": 10, "max_depth": 1, "learning_rate": 0.05}}


@pytest.mark.parametrize("model", ob.MODELS)
def test_labels_outside_train_window_do_not_change_forecast(setup, model):
    _, _, prepared = setup
    train, test = prepared.offline_idx, prepared.test_idx[:200]
    base = ob.fit_predict(model, FAST[model], prepared, train, test, seed=1)
    noisy = prepared.y_scaled.copy()
    outside = np.setdiff1d(np.arange(len(noisy)), train)
    noisy[outside] = np.random.default_rng(0).normal(0, 50, outside.size)
    changed = dataclasses.replace(prepared, y_scaled=noisy)
    assert np.allclose(base, ob.fit_predict(model, FAST[model], changed, train, test, seed=1))


@pytest.mark.parametrize("model", ["sgd", "pa"])
def test_batch_fit_ignores_sample_order(setup, model):
    _, _, prepared = setup
    train, test = prepared.offline_idx, prepared.test_idx[:200]
    forward = ob.fit_predict(model, FAST[model], prepared, train, test, seed=1)
    backward = ob.fit_predict(model, FAST[model], prepared, train[::-1], test, seed=1)
    assert np.allclose(forward, backward, atol=1e-5)


def test_tune_reads_only_up_to_2008_and_picks_by_rule(setup):
    config, data, _ = setup
    chosen, table = ob.tune(config, data)
    tuned = prepare(data, Design.from_config("tune", config), config)
    assert tuned.dates.max() <= pd.Timestamp("2008-12-31")
    for model in ob.MODELS:
        part = table[table["model"] == model].reset_index(drop=True)
        assert len(part) == len(ob.grid(ob.GRIDS[model]))
        mae = part["MAE"].to_numpy()
        first_tied = int(np.flatnonzero(mae <= mae.min() * (1 + config["tie_tolerance"]))[0])
        assert part["chosen"].to_numpy().nonzero()[0].tolist() == [first_tied]
        assert part["argmin"].to_numpy().nonzero()[0].tolist() == [int(np.argmin(mae))]
        assert chosen["rule"][model] == ob.grid(ob.GRIDS[model])[first_tied]


@pytest.mark.parametrize("design", ob.DESIGNS)
def test_saved_predictions_align_with_main_run(design):
    for model in ob.MODELS:
        path = ob.OUT_DIR / design / model / "seed1" / "predictions.csv"
        main = read_predictions(design, model, 1)
        if not path.exists() or main is None:
            pytest.skip("chưa chạy offline_batch hoặc lượt chính")
        saved = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        assert saved.index.equals(main.index)
        assert np.allclose(saved["y"], main["y"])
