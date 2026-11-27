"""Kiểm tra trước khi chạy (protocol mục 6.3). Chỉ dùng dữ liệu đến hết 2008 — không nhìn đoạn test.

- suy biến: P3 với k = 0 và tắt phản ứng drift trùng hệt P2; P1 trùng một model chỉ pretrain, không học thêm;
- cùng điểm xuất phát, đủ dự báo trên đúng các ngày test;
- chống rò rỉ: đổi nhãn tương lai không đổi dự báo quá khứ; đổi nhãn phiên đề thi D5 không đổi dự báo nào
  (không ai học, không lọt vào bộ nhớ replay hay bộ phát hiện drift); bộ chuẩn hoá chỉ dùng đoạn trước test;
- pretrain theo lô = học từng mẫu (cùng một thuật toán); cơ chế drift nội bộ của cây đã tắt; chạy lại ra y hệt.
- biến thể đối chiếu (P3-D8, P3 không replay) chỉ khác P3 chính đúng chỗ đã nêu; P3-D8 báo drift đúng phiên học
  đầu tiên của chế độ mới, P1 / P2 không đổi.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from final.experiment.config import load_experiment
from final.experiment.continual import ContinualConfig, DetectorConfig, RegimeDrift
from final.experiment.data import Dataset, Design, exam_mask, prepare, roll_mask
from final.experiment.metrics import diebold_mariano, holm, point_metrics
from final.experiment.models import build_model, load_model, model_params, save_model
from final.experiment.runner import pretrain, run
from final.experiment.variants import VARIANTS

# Tham số nhỏ cho test (không phải giá trị đã tune).
PARAMS = {
    "sgd": {"epsilon": 1.35, "alpha": 1e-3, "epochs": 3, "eta0": 1e-3, "polyak": 0.95},
    "pa": {"epsilon": 0.5, "epochs": 2, "eta0": 0.01, "polyak": None},
    "arf": {"ensemble_size": 3, "grace_period": 50, "split_confidence": 0.01, "lambda_param": 6.0,
            "learning_ratio": 0.02},
    "sgbr": {"boosting_iterations": 3, "grace_period": 50, "split_confidence": 0.01, "learning_rate": 1.0},
}
# Bộ phát hiện nhạy hơn thật để P3 có drift trong 504 phiên thử (đi qua nhánh phản ứng drift).
SENSITIVE = DetectorConfig(error_adwin_delta=0.5, error_ph_delta=0.005, error_ph_threshold=5.0,
                           mean_ph_delta=0.05, mean_ph_threshold=5.0, mean_clip=5.0, vol_adwin_delta=0.5)
MODELS = list(PARAMS)


@pytest.fixture(scope="module")
def config() -> dict:
    """Cấu hình thật, thêm hai "chế độ" giả trong 2007–2008 để thử ảnh chụp D5."""
    cfg = copy.deepcopy(load_experiment())
    cfg["regimes"] = [{"id": 1, "start": "2007-01-01", "end": "2007-12-31"},
                      {"id": 2, "start": "2008-01-01", "end": None}]
    return cfg


@pytest.fixture(scope="module")
def dataset(config) -> Dataset:
    """Snapshot cắt đến hết 2008."""
    return Dataset.load(config).until(pd.Timestamp("2008-12-31"))


@pytest.fixture(scope="module")
def prepared(dataset, config):
    """Thiết kế thử: pretrain 2003–2006, online + chấm 2007–2008, có đề thi và ảnh chụp."""
    design = Design("test", pd.Timestamp("2006-12-31"), pd.Timestamp("2006-12-31"), pd.Timestamp("2007-01-01"),
                    exams=True, snapshots=True, data_end=pd.Timestamp("2008-12-31"))
    return prepare(dataset, design, config)


def params_of(name: str, config: dict) -> dict:
    """Tham số đầy đủ (cố định + tham số test)."""
    return model_params(config["models"][name], PARAMS[name])


def continual(config: dict, k: int = 2, respond: bool = True) -> ContinualConfig:
    """Cấu hình lớp continual cho test."""
    return ContinualConfig.build(config["continual"], k=k, boost_m=3, boost_n=20, respond_to_drift=respond)


def run_model(prepared, config, name, k=2, respond=True, seed=1):
    """Một lượt chạy với tham số test."""
    return run(prepared, name, params_of(name, config), continual(config, k, respond), SENSITIVE, seed,
               config["continual"]["feature_ks"])


# ---------------------------------------------------------------------------------------------- suy biến

@pytest.mark.parametrize("name", MODELS)
def test_p3_without_continual_equals_p2(prepared, config, name):
    """P3 với k = 0 và tắt phản ứng drift cho dự báo trùng hệt P2."""
    p = run_model(prepared, config, name, k=0, respond=False).predictions
    np.testing.assert_array_equal(p["p3"].to_numpy(), p["p2"].to_numpy())


@pytest.mark.parametrize("name", MODELS)
def test_p1_never_learns_and_all_start_equal(prepared, config, name):
    """P1 = model chỉ pretrain (không học thêm, không bị ảnh hưởng khi P2/P3 học); phiên đầu ba pipeline trùng nhau."""
    p = run_model(prepared, config, name).predictions
    frozen = pretrain(name, params_of(name, config), prepared, prepared.pretrain_idx, seed=1)
    expected = [frozen.predict(prepared.X[t]) * prepared.sigma[t] for t in prepared.test_idx]
    np.testing.assert_allclose(p["p1"].to_numpy(), expected, rtol=0, atol=0)
    assert p.iloc[0]["p1"] == p.iloc[0]["p2"] == p.iloc[0]["p3"]
    assert not np.allclose(p["p2"], p["p1"])


@pytest.mark.parametrize("name", MODELS)
def test_continual_layer_changes_p3(prepared, config, name):
    """Có replay + phản ứng drift thì P3 khác P2, và P3 có xác nhận drift (đi qua nhánh phản ứng)."""
    result = run_model(prepared, config, name)
    assert not np.allclose(result.predictions["p3"], result.predictions["p2"])
    assert len(result.drift_events) > 0
    assert result.cost["train_calls_p3"] > result.cost["train_calls_p2"]


# ---------------------------------------------------------------------------------------------- dữ liệu và ngày

def test_regime_drift_fires_on_first_learned_session_of_new_regime():
    """Biến thể D8: drift ở phiên học đầu tiên của chế độ mới, kể cả khi phiên đầu chế độ là đề thi."""
    drift = RegimeDrift(np.array([1, 1, 2, 2, 3, 3]))
    fired = [step for step in (0, 1, 3, 5) if drift.update(0.0, 0.0, 0.0, step)]    # phiên 2 và 4 là đề thi
    assert fired == [3, 5]


@pytest.mark.parametrize("name", ["sgd", "arf"])
def test_regime_drift_changes_only_p3(prepared, config, name):
    """Biến thể D8: P1, P2 y hệt lượt thường; P3 có đúng một drift, ở phiên học đầu tiên của chế độ 2008."""
    params, ks = params_of(name, config), config["continual"]["feature_ks"]
    known = ContinualConfig.build({**config["continual"], "warmup": 0, "cooldown": 0}, k=2, boost_m=3, boost_n=20)
    usual = run(prepared, name, params, continual(config), SENSITIVE, 1, ks)
    oracle = run(prepared, name, params, known, SENSITIVE, 1, ks, regime_drift=True)
    for pipeline in ("p1", "p2"):
        np.testing.assert_array_equal(usual.predictions[pipeline], oracle.predictions[pipeline])
    assert not np.array_equal(usual.predictions["p3"], oracle.predictions["p3"])
    learned = prepared.online_idx[~prepared.exam[prepared.online_idx]]
    first = learned[prepared.regime[learned] == 2][0]
    assert oracle.drift_events["timestamp"].tolist() == [prepared.dates[first]]
    assert oracle.drift_events["kinds"].tolist() == ["regime"]


def test_variants_differ_from_main_p3_only_where_stated(config):
    """Biến thể đối chiếu chỉ khác P3 chính đúng chỗ đã nêu: P3-D8 bỏ khởi động / nghỉ, P3 không replay có k = 0."""
    tuned = {"continual": {"k": 2, "boost_m": 2, "boost_n": 50}}
    main = ContinualConfig.build(config["continual"], **tuned["continual"])
    d8, k0 = (VARIANTS[key].config(config, tuned) for key in ("p3_d8", "p3_k0"))
    assert (d8.warmup, d8.cooldown) == (0, 0) and replace(d8, warmup=main.warmup, cooldown=main.cooldown) == main
    assert k0.k == 0 and replace(k0, k=main.k) == main
    assert VARIANTS["p3_d8"].regime_drift and not VARIANTS["p3_k0"].regime_drift


def test_same_sessions_for_every_pipeline(prepared, config):
    """Mỗi pipeline có đúng một dự báo cho mọi phiên test, không thiếu, không NaN."""
    p = run_model(prepared, config, "sgd").predictions
    assert list(p.index) == list(prepared.dates[prepared.test_idx])
    assert len(p) == 504 and not p[["p1", "p2", "p3"]].isna().any().any()


def test_scaler_uses_only_pre_test(dataset, prepared, config):
    """Đổi feature sau mốc offline_end không làm đổi bộ chuẩn hoá (đầu vào các phiên trước vẫn y hệt)."""
    changed = replace(dataset, X_raw=np.where((dataset.dates > prepared.design.offline_end)[:, None],
                                              dataset.X_raw * 10 + 5, dataset.X_raw))
    other = prepare(changed, prepared.design, config)
    before = prepared.dates <= prepared.design.offline_end
    np.testing.assert_array_equal(other.X[before], prepared.X[before])


def test_exam_and_roll_masks():
    """Đề thi = phiên test thứ 10, 20, ...; roll đánh dấu phiên ngay trước 3 phiên đầu tháng giao hàng."""
    mask = exam_mask(30, np.arange(5, 30), every=10)
    assert np.flatnonzero(mask).tolist() == [14, 24]
    dates = pd.bdate_range("2024-01-24", "2024-02-09")
    roll = roll_mask(dates, [2], 3)
    assert [d.strftime("%m-%d") for d in dates[roll]] == ["01-31", "02-01", "02-02"]


# ---------------------------------------------------------------------------------------------- chống rò rỉ

@pytest.mark.parametrize("name", ["sgd", "arf"])
def test_future_labels_do_not_change_past_forecasts(prepared, config, name):
    """Đổi nhãn từ một mốc trở đi: mọi dự báo đến mốc đó không đổi (dự báo trước, học sau, trễ nhãn 1 phiên)."""
    cut = prepared.test_idx[250]
    y = prepared.y.copy()
    y[cut:] = -y[cut:] * 3
    other = replace(prepared, y=y, y_scaled=y / prepared.sigma)
    a = run_model(prepared, config, name).predictions
    b = run_model(other, config, name).predictions
    until = a.index <= prepared.dates[cut]
    pd.testing.assert_frame_equal(a.loc[until, ["p1", "p2", "p3"]], b.loc[until, ["p1", "p2", "p3"]])
    assert not np.allclose(a.loc[~until, "p2"], b.loc[~until, "p2"])


@pytest.mark.parametrize("name", ["sgd", "sgbr"])
def test_exam_labels_are_never_used(prepared, config, name):
    """Đổi nhãn các phiên đề thi D5: không dự báo nào đổi — P2/P3 không học chúng, chúng không vào bộ nhớ replay
    (k = 2) hay bộ phát hiện drift."""
    y = prepared.y.copy()
    y[prepared.exam] = 0.5
    other = replace(prepared, y=y, y_scaled=y / prepared.sigma)
    a = run_model(prepared, config, name).predictions
    b = run_model(other, config, name).predictions
    pd.testing.assert_frame_equal(a[["p1", "p2", "p3"]], b[["p1", "p2", "p3"]])


def test_forgetting_matrix_shape(prepared, config):
    """D5: một ảnh chụp mỗi chế độ; P1 có mọi ảnh chụp giống nhau (quên = 0)."""
    forgetting = run_model(prepared, config, "sgd").forgetting
    assert set(forgetting) == {"p1", "p2", "p3"}
    assert forgetting["p1"].shape == (2, 2)
    np.testing.assert_array_equal(forgetting["p1"][0], forgetting["p1"][1])


# ---------------------------------------------------------------------------------------------- model

@pytest.mark.parametrize("name", ["sgd", "pa"])
def test_batch_pretrain_equals_sample_by_sample(prepared, config, name):
    """Pretrain bằng partial_fit cả mảng (shuffle=False) = gọi train từng mẫu theo thứ tự: cùng một thuật toán."""
    idx = prepared.pretrain_idx
    batch = build_model(name, params_of(name, config), prepared.n_features, seed=1)
    batch.fit(prepared.X[idx], prepared.y_scaled[idx])
    stream = build_model(name, params_of(name, config), prepared.n_features, seed=1)
    for _ in range(stream.epochs):
        for t in idx:
            stream.train(prepared.X[t], prepared.y_scaled[t])
    np.testing.assert_allclose(batch.learner.coef_, stream.learner.coef_, rtol=0, atol=1e-12)


def test_tree_internal_drift_is_off(config):
    """ARF: tắt ADWIN từng cây (-u) và cây nền (-q), Page-Hinkley của cây = 10^9, bước học lá cố định (-p).
    SGBR: Page-Hinkley của FIMTDD = 10^9."""
    arf = build_model("arf", params_of("arf", config), 21, seed=1).option_string()
    sgbr = build_model("sgbr", params_of("sgbr", config), 21, seed=1).option_string()
    assert " -u" in arf and " -q" in arf and "-h 1000000000" in arf and " -p)" in arf
    assert "-h 1000000000" in sgbr


@pytest.mark.parametrize("name", ["arf", "sgbr"])
def test_same_seed_same_result(prepared, config, name):
    """Cùng seed → dự báo y hệt (cả P3 có lấy mẫu replay)."""
    a = run_model(prepared, config, name).predictions
    b = run_model(prepared, config, name).predictions
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------------------------- lưu model

@pytest.mark.parametrize("name", MODELS)
def test_saved_models_reload_identically(prepared, config, name, tmp_path):
    """Model cuối, điểm xuất phát và ảnh chụp lưu ra file rồi đọc lại: dự báo y hệt, và vẫn học tiếp được."""
    result = run_model(prepared, config, name)
    assert set(result.models) == {"start", "p1", "p2", "p3"}
    assert [r for r, _ in result.snapshots["p3"]] == [1, 2]
    x, y = prepared.X[prepared.test_idx[-1]], float(prepared.y_scaled[prepared.test_idx[-1]])
    for key, model in result.models.items():
        before = model.predict(x)
        save_model(model, tmp_path / f"{key}.pkl.gz")
        loaded = load_model(tmp_path / f"{key}.pkl.gz")
        assert loaded.predict(x) == before
        for _ in range(20):                   # nhãn lệch hẳn để PA (vùng bỏ qua ε) chắc chắn cập nhật
            loaded.train(x, y + 5.0)
            loaded.end_session()
        assert loaded.predict(x) != before and model.predict(x) == before   # học tiếp được, bản gốc không đổi


def test_weight_trajectory_matches_forecasts(prepared, config):
    """Đường đi trọng số (M-SGD) tái tạo đúng dự báo của P2 ở mọi phiên test."""
    result = run_model(prepared, config, "sgd")
    w = result.weights["p2"].loc[result.predictions.index]
    X = prepared.X[prepared.test_idx]
    linear = np.sum(X * w.iloc[:, :-1].to_numpy(), axis=1) + w["intercept"].to_numpy()
    forecast = linear * prepared.sigma[prepared.test_idx]
    np.testing.assert_allclose(forecast, result.predictions["p2"].to_numpy(), rtol=1e-12, atol=1e-15)
    assert list(w.columns[:-1]) == list(prepared.feature_names)


# ---------------------------------------------------------------------------------------------- thước đo

def test_metrics_conventions():
    """DA bỏ phiên y = 0 và tính ŷ = 0 là sai; RMSE = √MSE; DM âm khi A tốt hơn; Holm không giảm p."""
    m = point_metrics(np.array([0.01, -0.02, 0.0, 0.03]), np.array([0.02, 0.0, 0.01, -0.01]))
    assert m["n_da"] == 3 and m["DA"] == pytest.approx(1 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(m["MSE"]))
    rng = np.random.default_rng(0)
    stat, p = diebold_mariano(rng.random(500), rng.random(500) + 0.2)
    assert stat < 0 and p < 0.01
    raw = pd.Series([0.01, 0.04, 0.03])
    assert (holm(raw) >= raw).all() and holm(raw).tolist() == pytest.approx([0.03, 0.06, 0.06])
