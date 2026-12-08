"""Kiểm tra trước khi chạy. Chỉ dùng dữ liệu đến hết 2008 — không nhìn đoạn test.

- suy biến: P3 với k = 0 và tắt phản ứng drift trùng hệt P2; P1 trùng một model chỉ pretrain, không học thêm;
- cùng điểm xuất phát, đủ dự báo trên đúng các ngày test;
- chống rò rỉ: đổi nhãn tương lai không đổi dự báo quá khứ; đổi nhãn phiên đề thi D5 không đổi dự báo nào
  (không ai học, không lọt vào bộ nhớ replay hay bộ phát hiện drift); bộ chuẩn hoá chỉ dùng đoạn trước test;
- pretrain theo lô = học từng mẫu (cùng một thuật toán); cơ chế drift nội bộ của cây đã tắt; chạy lại ra y hệt.
- P3 không replay (P3-NR) chỉ khác P3 ở k = 0, và chạy chung lượt không làm đổi P3.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from final.experiment.config import load_experiment
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, exam_mask, prepare
from final.experiment.metrics import point_metrics
from final.experiment.models import build_model, load_model, model_params, save_model
from final.experiment.runner import pretrain, run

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
    """Cấu hình thật (bản sao để test không sửa nhầm)."""
    return copy.deepcopy(load_experiment())


@pytest.fixture(scope="module")
def dataset(config) -> Dataset:
    """Snapshot cắt đến hết 2008."""
    return Dataset.load(config).until(pd.Timestamp("2008-12-31"))


@pytest.fixture(scope="module")
def prepared(dataset, config):
    """Thiết kế thử: pretrain 2003–2006, online + chấm 2007–2008, có đề thi."""
    design = Design("test", pd.Timestamp("2006-12-31"), pd.Timestamp("2006-12-31"), pd.Timestamp("2007-01-01"),
                    exams=True, data_end=pd.Timestamp("2008-12-31"))
    return prepare(dataset, design, config)


def params_of(name: str, config: dict) -> dict:
    """Tham số đầy đủ (cố định + tham số test)."""
    return model_params(config["models"][name], PARAMS[name])


def continual(config: dict, k: int = 2, respond: bool = True) -> ContinualConfig:
    """Cấu hình lớp continual cho test."""
    return ContinualConfig.build(config["continual"], k=k, boost_m=3, boost_n=20, respond_to_drift=respond)


def run_model(prepared, config, name, k=2, respond=True, seed=1):
    """Một lượt chạy với tham số test."""
    return run(prepared, name, params_of(name, config), continual(config, k, respond), SENSITIVE, seed)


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

@pytest.mark.parametrize("name", ["sgd", "arf"])
def test_p3_k0_is_p3_without_replay_and_leaves_p3_alone(prepared, config, name):
    """P3-NR chỉ khác P3 ở k = 0; chạy chung lượt không làm đổi P1, P2, P3; P3-NR trùng một lượt P3 có k = 0."""
    both = run_model(prepared, config, name)
    alone = run(prepared, name, params_of(name, config), continual(config), SENSITIVE, 1, with_k0=False)
    k0 = run_model(prepared, config, name, k=0)
    assert both.pipes.p3_k0.config == replace(both.pipes.p3.config, k=0)
    pd.testing.assert_frame_equal(both.predictions.drop(columns="p3_k0"), alone.predictions)
    np.testing.assert_array_equal(both.predictions["p3_k0"].to_numpy(), k0.predictions["p3"].to_numpy())
    assert both.drift["p3_k0"].equals(k0.drift["p3"])


def test_same_sessions_for_every_pipeline(prepared, config):
    """Mỗi pipeline có đúng một dự báo cho mọi phiên test, không thiếu, không NaN."""
    p = run_model(prepared, config, "sgd").predictions
    assert list(p.index) == list(prepared.dates[prepared.test_idx])
    assert len(p) == 504 and not p[["p1", "p2", "p3", "p3_k0"]].isna().any().any()


def test_scaler_uses_only_pre_test(dataset, prepared, config):
    """Đổi feature sau mốc offline_end không làm đổi bộ chuẩn hoá (đầu vào các phiên trước vẫn y hệt)."""
    changed = replace(dataset, X_raw=np.where((dataset.dates > prepared.design.offline_end)[:, None],
                                              dataset.X_raw * 10 + 5, dataset.X_raw))
    other = prepare(changed, prepared.design, config)
    before = prepared.dates <= prepared.design.offline_end
    np.testing.assert_array_equal(other.X[before], prepared.X[before])


def test_exam_mask():
    """Đề thi = phiên test thứ 10, 20, ..."""
    mask = exam_mask(30, np.arange(5, 30), every=10)
    assert np.flatnonzero(mask).tolist() == [14, 24]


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
    pd.testing.assert_frame_equal(a.loc[until, ["p1", "p2", "p3", "p3_k0"]], b.loc[until, ["p1", "p2", "p3", "p3_k0"]])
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
    pd.testing.assert_frame_equal(a[["p1", "p2", "p3", "p3_k0"]], b[["p1", "p2", "p3", "p3_k0"]])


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
    """Model cuối và điểm xuất phát lưu ra file rồi đọc lại: dự báo y hệt, và vẫn học tiếp được."""
    result = run_model(prepared, config, name)
    assert set(result.models) == {"start", "p1", "p2", "p3"}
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


def test_reproduce_detects_changed_bytes(prepared, config, tmp_path):
    """``reproduce.compare_run``: lượt vừa lưu trùng hết; sửa một chữ số hay một mốc drift là bị bắt."""
    from final.experiment.reproduce import compare_run
    from final.experiment.run import save

    result = run_model(prepared, config, "sgd")
    folder = tmp_path / "run"
    save(result, folder, {})
    assert compare_run(result, folder) == []
    path = folder / "predictions.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    last = lines[-1].split(",")
    last[2] = last[2][:-1] + ("1" if last[2][-1] != "1" else "2")      # đổi chữ số cuối của P1, phiên cuối
    path.write_text("\n".join(lines[:-1] + [",".join(last)]) + "\n", encoding="utf-8")
    drift = folder / "drift_events_p3_k0.csv"
    drift.write_text(drift.read_text(encoding="utf-8") + "2099-01-01,relation,True\n", encoding="utf-8")
    assert compare_run(result, folder) == ["predictions.csv", "drift_events_p3_k0.csv"]


def test_second_dataset(dataset, prepared, config, tmp_path, monkeypatch):
    """Dataset thử nghiệm phụ (``datasets.py``): ít feature, σ và nhãn tự tính từ gold_price trùng ``vol_20`` và
    ``target_return`` của snapshot; chạy được cùng ``runner.run``; file bị sửa thì bị chặn; kết quả để riêng."""
    from final.experiment import datasets
    from final.experiment.config import RESULTS_DIR, TUNED_FILE, results_dir, tuned_file
    from final.snapshot import snapshot_dir

    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path / "datasets")
    folder = snapshot_dir(config["data"]["snapshot"])
    gold = pd.read_csv(folder / "gold_daily.csv", index_col=0, parse_dates=True)[["gold_price"]]
    feats = pd.read_csv(folder / "features_daily.csv", index_col=0, parse_dates=True)
    names = ["ret_1", "mom_5", "dxy_ret_5"]
    csv = tmp_path / "three.csv"
    gold.join(feats[names], how="inner").loc[:"2008-12-31"].to_csv(csv)
    manifest = datasets.add(csv, "three")
    assert manifest["features"] == names and manifest["sigma_column"] == datasets.COMPUTED_SIGMA

    small = Dataset.load(config, "three")
    assert small.feature_names == tuple(names)
    common = dataset.dates.intersection(small.dates)
    assert len(common) == len(small.dates) > 1000
    pos, pos_small = dataset.dates.get_indexer(common), small.dates.get_indexer(common)
    np.testing.assert_allclose(small.sigma[pos_small], dataset.sigma[pos], rtol=1e-9)
    np.testing.assert_allclose(small.y[pos_small][:-1], dataset.y[pos][:-1], rtol=1e-9)   # phiên cuối 2008 có nhãn ở snapshot

    result = run(prepare(small, prepared.design, config), "sgd", params_of("sgd", config), continual(config), SENSITIVE, 1)
    assert result.predictions[["p1", "p2", "p3"]].notna().all().all()

    path = datasets.folder("three") / datasets.FILE
    path.write_text(path.read_text(encoding="utf-8").replace(",0.", ",1.", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        datasets.load("three")
    assert results_dir() == RESULTS_DIR and tuned_file() == TUNED_FILE
    assert results_dir("three") == RESULTS_DIR / "data_three" and tuned_file("three").name == "tuned_three.yaml"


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
    """DA bỏ phiên y = 0 và tính ŷ = 0 là sai; RMSE = √MSE."""
    m = point_metrics(np.array([0.01, -0.02, 0.0, 0.03]), np.array([0.02, 0.0, 0.01, -0.01]))
    assert m["n_da"] == 3 and m["DA"] == pytest.approx(1 / 3)
    assert m["RMSE"] == pytest.approx(np.sqrt(m["MSE"]))
