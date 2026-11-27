"""Kiểm tra nhẹ cho ``final/experiment/figures.py`` (hình của chương kết quả).

- các phép tính phía sau hình: chênh |sai số| cộng dồn kết thúc đúng bằng chênh MAE; tổng trọng số theo concept lấy
  đúng feature trong ``concepts.yaml``; chiều kỳ vọng của concept; ma trận quên tương đối; định dạng số kiểu Việt Nam;
- khớp số liệu đã công bố: cột trung bình của hình 4 trùng cột "So với trung bình lịch sử" của bảng xếp hạng gộp;
- vẽ được cả 5 hình vào một thư mục tạm (không ghi vào ``final/results/``).

Hai test cuối cần file kết quả đã có trong ``final/results/``; thiếu thì bỏ qua.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from final.experiment.config import RESULTS_DIR
from final.experiment.figures import (FIGURES, concept_weights, cumulative_gap, expected_sign, relative_forgetting,
                                      relative_to_history, render, vn)
from final.features.build_features import load_concepts

HAVE_RESULTS = (RESULTS_DIR / "metrics_all_pipelines.csv").exists() and (RESULTS_DIR / "A" / "sgd" / "seed1").exists()


def test_cumulative_gap_ends_at_mae_difference():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(0, 0.01, (500, 3)), columns=["y", "p1", "p2"])
    gap = cumulative_gap(frame, "p2", "p1")
    mae = {p: (frame["y"] - frame[p]).abs().mean() for p in ("p1", "p2")}
    assert gap.iloc[-1] / len(frame) == pytest.approx(100 * (mae["p2"] - mae["p1"]), abs=1e-12)


def test_concept_weights_follow_concepts_yaml():
    concepts = load_concepts()
    features = [f for c in concepts.values() for f in c["features"]]
    assert len(features) == len(set(features)), "một feature thuộc hai concept"
    weights = pd.DataFrame([np.arange(1.0, len(features) + 2)], columns=[*features, "intercept"])
    grouped = concept_weights(weights, concepts)
    assert list(grouped.columns) == list(concepts)
    for name, concept in concepts.items():
        assert grouped[name].iloc[0] == weights[concept["features"]].sum(axis=1).iloc[0]
    assert grouped.iloc[0].sum() == weights[features].sum(axis=1).iloc[0]       # mọi feature, không có hệ số chặn
    with pytest.raises(KeyError):
        concept_weights(weights.drop(columns=features[0]), concepts)


def test_expected_sign_of_concept():
    def concept(*signs):
        return {"evidence_templates": {f"f{i}": {"expected_sign": s} for i, s in enumerate(signs)}}
    assert expected_sign(concept(0, 0)) == 0
    assert expected_sign(concept(1, 0)) == 1
    assert expected_sign(concept(-1, -1)) == -1
    assert expected_sign(concept(1, -1)) == 0


def test_relative_forgetting_is_zero_on_diagonal():
    matrix = np.array([[2.0, 4.0], [3.0, 5.0]])
    rel = relative_forgetting(matrix)
    assert np.allclose(np.diag(rel), 0)
    assert rel[1, 0] == pytest.approx(50.0) and rel[0, 1] == pytest.approx(-20.0)


def test_vietnamese_number_format():
    assert vn(-0.00058, 4, sign=True) == "\u22120,0006"
    assert vn(6.0595, 2, sign=True) == "+6,06"
    assert vn(-0.001, 2, sign=True) == "0,00"
    assert vn(0.7761, 4) == "0,7761"


@pytest.mark.skipif(not HAVE_RESULTS, reason="chưa có file kết quả trong final/results/")
def test_figure4_mean_column_matches_ranking():
    table = relative_to_history(pd.read_csv(RESULTS_DIR / "metrics_all_pipelines.csv"))
    ranking = pd.read_csv(RESULTS_DIR / "metrics_all_pipelines_ranking.csv").set_index(["model", "pipeline"])
    for key, row in ranking.iterrows():
        assert table.loc[key, "mean"] == pytest.approx(row["vs_hist_pct"], abs=1e-6), key


@pytest.mark.skipif(not HAVE_RESULTS, reason="chưa có file kết quả trong final/results/")
def test_render_all_figures(tmp_path):
    import matplotlib.image as mpimg

    paths = render(sorted(FIGURES), tmp_path)
    assert [p.name for p in paths] == [name for _, (name, _) in sorted(FIGURES.items())]
    for path in paths:
        image = mpimg.imread(path)
        assert image.ndim == 3 and image.shape[0] > 400 and image.shape[1] > 1000, path.name
    bare = render([1], tmp_path / "bare", bare=True)[0]
    assert mpimg.imread(bare).shape[0] < mpimg.imread(paths[0]).shape[0]       # bỏ tiêu đề và ghi chú thì thấp hơn
