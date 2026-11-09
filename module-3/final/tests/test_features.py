"""Test cho final/features/build_features.py.

Chạy từ thư mục ``module-3/``::

    python -m pytest final/tests -q

Cần ``final/data/processed/gold_daily.csv`` (dựng bằng ``build_processed``); thiếu thì bỏ qua.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from final.data_pipeline.download_raw import FINAL, load_config
from final.features import build_features as bf

PROCESSED = FINAL / load_config()["data"]["processed_file"]
pytestmark = pytest.mark.skipif(not PROCESSED.exists(), reason="chưa có gold_daily.csv")


@pytest.fixture(scope="module")
def processed() -> pd.DataFrame:
    return pd.read_csv(PROCESSED, parse_dates=["timestamp"], index_col="timestamp")


@pytest.fixture(scope="module")
def full(processed) -> pd.DataFrame:
    return bf.compute(processed)


def test_concepts_match_formulas():
    """Mỗi feature trong concepts.yaml có công thức và ngược lại; đủ 21 feature."""
    names = bf.feature_names()
    assert len(names) == 21
    concepts = bf.load_concepts()
    for concept in concepts.values():
        for name in concept["features"]:
            assert name in concept["evidence_templates"], f"{name} thiếu evidence_template"


def test_feature_set_frozen():
    """Bộ feature đã chốt 09/11/2026 (L10): concepts.yaml phải trùng đúng danh sách và
    thứ tự ghi trong snapshot đang dùng; snapshot không bị sửa (SHA-256)."""
    from final.data_pipeline.snapshot import load_snapshot

    _, features, manifest = load_snapshot()
    assert bf.feature_names() == manifest["features"]
    assert list(features.columns) == manifest["features"] + [bf.TARGET]


def test_formulas_unchanged_since_freeze(processed):
    """Công thức không đổi sau khi chốt: tính lại feature từ gold_daily của snapshot
    phải ra đúng features_daily của snapshot."""
    from final.data_pipeline.snapshot import load_snapshot

    gold, features, _ = load_snapshot()
    rebuilt, _ = bf.build(gold)
    pd.testing.assert_frame_equal(rebuilt, features, check_exact=False, rtol=1e-8,
                                  check_freq=False)


@pytest.mark.parametrize("cut", ["2004-12-31", "2008-09-15", "2015-06-30", "2020-04-21", "2026-01-30"])
def test_no_lookahead(processed, full, cut):
    """Chống rò rỉ: tính feature trên dữ liệu bị cắt tại ``cut`` phải cho đúng các giá trị
    như khi tính trên toàn bộ dữ liệu, ở mọi dòng ≤ cut. Nếu một công thức lỡ nhìn về
    tương lai (shift âm, rolling căn giữa...), giá trị gần mốc cắt sẽ khác."""
    part = bf.compute(processed.loc[:cut])
    names = bf.feature_names()
    pd.testing.assert_frame_equal(part[names], full.loc[part.index, names], check_exact=False, rtol=1e-12)


def test_target_is_next_return(processed, full):
    """target_return ở dòng t = ln(P_{t+1}/P_t) — nhãn đúng là phiên kế tiếp."""
    p = processed["gold_price"]
    t = processed.index[1000]
    nxt = processed.index[1001]
    assert full.loc[t, bf.TARGET] == pytest.approx(np.log(p[nxt] / p[t]))


def test_special_cases(processed, full):
    """Các trường hợp đặc biệt đã ghi trong note."""
    # GLD: 0 trước khi quỹ có và trong 60 phiên đầu.
    first_gld = processed["gld_tonnes"].first_valid_index()
    launch = processed.index.get_loc(first_gld)
    assert (full["gld_flow_5"].iloc[: launch + bf.GLD_LAUNCH_SESSIONS] == 0).all()
    # Dầu âm: oil_ret_5 = 0 quanh phiên giá âm, không phải NaN / inf.
    around = full.loc["2020-04-20":"2020-04-30", "oil_ret_5"]
    assert np.isfinite(around).all()
    # Sau warm-up không còn ô trống.
    frame, _ = bf.build(processed)
    assert not frame[bf.feature_names()].isna().any().any()
