"""Bộ 21 feature: khớp Module 3 (đối chiếu snapshot đã chốt) và không nhìn về tương lai."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from data_agent import cleaner
from features import builder, formulas
from tests.helpers import raw_series

M3_FINAL = Path(__file__).resolve().parents[2] / "module-3" / "final"
SNAPSHOT = M3_FINAL / "data" / "snapshot_2026-11-06"
needs_m3 = pytest.mark.skipif(not (SNAPSHOT / "gold_daily.csv").exists(), reason="không có snapshot module-3")


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT / name, parse_dates=["timestamp"], index_col="timestamp")


def test_concepts_define_exactly_21_features_with_formulas():
    names = formulas.feature_names()
    assert len(names) == len(set(names)) == 21


@needs_m3
def test_feature_list_matches_module3():
    theirs = yaml.safe_load((M3_FINAL / "config" / "concepts.yaml").read_text(encoding="utf-8"))["concepts"]
    assert formulas.feature_names() == [f for c in theirs.values() for f in c["features"]]


@needs_m3
def test_matches_module3_snapshot():
    """Cùng bảng mức thô => M1 phải ra đúng features_daily của M3 (giá trị, dòng bắt đầu, nhãn)."""
    expected = _read("features_daily.csv")
    got = builder.build_feature_matrix(_read("gold_daily.csv"))
    assert got.index[0] == expected.index[0] and len(got) == len(expected)
    pd.testing.assert_frame_equal(got[list(expected.columns)], expected, check_exact=False, rtol=1e-8,
                                  check_names=False, check_freq=False)


@pytest.mark.parametrize("cut", [60, 150, 250])
def test_no_lookahead(cut):
    """Cắt bỏ dữ liệu sau mốc không được làm đổi bất kỳ feature nào ở dòng <= mốc."""
    panel = cleaner.align(raw_series())
    full = formulas.compute(panel)
    part = formulas.compute(panel.iloc[: cut + 1])
    names = formulas.feature_names()
    pd.testing.assert_frame_equal(part[names], full.loc[part.index, names], check_exact=False, rtol=1e-12)


def test_end_to_end_alignment_is_causal():
    """Đổi dữ liệu thô từ ngày D trở đi không được làm đổi feature của mọi phiên <= D."""
    raw = raw_series()
    base = builder.build_feature_matrix(cleaner.align(raw))
    day = base.index[150]
    changed = {k: s.where(s.index <= day, s * 1.5) for k, s in raw.items()}
    alt = builder.build_feature_matrix(cleaner.align(changed))
    names = formulas.feature_names()
    pd.testing.assert_frame_equal(base.loc[:day, names], alt.loc[:day, names])


def test_target_is_next_session_log_return():
    panel = cleaner.align(raw_series())
    f = builder.build_feature_matrix(panel)
    p, t = panel["gold_price"], f.index[10]
    nxt = panel.index[panel.index.get_loc(t) + 1]
    assert f.loc[t, "target_return"] == pytest.approx(np.log(p[nxt] / p[t]))
    assert np.isnan(f["target_return"].iloc[-1])  # chưa đáo hạn
    assert not f[formulas.feature_names()].isna().any().any()


def test_gld_zero_before_launch_and_negative_oil_is_finite():
    panel = cleaner.align(raw_series())
    panel.loc[panel.index[:40], "gld_tonnes"] = np.nan
    panel.loc[panel.index[200], "oil"] = -37.63
    f = formulas.compute(panel)
    assert (f["gld_flow_5"].iloc[:100] == 0).all()  # 40 phiên trống + 60 phiên bơm vốn
    assert np.isfinite(f["oil_ret_5"].iloc[195:215]).all()
