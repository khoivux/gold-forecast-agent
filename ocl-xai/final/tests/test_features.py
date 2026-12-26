"""Hợp đồng feature giữa data-pipeline và ocl-xai (``final/features/schema.py``).

Công thức, chống nhìn trước tương lai và nhãn do data-pipeline kiểm tra (``data-pipeline/tests/test_features.py``,
``test_leakage.py``, đối chiếu đúng snapshot này). Ở đây chỉ kiểm tra ocl-xai hiểu đúng bộ feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from final.features import schema
from final.snapshot import load_snapshot


def test_concepts_cover_21_features_with_evidence():
    """Đủ 21 feature, mỗi feature có evidence_template cho XAI."""
    names = schema.feature_names()
    assert len(names) == 21
    for concept in schema.load_concepts().values():
        for name in concept["features"]:
            assert name in concept["evidence_templates"], f"{name} thiếu evidence_template"


def test_feature_set_frozen():
    """Bộ feature đã chốt 09/11/2026 (L10): concepts.yaml trùng đúng danh sách và thứ tự ghi trong snapshot đang
    dùng; snapshot không bị sửa (SHA-256)."""
    _, features, manifest = load_snapshot()
    assert schema.feature_names() == manifest["features"]
    assert list(features.columns) == manifest["features"] + [schema.TARGET]


def test_target_is_next_log_return():
    """target_return ở dòng t = ln(P_{t+1}/P_t) trong snapshot."""
    gold, features, _ = load_snapshot()
    price = gold["gold_price"].reindex(features.index)
    expected = np.log(price.shift(-1) / price)
    pd.testing.assert_series_equal(features[schema.TARGET].iloc[:-1], expected.iloc[:-1], check_names=False,
                                   check_exact=False, rtol=1e-8, check_freq=False)
