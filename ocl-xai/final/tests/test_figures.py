"""Kiểm tra nhẹ cho ``final/experiment/figures.py`` (hình 6 của chương kết quả).

- định dạng số kiểu Việt Nam;
- vẽ được hình vào một thư mục tạm (không ghi vào ``final/results/``); bản ``--bare`` thấp hơn bản đủ.

Test vẽ cần file kết quả đã có trong ``final/results/``; thiếu thì bỏ qua.
"""

from __future__ import annotations

import pytest

from final.experiment.config import RESULTS_DIR
from final.experiment.figures import FIGURES, render, vn

HAVE_RESULTS = (RESULTS_DIR / "metrics_all_pipelines.csv").exists()


def test_vietnamese_number_format():
    assert vn(-0.00058, 4, sign=True) == "\u22120,0006"
    assert vn(6.0595, 2, sign=True) == "+6,06"
    assert vn(-0.001, 2, sign=True) == "0,00"
    assert vn(0.7761, 4) == "0,7761"


@pytest.mark.skipif(not HAVE_RESULTS, reason="chưa có file kết quả trong final/results/")
def test_render_all_figures(tmp_path):
    import matplotlib.image as mpimg

    paths = render(sorted(FIGURES), tmp_path)
    assert [p.name for p in paths] == [name for _, (name, _) in sorted(FIGURES.items())]
    for path in paths:
        image = mpimg.imread(path)
        assert image.ndim == 3 and image.shape[0] > 400 and image.shape[1] > 1000, path.name
    bare = render([sorted(FIGURES)[0]], tmp_path / "bare", bare=True)[0]
    assert mpimg.imread(bare).shape[0] < mpimg.imread(paths[0]).shape[0]       # bỏ tiêu đề và ghi chú thì thấp hơn
