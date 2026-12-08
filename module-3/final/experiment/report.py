"""Bảng Markdown đủ 4 thước đo (MAE, DA, MSE, RMSE) + kiểm định cho mọi thiết kế — dùng cho nhật ký thử nghiệm.

Đọc ``final/results/<thiết kế>/summary/`` (sinh bởi ``evaluate``), ghi ``final/results/summary_tables.md``.

- Bảng 1 mỗi thiết kế: 4 thước đo + p của Pesaran–Timmermann, từng model × pipeline. Thêm dòng **P3 không replay**
  (biến thể đối chiếu k = 0 của ``variants.py``, seed 1, làm sau khi có kết quả): chỉ có thước đo và Pesaran–
  Timmermann, không vào các cặp và hiệu chỉnh Holm của bảng 2.
- Bảng 2 mỗi thiết kế: 3 cặp × 4 model — chênh lệch của cả 4 thước đo; p thô → p Holm (12 so sánh) của McNemar (DA)
  và Diebold–Mariano (MSE, MAE). RMSE xếp hạng giống MSE nên dùng chung kiểm định của MSE (protocol mục 4.1).
- Bảng chiều: mỗi cặp, bao nhiêu / 4 model pipeline đứng trước tốt hơn theo từng thước đo, và model nào có ý nghĩa.

Chạy từ ``module-3/``::

    python -m final.experiment.report
"""

from __future__ import annotations

import pandas as pd

from final.experiment.config import RESULTS_DIR
from final.experiment.metrics import pesaran_timmermann, point_metrics

DESIGNS = {"A": "Thiết kế A (2009–2026)", "B": "Thiết kế B (2024–2026)", "S2012": "Mốc chia S2012 (2013–2026)",
           "S2016": "Mốc chia S2016 (2017–2026)", "S2020": "Mốc chia S2020 (2021–2026)"}
MODEL = {"sgd": "SGD", "pa": "PA", "arf": "ARF", "sgbr": "SGBR"}
PAIR = {"p2_vs_p1": "P2 vs P1", "p3_vs_p2": "P3 vs P2", "p3_vs_p1": "P3 vs P1"}
ALPHA = 0.05


def number(x: float, digits: int = 4) -> str:
    """Số kiểu Việt Nam (dấu phẩy thập phân)."""
    return f"{x:.{digits}f}".replace(".", ",")


def p_value(raw: float, holm: float) -> str:
    """'p thô → p Holm'."""
    show = lambda p: "<0,001" if p < 0.001 else number(p, 3)    # noqa: E731
    return f"{show(raw)} → {show(holm)}"


def metrics_block(design: str) -> list[str]:
    """Bảng 4 thước đo của từng model × pipeline."""
    m = pd.read_csv(RESULTS_DIR / design / "summary" / "metrics.csv")
    lines = [f"**{DESIGNS[design]}** — {m.n.iloc[0]} phiên (DA trên {m.n_da.iloc[0]} phiên y ≠ 0). "
             "MAE %, DA %, MSE %², RMSE %.", "",
             "| Model | Pipeline | MAE | DA | MSE | RMSE | Pesaran–Timmermann p |", "|---|---|---|---|---|---|---|"]
    for model, part in m.groupby("model", sort=False):
        rows = [(r.pipeline.upper(), r) for _, r in part.iterrows()]
        extra = no_replay_metrics(design, model)
        if extra is not None:
            rows.append(("P3 không replay", extra))
        for name, r in rows:
            lines.append(f"| {MODEL[model]} | {name} | {number(100 * r.MAE)} | {number(100 * r.DA, 2)} | "
                         f"{number(1e4 * r.MSE)} | {number(100 * r.RMSE)} | {number(r.p_PT, 3)} |")
    lines += ["", "P3 không replay: biến thể đối chiếu (k = 0, giữ phát hiện và phản ứng khi drift), làm sau khi đã có "
              "kết quả; không thuộc các cặp kiểm định và hiệu chỉnh Holm ở bảng dưới."]
    return lines


def no_replay_metrics(design: str, model: str) -> pd.Series | None:
    """4 thước đo + Pesaran–Timmermann của P3 không replay (seed 1), trên đúng các phiên của bảng chính."""
    path = RESULTS_DIR / "variants" / design / "p3_k0" / model / "seed1" / "predictions.csv"
    if not path.exists():
        return None
    main = pd.read_csv(RESULTS_DIR / design / model / "seed1" / "predictions.csv", index_col="timestamp",
                       parse_dates=True)
    variant = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    assert variant.index.equals(main.index) and (variant["y"] - main["y"]).abs().max() < 1e-9, path
    y, forecast = variant["y"].to_numpy(), variant["p3_k0"].to_numpy()
    return pd.Series({**point_metrics(y, forecast), "p_PT": pesaran_timmermann(y, forecast)[1]})


def pairs_block(design: str) -> list[str]:
    """Bảng chênh lệch và kiểm định theo cặp."""
    p = pd.read_csv(RESULTS_DIR / design / "summary" / "pairs.csv")
    lines = ["", "| Model | Cặp | ΔMAE % · DM p thô → Holm | ΔDA (điểm %) · McNemar p thô → Holm | ΔMSE % · DM p thô → Holm "
             "| ΔRMSE % |", "|---|---|---|---|---|---|"]
    for _, r in p.iterrows():
        lines.append(f"| {MODEL[r.model]} | {PAIR[r.pair]} | {number(r.dMAE_pct, 2)} · {p_value(r.p_MAE, r.p_MAE_holm)} | "
                     f"{number(r.dDA_pp, 2)} · {p_value(r.p_DA, r.p_DA_holm)} | "
                     f"{number(r.dMSE_pct, 2)} · {p_value(r.p_MSE, r.p_MSE_holm)} | {number(r.dRMSE_pct, 2)} |")
    return lines


def direction_block() -> list[str]:
    """Mỗi cặp ở mỗi thiết kế: số model (trên 4) mà pipeline đứng trước tốt hơn, theo từng thước đo."""
    lines = ["| Thiết kế | Cặp | MAE tốt hơn | DA tốt hơn | MSE / RMSE tốt hơn | Có ý nghĩa sau Holm (p < 0,05) |",
             "|---|---|---|---|---|---|"]
    for design in DESIGNS:
        p = pd.read_csv(RESULTS_DIR / design / "summary" / "pairs.csv")
        for pair, g in p.groupby("pair", sort=False):
            significant = [f"{MODEL[r.model]} ({metric})" for _, r in g.iterrows()
                           for metric, column in (("MAE", "p_MAE_holm"), ("DA", "p_DA_holm"), ("MSE", "p_MSE_holm"))
                           if r[column] < ALPHA]
            lines.append(f"| {design} | {PAIR[pair]} | {(g.dMAE_pct < 0).sum()}/4 | {(g.dDA_pp > 0).sum()}/4 | "
                         f"{(g.dMSE_pct < 0).sum()}/4 | {', '.join(significant) or 'không'} |")
    return lines


def main() -> None:
    """Ghi ``results/summary_tables.md``."""
    blocks = [["### Chiều chênh lệch theo từng thước đo", ""] + direction_block()]
    blocks += [[f"### {DESIGNS[d]}", ""] + metrics_block(d) + pairs_block(d) for d in DESIGNS]
    text = "\n\n".join("\n".join(b) for b in blocks) + "\n"
    out = RESULTS_DIR / "summary_tables.md"
    out.write_text(text, encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
