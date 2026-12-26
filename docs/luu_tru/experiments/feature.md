# 8 feature chốt cho mô hình dự báo log return (module-3)

> **Trạng thái: CHỐT.** Mô hình log return 1 ngày của dự án (M2: PassiveAggressive, pretrain 2003–2008, học online từ
> 2009) dùng đúng 8 feature dưới đây. Cấu hình: [`config/online_config.yaml`](../../../ocl-xai/experiments/config/online_config.yaml) →
> `features.core_set`, `tasks.return.features: core`. Công thức: [`features/online_features.py`](../../../ocl-xai/experiments/features/online_features.py).
>
> Mô hình **biến động** (HAR + GVZ học online, `learners/har_online.py`) là mô hình riêng, **không** dùng bộ này.

---

## 1. Danh sách

| # | Feature | Ý nghĩa | Công thức (chỉ dùng dữ liệu đến hết phiên t) | Trường thô | Concept (XAI) |
|---|---|---|---|---|---|
| 1 | `ret_lag_1` | Lợi suất hôm nay | r<sub>t</sub> = ln(P<sub>t</sub> / P<sub>t−1</sub>) | `gold_price` | Market Momentum |
| 2 | `ret_lag_2` | Lợi suất hôm qua | r<sub>t−1</sub> | `gold_price` | Market Momentum |
| 3 | `mom_5` | Đà tăng/giảm 1 tuần | r<sub>t</sub> + r<sub>t−1</sub> + … + r<sub>t−4</sub> | `gold_price` | Market Momentum |
| 4 | `vol_20` | Biến động 1 tháng | độ lệch chuẩn (ddof = 1) của r<sub>t−19</sub> … r<sub>t</sub> | `gold_price` | Volatility |
| 5 | `vol_ratio_5_20` | Thị trường đang nóng lên hay nguội đi | sd(5 lợi suất gần nhất) / sd(20 lợi suất gần nhất) | `gold_price` | Volatility |
| 6 | `dist_ma_20` | Giá cách trung bình 20 phiên bao xa | P<sub>t</sub> / trung bình(P<sub>t−19</sub> … P<sub>t</sub>) − 1 | `gold_price` | Market Momentum |
| 7 | `dxy_ret_5` | Sức mạnh đồng USD trong 1 tuần | ln(DXY<sub>t</sub> / DXY<sub>t−5</sub>) | `dxy` | USD Weakness |
| 8 | `real_yield_diff_5` | Thay đổi lãi suất thực trong 1 tuần | RY<sub>t</sub> − RY<sub>t−5</sub> (điểm %; lấy **hiệu**, không lấy tỉ lệ, vì lãi suất có thể âm) | `real_yield` | Real Yield Pressure |

- r là **log return**; P là giá vàng; 5 phiên ≈ 1 tuần, 20 phiên ≈ 1 tháng giao dịch.
- Cả 8 feature đều **không thứ nguyên** (tỉ lệ, chênh lệch log, điểm %), nên so sánh được qua 23 năm dù giá vàng tăng
  từ ~350 lên ~5.000 USD.
- Concept lấy từ `module-2/config/concepts.yaml` (nhóm `(M3 daily)`), dùng cho phần giải thích của agent.

## 2. Nguồn dữ liệu

| Trường thô | Nguồn | Mã | Độ trễ công bố | Lý do độ trễ |
|---|---|---|---|---|
| `gold_price` | Yahoo Finance (vàng tương lai COMEX, chuỗi liên tục) | `GC=F` | 0 | Đây là giá chốt phiên t (13:30 ET) — chính là mốc dự báo |
| `dxy` | Yahoo Finance (chỉ số USD của ICE) | `DX-Y.NYB` | 1 ngày | DXY chốt 17:00 ET, **sau** giờ chốt giá vàng |
| `real_yield` | FRED (lợi suất TIPS 10 năm) | `DFII10` | 1 ngày | FRED công bố giá trị ngày t vào ngày hôm sau |

Độ trễ 1 ngày nghĩa là: ở phiên t, `dxy` và `real_yield` mang giá trị **ngày t−1**. Vì vậy `dxy_ret_5` và
`real_yield_diff_5` thực chất là thay đổi từ t−6 đến t−1.

## 3. Feature được sinh ra như thế nào

```
data_io/download.py      tải chuỗi thô (Yahoo, FRED)                     -> data/raw/*.csv
        |
data_io/align.py         lịch giao dịch vàng làm chuẩn;                  -> data/processed/gold_daily.csv
                         dịch mỗi chuỗi theo độ trễ công bố;                (5.971 phiên, 01/2003 -> 10/2026)
                         chỉ điền tiếp (ffill), CẤM nội suy / điền ngược;
                         bỏ 4 phiên nghỉ lễ còn giá cũ
        |
features/online_features.py   OnlineFeatureBuilder: tính 8 feature TRONG vòng lặp, mỗi ngày một lần,
                              chỉ giữ vài deque quá khứ -> tương lai không có trong bộ nhớ
        |
core/normalizer.py       RunningStandardizer: chuẩn hoá bằng trung bình / độ lệch chuẩn MỞ RỘNG của quá khứ,
                         biến đổi TRƯỚC rồi mới cập nhật thống kê; cắt ở ±3σ
        |
learner (M2)             dự báo -> chờ nhãn đáo hạn (hàng đợi trễ 1 phiên) -> mới học
```

**Khởi động:** feature cần 21 phiên lịch sử (`vol_20`, `dist_ma_20`) trước khi được dùng; trong lúc chưa đủ, mô hình
không dự báo.

**Nhãn đi kèm:** log return phiên sau, ln(P<sub>t+1</sub> / P<sub>t</sub>), **chia cho `vol_20`** khi học; dự báo nhân
ngược lại để ra log return.

**Chống rò rỉ** — `tests/test_leakage.py` (13 test) và `tests/test_learners.py`: không điền ngược, feature chỉ dùng quá
khứ, sửa dữ liệu tương lai không đổi feature quá khứ, chuẩn hoá nhân quả, hàng đợi nhãn đủ trễ. Tương quan của mỗi feature
ngày t với lợi suất cần dự báo đều ≤ 0,025 (`experiments/data_audit.py`).

## 4. Thống kê mô tả (giá trị thô, trước chuẩn hoá; 02/2003 → 10/2026, 5.951 phiên)

| Feature | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Trung vị | Lớn nhất | VIF |
|---|---|---|---|---|---|---|
| `ret_lag_1` | 0,00041 | 0,01155 | −0,11406 | 0,00055 | 0,08643 | 1,41 |
| `ret_lag_2` | 0,00041 | 0,01155 | −0,11406 | 0,00055 | 0,08643 | 1,34 |
| `mom_5` | 0,00204 | 0,02542 | −0,14442 | 0,00313 | 0,18585 | 3,13 |
| `vol_20` | 0,01063 | 0,00459 | 0,00319 | 0,00948 | 0,03561 | 1,01 |
| `vol_ratio_5_20` | 0,94438 | 0,33027 | 0,08267 | 0,92523 | 2,02139 | 1,03 |
| `dxy_ret_5` | 0,00002 | 0,01070 | −0,07997 | 0,00000 | 0,05292 | 1,28 |
| `real_yield_diff_5` | 0,00059 | 0,11375 | −0,86000 | 0,00000 | 0,79000 | 1,13 |
| `dist_ma_20` | 0,00407 | 0,02733 | −0,14443 | 0,00363 | 0,13492 | 2,47 |

VIF lớn nhất 3,1, số điều kiện 3,5 → phụ thuộc giữa các feature **thấp** (ngưỡng đáng lo thường là 5–10). Cặp tương quan
mạnh nhất `mom_5` ~ `dist_ma_20` = +0,76 (cùng đo xu hướng gần đây); `mom_5` chứa sẵn `ret_lag_1`, `ret_lag_2`.

## 5. Vì sao là 8 feature này

**Nguồn gốc:** bộ gọn định sẵn từ đầu theo spec/checklist module-3 ("Vòng 1: gọn 8 cột"), chọn theo **lý thuyết**, không
phải chọn bằng dữ liệu:
- 6 feature từ chính giá vàng — quá khứ gần (lợi suất, đà, khoảng cách trung bình) và trạng thái biến động; nhãn được chia
  cho `vol_20` nên biến động là thông tin bắt buộc phải có.
- 2 yếu tố ngoài có quan hệ kinh tế chặt nhất với vàng: **đồng USD** (vàng định giá bằng USD) và **lãi suất thực** (chi
  phí cơ hội của việc giữ vàng — vàng không trả lãi).

**Đã thử thay đổi — không gì tốt hơn ngoài mẫu (2009–2026):**

| Vòng | Thử | MAE so với 8 feature |
|---|---|---|
| `compare_features.py` | 21 / 77 / trải phẳng 90 – 180 cột (trên cửa sổ pretrain) | không tốt hơn rõ; 90–180 cột tệ hẳn |
| 30 | 15 yếu tố kinh tế (+ GLD, CFTC, EPU, Fed funds) | tệ hơn 0,73% (p = 0,001) |
| 34 | 22 feature của module-1 (dữ liệu module-2) | tệ hơn 1,95% (p = 0,012) |
| 37 | bỏ / thêm từng feature | mọi thay đổi ≤ 0,17% MAE, ≤ 0,6 điểm DA, không có ý nghĩa sau Holm |
| 38 | chọn từ 21 bằng loại ngược theo MAE / MSE / DA | các bộ chọn được tệ hơn 0,28–0,45% (2/3 có ý nghĩa) — quá khớp |

**Đóng góp từng feature (vòng 37, bỏ từng cái, 2009–2026):**

| Bỏ | MAE % | MSE %² | RMSE % | DA % | MAE thay đổi |
|---|---|---|---|---|---|
| *(không bỏ — đủ 8)* | **0,7741** | **1,2319** | **1,1099** | **52,00** | — |
| `ret_lag_1` | 0,7754 | 1,2331 | 1,1105 | 51,69 | +0,17% (p = 0,034; Holm 0,27) |
| `vol_20` | 0,7750 | 1,2341 | 1,1109 | 52,00 | +0,12% |
| `dxy_ret_5` | 0,7747 | 1,2325 | 1,1102 | 52,49 | +0,08% |
| `mom_5` | 0,7743 | 1,2318 | 1,1099 | 52,00 | +0,02% |
| `real_yield_diff_5` | 0,7741 | 1,2322 | 1,1100 | 52,52 | 0,00% |
| `ret_lag_2` | 0,7740 | 1,2315 | 1,1097 | 52,02 | −0,01% |
| `vol_ratio_5_20` | 0,7738 | 1,2320 | 1,1099 | 52,54 | −0,04% |
| `dist_ma_20` | 0,7737 | 1,2308 | 1,1094 | 52,18 | −0,04% |

(MAE thay đổi > 0: bỏ đi thì tệ hơn, tức feature có ích. Mốc so sánh: trung bình lịch sử MAE 0,7748%, "luôn tăng" DA 52,74%.)

## 6. Giới hạn cần ghi trong báo cáo

1. **Log return ngày gần như không dự báo được** — với bất kỳ bộ feature nào. 8 feature này giữ mô hình ngang trung bình
   lịch sử (MAE 0,7741% so với 0,7748%, không khác có ý nghĩa); không vượt "luôn tăng" về DA. Lý do và văn liệu:
   `EXPERIMENTS.md` (vòng 29–30), `docs/Report - KhanhDQ/chungminh-con-so-hop-ly.txt`.
2. **Chuỗi `GC=F` nối hợp đồng không điều chỉnh** — từ 2022 mỗi lần đổi hợp đồng (đầu tháng 2, 4, 6, 8, 10, 12) giá nhảy
   ~+0,5%; ảnh hưởng nhãn và 6/8 feature trên ~6 phiên/năm (`experiments/data_audit.py`).
3. **Phần giải thích (XAI) bị giới hạn ở 4 concept** (Market Momentum, Volatility, USD Weakness, Real Yield Pressure);
   rủi ro địa chính trị, VIX, lạm phát… chỉ có thể là *bối cảnh*, không phải lý do của dự báo.
4. **Phụ thuộc phiên bản thư viện:** PassiveAggressive của CapyMOA cần scikit-learn ≥ 1.8, hoặc lớp tương thích trong
   `learners/online.py` (kiểm bằng `tests/test_learners.py`).

## 7. Tái lập

```
python build_dataset.py                       # dựng data/processed/gold_daily.csv
python experiments/final_metrics.py           # bảng chốt (M2 với 8 feature)
python experiments/ablation_core.py           # vòng 37: bỏ / thêm từng feature
python experiments/feature_selection.py       # vòng 38: chọn từ 21 feature
python experiments/data_audit.py              # VIF, rò rỉ, chất lượng dữ liệu
python -m pytest -q tests                     # chống rò rỉ + tham số learner
```
