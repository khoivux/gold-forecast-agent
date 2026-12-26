# feature_trials: thử bớt feature cho SGD và PA

> **Bổ sung sau kết quả, chỉ để đối chiếu (L10). Không cho kết quả dùng được: không thay code chính.** Code của
> `final/` và bộ 21 feature giữ nguyên. Script dùng lại lớp của `final/` trong file riêng. Cho bộ 21 feature đi qua
> đúng đường code này thì P1, P2, P3 trùng hệt kết quả đã lưu (đã kiểm ở thiết kế B, model PA).

Chạy từ `module-3/`:

```
.venv\Scripts\python.exe -m experiments.feature_trials.feature_subsets --set gold_only
.venv\Scripts\python.exe -m experiments.feature_trials.feature_subsets --set no_gold
```

Thêm `--summary` để chỉ tổng hợp lại từ dự báo đã lưu. Mỗi bộ chạy khoảng 1,5 phút.

## Cách làm

- Hai bộ feature:
  - `gold_only` (**bộ 4**): chỉ `ret_1`, `mom_2`, `mom_5`, `vol_20`, tức các feature tính từ chính giá vàng.
  - `no_gold` (**bộ 16**): bỏ 4 feature trên và `gold_silver_ratio_chg_5` (tỉ số này dùng giá vàng phiên t − 1).
    Nhãn học vẫn là lợi suất / `vol_20`, và model vẫn học hệ số chặn từ nhãn quá khứ. Chỉ phần đầu vào bị bỏ thông
    tin giá vàng.
- Model SGD và PA. Pipeline P1, P2, P3, P3 không replay (k = 0). Chạy 5 thiết kế, seed 1.
- Không tune lại. Siêu tham số, ngưỡng phát hiện drift, lớp continual, chuẩn hoá và mốc thời gian giữ như lượt chính.
  Siêu tham số vốn được tune trên bộ 21.
- So với bộ 21 đã lưu trên đúng các phiên test. Kiểm định Diebold–Mariano trên |sai số| (Newey–West), hiệu chỉnh
  Holm trong từng thiết kế (8 phép thử).

## Kết quả

Bảng đầy đủ (4 thước đo, từng thiết kế, so với trung bình lịch sử): `results/gold_only/summary.md`,
`results/no_gold/summary.md`.

MAE thay đổi so với bộ 21, trung bình qua 5 thiết kế (âm là tốt hơn):

| Model | Pipeline | Bộ 4 | Bộ 16 | Bộ tốt nhất theo số thiết kế (21 / 4 / 16) |
|---|---|---|---|---|
| SGD | P1 | +0,07% | +0,12% | 3 / 1 / 1 |
| SGD | P2 | +0,07% | +0,08% | 3 / 2 / 0 |
| SGD | P3 | −0,05% | +0,09% | 1 / 3 / 1 |
| SGD | P3 không replay | +0,08% | +0,09% | 3 / 2 / 0 |
| PA | P1 | −0,30% | −0,06% | 1 / 3 / 1 |
| PA | P2 | −0,22% | −0,03% | 2 / 3 / 0 |
| PA | P3 | −0,13% | −0,03% | 1 / 2 / 2 |
| PA | P3 không replay | −0,28% | −0,04% | 1 / 4 / 0 |

Nhận xét:

- **SGD:** không bộ nào khác bộ 21 có ý nghĩa thống kê. Chênh nhiều nhất 0,31% (bộ 4) và 0,28% (bộ 16).
- **PA:** bớt feature thường tốt hơn, dù bớt nhóm nào. Các ô có ý nghĩa (Holm, p < 0,05) đều nghiêng về bộ nhỏ:
  - bộ 4: A P2 (−0,66%), A P3 không replay (−0,62%), S2012 P1 (−0,67%);
  - bộ 16: S2012 P1 (−0,85%), A P3 (−0,68%).

  Cách giải thích hợp lý: PA không có phạt nên dễ học theo nhiễu, càng nhiều feature thì càng nhiễu.
- **Hướng dự báo:**
  - Với bộ 4, model báo tăng ở 87–98% số phiên. Nó gần như chỉ học được độ trôi dương của vàng, giống mốc trung bình
    lịch sử.
  - Với bộ 16, PA ở thiết kế A chỉ báo tăng ở 68–75% số phiên. Nhưng DA không tốt hơn: 51,2–52,3%, trong khi trung
    bình lịch sử đạt 52,9%.
- **Kết luận:** không nhóm feature nào, giá vàng lịch sử hay vĩ mô, mang thông tin dự báo đo được cho lợi suất ngày
  hôm sau. MAE của cả ba bộ chỉ xê dịch trong khoảng ±0,3% quanh trung bình lịch sử. Phần model học được thực chất là
  hệ số chặn, tức độ trôi dương, vốn có sẵn trong nhãn quá khứ. Giữ nguyên bộ 21 feature của `final/`.
