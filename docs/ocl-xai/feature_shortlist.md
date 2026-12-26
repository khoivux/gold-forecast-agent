# Danh sách feature đang giữ — mô hình log return (bản nháp)

> **Trạng thái: ĐÃ CHỐT ngày 09/11/2026** — dữ liệu chốt đến phiên 06/11/2026 (snapshot `final/data/snapshot_2026-11-06/`)
> và bộ **21 feature** ở mục 3, không thêm / bớt (quy tắc L10). Phần dưới giữ lại lịch sử quyết định.
>
> **Cập nhật 2026-12-06:** ocl-xai không còn tự tải dữ liệu hay tính feature (`final/data_pipeline/`, `build_features.py` đã xoá); data-pipeline làm việc đó. Các mục 4 trở đi mô tả quy trình cũ, giữ để tham khảo.
>
> Ghi lần đầu ngày 09/11/2026. Đây là các chuỗi thô KhanhDQ muốn giữ để cân nhắc
> tiếp; sẽ còn hỏi thêm và bổ sung feature khác. Bộ 8 feature đang chạy trong code vẫn là `core_set`
> ([`docs/luu_tru/experiments/feature.md`](../luu_tru/experiments/feature.md)) — file này **chưa** thay đổi gì trong config hay code.
>
> Nguyên tắc: chỉ dùng dữ liệu **thu thập miễn phí trên mạng**.
>
> Mọi đường dẫn trong file tính từ thư mục `ocl-xai/`. Code cũ của ocl-xai (vòng 1–38) đã gom vào `experiments/`
> ngày 09/11/2026 để tham khảo; code cuối cùng nằm ở `final/`.

Ký hiệu trạng thái: ✔ đã có trong `experiments/data/processed/gold_daily.csv` (dataset cũ) · ⬇ trước chỉ tải riêng.
Từ 09/11/2026 cả 14 chuỗi được tải và căn lịch bằng code trong `final/data_pipeline/` (xem mục 5).

## 1. Danh sách

| # | Chuỗi thô | Nguồn (mã) | Tần suất / độ trễ | Trạng thái | Feature dự kiến suy ra |
|---|---|---|---|---|---|
| 1 | `gold_price` | Yahoo `GC=F` | Ngày / 0 | ✔ | `ret_1`, `mom_2`, `mom_5`, `vol_20`, `gold_silver_ratio_chg_5` |
| 2 | `silver` | Yahoo `SI=F` | Ngày / 1 ngày | ✔ | `silver_ret_5`, `gold_silver_ratio_chg_5` |
| 3 | `real_yield` | FRED `DFII10` | Ngày / 1 ngày | ✔ | `real_yield_diff_1`, `real_yield_diff_5` |
| 4 | `nominal_2y` | FRED `DGS2` | Ngày / 1 ngày | ✔ | `y2_diff_5`, `fed_expect_spread`, `fed_expect_spread_diff_5` |
| 5 | `effr` | NY Fed (EFFR) | Ngày làm việc / 1 ngày | ⬇ | `fed_expect_spread`, `fed_expect_spread_diff_5` (ghép với `nominal_2y`) |
| 6 | `dxy` | Yahoo `DX-Y.NYB` | Ngày / 1 ngày | ✔ | `dxy_ret_1`, `dxy_ret_5` |
| 7 | `breakeven` | FRED `T10YIE` | Ngày / 1 ngày | ✔ | `breakeven_diff_5` |
| 8 | `oil` | Yahoo `CL=F` | Ngày / 1 ngày | ✔ | `oil_ret_5` — lưu ý giá âm ngày 20/04/2020 |
| 9 | `sp500` | Yahoo `^GSPC` | Ngày / 1 ngày | ✔ | `sp500_ret_5` |
| 10 | `gpr` | Caldara & Iacoviello, GPR theo ngày (`GPRD`) | Ngày (cả cuối tuần) / 1 ngày | ✔ | `gpr_ratio_30` |
| 11 | `gpr_threat` | Caldara & Iacoviello (`GPRD_THREAT`) | Ngày / 1 ngày | ✔ | `gpr_threat_minus_act` |
| 12 | `gpr_act` | Caldara & Iacoviello (`GPRD_ACT`) | Ngày / 1 ngày | ✔ | `gpr_threat_minus_act` |
| 13 | `gld_tonnes` | SPDR Gold Shares, lượng vàng quỹ GLD nắm giữ (tấn) | Ngày, từ 18/11/2004 / 1 ngày | ⬇ (09/11/2026) | `gld_flow_5` |
| 14 | `cftc_net` | CFTC COT legacy, vàng COMEX (088691): (đầu cơ long − short) / open interest | Tuần (chốt thứ Ba) / 7 ngày | ⬇ (09/11/2026) | `cftc_net`, `cftc_net_chg_4w` |

Ghi chú:
- **Mọi chuỗi chỉ lấy từ 01/01/2003** (theo `data.start` trong `experiments/config/online_config.yaml`), kể cả khi nguồn có
  lịch sử dài hơn (ví dụ GPR có từ 1985).
- "Độ trễ 1 ngày": ở phiên t dùng giá trị của ngày t−1, vì các chuỗi này chốt hoặc được công bố sau giờ chốt giá
  vàng COMEX (13:30 ET). Quy ước giống `experiments/data_io/align.py`.
- Đã có trong dataset nhưng **không** giữ ở bản nháp này: `vix`, `nominal_10y`, `cpi`, `gvzr`, `gvzd`.

## 2. Lưu ý từng chuỗi

**`effr`:** lãi suất Fed hiệu dụng (mức hiện tại, không phải kỳ vọng). Tải ngày 09/11/2026 từ API của NY Fed
(`https://markets.newyorkfed.org/api/rates/unsecured/effr/search.csv?startDate=2003-01-01&endDate=...`) vì FRED từ chối
kết nối lúc tải; đọc bằng `load_effr` trong `experiments/data_io/drivers.py` (cùng định dạng file vòng 30). NY Fed công bố EFFR ngày d vào
9:00 ET ngày d+1 → lùi 1 ngày lịch.
- Dữ liệu thô: `final/data/raw/effr.csv` (tải bằng `download_raw`), không thiếu giá trị, 0,04–5,41%.
- Đã nằm trong `final/data/processed/gold_daily.csv` (cột `effr`, lùi 1 ngày).
- Tỉ lệ phiên có thay đổi so với phiên trước: 83–91% trong 2003–2008 (EFFR còn dao động hằng ngày quanh mục tiêu),
  giảm dần còn 1–6% từ 2022 (gần như chỉ đổi khi Fed họp). Mức ở dạng thô nên dùng cùng `nominal_2y` (xem đề xuất).

**`gld_tonnes` (thêm 09/11/2026):** dòng tiền đầu tư vào vàng vật chất qua ETF lớn nhất thế giới. Khi nhà đầu tư mua
chứng chỉ quỹ nhiều hơn bán, quỹ phải mua thêm vàng thật → lượng tấn tăng. Đây là kênh **cầu đầu tư** mà các chuỗi giá
không có.
- Nguồn: `https://api.spdrgoldshares.com/api/v1/historical-archive?product=GLD&exchange=NYSE` (Excel, sheet
  "US GLD Historical Archive"; cần `openpyxl`). 5.526 ngày, 18/11/2004 → 06/11/2026, không có khoảng trống > 5 ngày.
- Trước 19/11/2004 (471 phiên) để trống trong dataset (`late_start`), không xoá dòng của chuỗi khác.
- ~60 phiên đầu lượng vàng tăng 8 → 100+ tấn do quỹ được bơm vốn ban đầu, không phải dòng tiền → feature đặt 0.
- Tương quan cùng ngày với lợi suất vàng rất yếu (0,05): dòng tiền ETF chạy **theo sau** giá chứ không cùng ngày, đúng
  như nghiên cứu mô tả. Giá trị của nó là cho biết cầu đầu tư đang mạnh hay yếu theo tuần/tháng.

**`cftc_net` (thêm 09/11/2026):** tâm lý của giới đầu cơ trên sàn vàng COMEX. Dương lớn = đặt cược mạnh vào vàng tăng;
vị thế quá đông thường đi kèm rủi ro đảo chiều khi họ chốt lời.
- Nguồn: `https://www.cftc.gov/files/dea/history/deacot{năm}.zip`. CFTC **chặn User-Agent giả trình duyệt** (403) nhưng
  cho client tự khai tên thật, nên code dùng `DATN-module3-data/1.0`.
- 1.249 tuần, 03/12/2002 → 03/11/2026, giá trị −0,08 → 0,58. Đa số chốt thứ Ba; tuần có lễ chốt thứ Hai; riêng
  14/02/2003 (thứ Sáu) và 03/01/2007 (thứ Tư) lệch lịch — với độ trễ 7 ngày, tuần 02/2003 có thể dùng sớm vài giờ
  (nằm trong đoạn pretrain, ảnh hưởng không đáng kể).
- Độ trễ 7 ngày: công bố thứ Sáu 15:30 ET (sau giờ chốt vàng), tuần có lễ dời sang thứ Hai → chỉ dùng từ thứ Ba tuần
  sau mới luôn an toàn. Đã kiểm tra: mỗi phiên dùng đúng báo cáo chốt ≤ t − 7 ngày.
- Kiểm tra kinh tế: thay đổi vị thế đầu cơ trong tuần tương quan +0,45 với lợi suất vàng cùng tuần (giới đầu cơ
  mua theo đà) — khớp với nghiên cứu.

**`gpr`, `gpr_threat`, `gpr_act`:**
- Nguồn: chỉ số rủi ro địa chính trị của Caldara & Iacoviello (*American Economic Review*, 2022), file
  `https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls` — đúng nguồn `experiments/data_io/download.py` đang tải.
  Đây là kênh thông tin duy nhất trong danh sách được **đọc từ báo chí** (tỉ lệ bài báo nói về chiến tranh, khủng bố,
  căng thẳng), không phải một chuỗi giá.
- `gpr_threat` (đe doạ) và `gpr_act` (hành động) tương quan 0,89 và 0,81 với `gpr`. Theo tác giả, phần đe doạ tác động
  lên giá mạnh hơn vì mang tính báo trước.
- **Mức sửa số liệu đã đo được** (so bản tải giữa 10/2026 với bản tải 09/11/2026, file `E:\KhanhDQ\data_gpr_daily_recent.xls`):
  99,8% số phiên khớp chính xác; 14 phiên lệch, đều năm 2026 — 21/09–02/10/2026 lệch 2–19%, 12–14/10 và 13/04
  lệch 0,2–0,5%. Việc sửa tập trung vào vài tuần gần nhất trước ngày tải; số liệu cũ hơn vài tháng gần như không đổi.
  → Ghi vào phần giới hạn: rủi ro dùng số đã sửa là nhỏ và có giới hạn.
- **Cuối tuần:** file có số liệu cả thứ Bảy, Chủ nhật (ít bài báo nên thấp hơn: trung bình thứ Bảy 86, Chủ nhật 74,
  ngày thường 115–125). `experiments/data_io/align.py` cũ lấy giá trị ngày liền trước, nên phiên thứ Hai chỉ dùng số Chủ nhật. **Đã sửa
  trong `final/`:** phiên thứ Hai (và phiên sau ngày lễ) lấy **max** của các ngày từ sau phiên trước. Sau khi sửa, tỉ số
  GPR / nền 30 phiên của thứ Hai = 1,01, ngang các ngày khác; còn lệch nhẹ theo thứ (thứ Sáu 0,96, thứ Tư 1,05).
- Ngày 09/02/2025 nguồn ghi GPR = 0 (dù có 333 bài báo) — giá trị có thật trong nguồn, cần xử lý khi tính tỉ số.
- File còn có: `N10D` (số bài báo mỗi ngày — độ tin cậy của chỉ số trong ngày) và cột `event` (11 nhãn sự kiện,
  7 nhãn từ 2003) — dùng cho phần giải thích / đánh dấu đồ thị, không làm feature.

## 3. Feature suy ra — 21 feature (18 feature giữ ngày 09/11/2026 + 3 feature dòng tiền / vị thế thêm cùng ngày)

Nguyên tắc: mọi feature **không thứ nguyên** (log return, hiệu, tỉ số); không dùng mức thô của chuỗi có xu hướng
(dầu, S&P 500); các chuỗi ngoài giá vàng đã lùi 1 ngày nên "1 ngày" là thay đổi t−2 → t−1; cửa sổ thống nhất 1 và 5 ngày.

| # | Feature | Công thức | Từ chuỗi | Ý nghĩa thực tế |
|---|---|---|---|---|
| 1 | `ret_1` | ln(P_t / P_{t−1}) | `gold_price` | Hôm nay vàng tăng hay giảm |
| 2 | `mom_2` | r_t + r_{t−1} | `gold_price` | Đà 2 ngày |
| 3 | `mom_5` | r_t + … + r_{t−4} | `gold_price` | Đà 1 tuần |
| 4 | `vol_20` | Độ lệch chuẩn 20 lợi suất gần nhất | `gold_price` | Thị trường vàng sóng gió hay yên ả; pipeline vốn đã tính để chia nhãn |
| 5 | `silver_ret_5` | ln(S_{t−1} / S_{t−6}) | `silver` | Cả nhóm kim loại quý đang lên hay xuống |
| 6 | `gold_silver_ratio_chg_5` | ln(G/S)_{t−1} − ln(G/S)_{t−6} | `gold_price`, `silver` | Vàng mạnh **riêng** (trú ẩn) hay chỉ tăng theo nhóm kim loại. Dùng giá vàng t−1 cho cùng thời điểm với bạc |
| 7 | `real_yield_diff_1` | RY_{t−1} − RY_{t−2} | `real_yield` | Cú sốc chi phí cơ hội trong ngày |
| 8 | `real_yield_diff_5` | RY_{t−1} − RY_{t−6} | `real_yield` | Xu hướng chi phí cơ hội trong tuần |
| 9 | `y2_diff_5` | 2Y_{t−1} − 2Y_{t−6} | `nominal_2y` | Thị trường đổi kỳ vọng về Fed trong tuần |
| 10 | `fed_expect_spread` | 2Y_{t−1} − EFFR_{t−1} | `nominal_2y`, `effr` | Kỳ vọng lãi suất từ dữ liệu miễn phí: dương = chờ Fed tăng, âm = chờ cắt. Chuỗi bị chặn biên nên dùng mức |
| 11 | `fed_expect_spread_diff_5` | Thay đổi 5 ngày của #10 | `nominal_2y`, `effr` | Kỳ vọng nghiêng về tăng/cắt nhanh đến đâu |
| 12 | `dxy_ret_1` | ln(DXY_{t−1} / DXY_{t−2}) | `dxy` | Cú sốc USD trong ngày |
| 13 | `dxy_ret_5` | ln(DXY_{t−1} / DXY_{t−6}) | `dxy` | Xu hướng USD trong tuần |
| 14 | `breakeven_diff_5` | BE_{t−1} − BE_{t−6} | `breakeven` | Kỳ vọng lạm phát tăng hay giảm (kênh "vàng chống lạm phát") |
| 15 | `oil_ret_5` | ln(Oil_{t−1} / Oil_{t−6}); 0 nếu giá ≤ 0 | `oil` | Áp lực lạm phát từ năng lượng |
| 16 | `sp500_ret_5` | ln(SPX_{t−1} / SPX_{t−6}) | `sp500` | Khẩu vị rủi ro: chứng khoán giảm mạnh → nhu cầu trú ẩn tăng |
| 17 | `gpr_ratio_30` | GPR_t / trung bình GPR của 30 phiên **trước** t (không gồm t) | `gpr` | Rủi ro địa chính trị **bất thường** so với mức nền gần đây. Phiên thứ Hai lấy max của thứ Sáu–thứ Bảy–Chủ nhật. Dùng tỉ số thay log vì có ngày GPR = 0 |
| 18 | `gpr_threat_minus_act` | threat_t / nền 30 phiên của threat − act_t / nền 30 phiên của act | `gpr_threat`, `gpr_act` | Căng thẳng đang leo thang (đe doạ > hành động) hay sự kiện đã xảy ra |
| 19 | `gld_flow_5` | ln(T_{t−1} / T_{t−6}), T = tấn vàng GLD nắm giữ; **0** trước khi quỹ có (trước 19/11/2004) và 60 phiên đầu (giai đoạn bơm vốn) | `gld_tonnes` | Dòng tiền đầu tư vào vàng vật chất trong tuần: cầu đầu tư đang vào hay rút |
| 20 | `cftc_net` | (đầu cơ long − short) / open interest, báo cáo gần nhất đã công bố (trễ 7 ngày) | `cftc_net` | Giới đầu cơ đang đặt cược vàng tăng đến đâu; vị thế quá đông → dễ đảo chiều. Chuỗi bị chặn [−1, 1] nên dùng mức |
| 21 | `cftc_net_chg_4w` | `cftc_net` − `cftc_net` 20 phiên trước (≈ 4 báo cáo tuần) | `cftc_net` | Giới đầu cơ đang tăng hay giảm cược trong tháng |

Concept dự kiến cho XAI: Market Momentum (1–4), kim loại / trú ẩn (5–6), Real Yield Pressure (7–8),
Monetary Policy (9–11), USD (12–13), Inflation Pressure (14–15), Risk Sentiment (16), Geopolitical (17–18),
Investment Demand (19), Speculative Positioning (20–21).
Mapping nằm trong `final/config/concepts.yaml` (cùng dạng module-2, thêm `expected_sign` = chiều tác động kỳ vọng theo
lý thuyết: +1 tốt cho vàng, −1 xấu, 0 chưa rõ). Code chỉ xuất feature có tên trong file này, theo đúng thứ tự.

Đã rà và **chấp nhận giữ nguyên** hai chỗ chồng lấn (đo trên dữ liệu 2003–2026):
- `y2_diff_5` ~ `fed_expect_spread_diff_5` tương quan 0,69 (EFFR ít đổi nên hai feature chỉ khác nhau vào tuần Fed đổi lãi suất).
- `ret_1` ~ `mom_2` 0,70; `mom_2` ~ `mom_5` 0,63 (cửa sổ lồng nhau). Các cặp 1 ngày / 5 ngày của lãi suất thực và DXY ~0,45.
- Hệ quả: trọng số của các cặp này kém ổn định hơn và phần đóng góp XAI bị chia giữa hai feature — cần nhớ khi đọc kết quả.
- 3 feature mới **không trùng** với feature cũ (tương quan với mom_5, lợi suất vàng 20 ngày, lãi suất thực, DXY, vol_20
  đều ≤ 0,37; mạnh nhất là `gld_flow_5` ~ lợi suất vàng 20 ngày 0,37 vì dòng tiền ETF chạy theo giá). `cftc_net` ~
  `cftc_net_chg_4w` 0,34.

Kỳ vọng: vòng 30 (M2 + 15 yếu tố kinh tế) MAE tệ hơn 0,64%, nên bộ này nhiều khả năng **không** vượt core 8 về độ chính xác.
Giá trị chính là cho luận điểm online vs offline: quan hệ vàng – yếu tố vĩ mô trôi theo thời gian (tương quan cùng ngày
vàng ~ thay đổi lãi suất thực: −0,01 năm 2007, −0,54 năm 2019, −0,03 năm 2025).

## 4. Việc tiếp theo
- [x] ~~Hỏi và bổ sung thêm feature khác~~ — đã chốt 21 feature ngày 09/11/2026, không thêm nữa.
- [x] Chốt cách biến đổi cho từng chuỗi — bộ 21 feature ở mục 3 (18 + `gld_flow_5`, `cftc_net`, `cftc_net_chg_4w`).
- [x] Chốt bộ feature **trước** khi xem kết quả trên đoạn đánh giá 2009+ (quy tắc L10) — 09/11/2026, có test canh giữ.
- [x] Chốt dữ liệu đến phiên 06/11/2026 — snapshot có SHA-256 (mục 6).
- [x] Đưa `effr` vào pipeline dựng dataset — `final/data_pipeline/`.
- [x] Cập nhật GPR lên bản mới nhất (đến 02/11/2026) và gộp cuối tuần bằng max cho phiên thứ Hai.
- [x] Viết code tính 21 feature của mục 3 → `final/features/build_features.py`, `final/data/processed/features_daily.csv`.
- [ ] Đưa `features_daily.csv` vào vòng lặp học online / offline (M2, STATIC, B2...) và so với core 8.

## 5. Code dữ liệu trong `final/`

Chạy từ thư mục `ocl-xai/` (cần `pandas`, `pyyaml`, `xlrd` để đọc file GPR `.xls`, `openpyxl` để đọc file GLD):

```bash
python -m final.data_pipeline.download_raw            # thêm --refresh để tải lại tất cả
python -m final.data_pipeline.build_processed
```

| File | Vai trò |
|---|---|
| `final/config/data.yaml` | 14 chuỗi, nguồn, độ trễ công bố, phiên bỏ (`drop_sessions`), cách gộp GPR (`gpr_agg: max`) |
| `final/data_pipeline/sources.py` | Hàm tải từng nguồn: Yahoo chart API, FRED (dự phòng U.S. Treasury), NY Fed EFFR, GPR |
| `final/data_pipeline/download_raw.py` | Tải thô → `final/data/raw/<tên>.csv` + `_manifest.json` (nguồn thực tế, số dòng, ngày tải). Không vào git |
| `final/data_pipeline/build_processed.py` | Căn lịch phiên vàng, lùi theo độ trễ, chỉ forward fill → `final/data/processed/gold_daily.csv` (vào git) |
| `final/data_pipeline/update_daily.py` | Cập nhật hằng ngày: tải lại 10 ngày gần nhất của mỗi chuỗi (bắt các số sửa muộn), ghi đè, rồi dựng lại file processed. GPR tải lại cả file và in số giá trị quá khứ bị tác giả sửa. Nguồn nào lỗi thì giữ file cũ, mã thoát 1 |
| `final/data_pipeline/run_daily_update.bat` | Gọi `update_daily`, ghi log vào `final/logs/update.log` (không vào git) — dùng cho Task Scheduler |
| `final/data_pipeline/snapshot.py` | Chốt dữ liệu: `python -m final.data_pipeline.snapshot <ngày phiên cuối>` sao chép dữ liệu hiện có (không tải thêm) vào `final/data/snapshot_<ngày>/` kèm SHA-256; `load_snapshot()` để thí nghiệm đọc (mục 6) |
| `final/config/concepts.yaml` | 21 feature → 10 concept cho XAI; cũng là danh sách feature chính thức (tên, thứ tự) |
| `final/features/build_features.py` | Công thức 21 feature + `target_return` = ln(P_{t+1}/P_t) → `final/data/processed/features_daily.csv` (vào git) |
| `final/tests/test_features.py` | Test: concepts.yaml khớp công thức; **chống rò rỉ** (cắt dữ liệu ở 5 mốc, feature ở mọi dòng trước mốc không đổi); nhãn đúng phiên kế tiếp; GLD = 0 trước khi có; dầu âm không ra inf |

Kết quả lần chạy 09/11/2026: **5.987 phiên × 14 cột, 03/01/2003 → 06/11/2026** (12 cột ban đầu + `gld_tonnes`,
`cftc_net` thêm cùng ngày; 12 cột cũ không đổi). `gld_tonnes` trống trước 19/11/2004; mọi cột khác không trống.
- FRED vẫn từ chối kết nối, nên `real_yield`, `nominal_2y`, `breakeven` lấy từ **U.S. Treasury** (nơi gốc mà FRED chép
  lại; `breakeven` = 10Y danh nghĩa − 10Y thực, đúng cách FRED tính T10YIE). Đối chiếu với dataset cũ (lấy từ FRED):
  **trùng 100%** trên 5.971 phiên chung. Silver, DXY, dầu, S&P 500 cũng trùng 100%.
- Giá vàng trùng 100%, trừ phiên 15/10/2026 (lệch 20 USD): dataset cũ lấy nhầm giá đang giao dịch của phiên chưa chốt.
  Code mới bỏ phiên của ngày hiện tại trên sàn.
- GPR: ~81% phiên trùng bản cũ; phần khác là các phiên thứ Hai / sau ngày lễ (nay lấy max từ thứ Sáu đến Chủ nhật,
  trung bình GPR phiên thứ Hai tăng từ 74 lên 121) và phần sửa số liệu của nguồn.
- GPR mới có đến 02/11/2026, nên 3 phiên cuối (04–06/11) dùng lại giá trị cũ; script in cảnh báo.
- Dầu giữ nguyên giá âm −37,63 (phiên 21/04/2020 sau khi lùi 1 ngày); feature `oil_ret_5` tự xử lý.

### Cập nhật hằng ngày

Đăng ký với Windows Task Scheduler (lệnh `schtasks` dưới đây hoặc `Register-ScheduledTask`; chạy 07:00 giờ Việt Nam, khi ngày giao dịch Mỹ hôm trước đã chốt đủ: vàng chốt
13:30 ET, đường lợi suất Treasury ra cuối chiều ET; EFFR ra 9:00 ET hôm sau đã có độ trễ 1 ngày lo):

```bash
schtasks /Create /TN "DATN ocl-xai daily data" /TR "\"E:\KhanhDQ\DATN\ocl-xai\final\data_pipeline\run_daily_update.bat\"" /SC DAILY /ST 07:00
```

- **Đã đăng ký ngày 09/11/2026** trên máy KhanhDQ: task `DATN ocl-xai daily data`, 07:00 hằng ngày, có
  `StartWhenAvailable` (máy tắt lúc 07:00 thì chạy khi mở máy), giới hạn 30 phút. Chạy thử qua Task Scheduler: mã 0.
- Nếu bỏ lỡ vài ngày, lần chạy sau tự bù (tải lại từ ngày cuối đã lưu trừ 10 ngày).
- Gỡ: `schtasks /Delete /TN "DATN ocl-xai daily data" /F`.
- Cần `pip install xlrd` trong môi trường Python mà Task Scheduler gọi, nếu không bước GPR sẽ lỗi (các chuỗi khác vẫn cập nhật).
- Giá trị được làm tròn 6 chữ số thập phân (Yahoo trả số float32), nên chạy lại không đổi file nếu không có số liệu mới.
- Đã thử: cắt 5 phiên cuối của 4 file thô rồi chạy → kéo bù đủ, dataset trùng bản trước (lệch ≤ 5e-7 do làm tròn).

### Bảng feature (`features_daily.csv`)

Chạy: `python -m final.features.build_features` (update hằng ngày tự gọi), test: `python -m pytest final/tests -q`.

- **5.957 phiên × 21 feature + `target_return`, 18/02/2003 → 06/11/2026.** Bỏ 30 phiên khởi động đầu 2003 (cửa sổ dài
  nhất là mức nền GPR 30 phiên). Phiên cuối có `target_return` trống vì phiên kế tiếp chưa chốt — giữ lại vì đó là
  đầu vào cho dự báo mới nhất.
- Không còn ô trống hay giá trị vô hạn sau khởi động. 8/8 test đạt; đã thử cố ý cho một feature nhìn trước 1 phiên →
  test chống rò rỉ bắt được.
- Các giá trị cực trị đều là sự kiện có thật: `fed_expect_spread_diff_5` lớn nhất 15/10/2008 (EFFR dao động 0,8–3% trong
  tuần khủng hoảng — năm 2008 chiếm 39/85 phiên có |thay đổi| > 0,5 điểm %), `gld_flow_5` lớn nhất 24/09/2008 (dòng tiền
  trú ẩn sau Lehman), `gpr_threat_minus_act` nhỏ nhất 11/07/2005 (đánh bom London — "hành động") và lớn nhất 08/01/2020
  (căng thẳng Mỹ – Iran — "đe doạ"), `oil_ret_5` ±0,69 quanh phiên dầu âm 04–05/2020.
- Feature **chưa chuẩn hoá** (giữ đơn vị gốc để đọc được). Chuẩn hoá trượt nhân quả là việc của vòng lặp học online,
  như ocl-xai đang làm.

## 6. Dữ liệu chốt cho luận văn (snapshot 2026-11-06)

**Chốt ngày 09/11/2026, đúng dữ liệu đang có lúc đó (không tải thêm): phiên cuối 06/11/2026.**

| Thành phần | Nội dung |
|---|---|
| `final/data/snapshot_2026-11-06/gold_daily.csv` | 5.987 phiên × 14 cột (03/01/2003 → 06/11/2026) — vào git |
| `final/data/snapshot_2026-11-06/features_daily.csv` | 5.957 phiên × 21 feature + `target_return` (18/02/2003 → 06/11/2026) — vào git |
| `final/data/snapshot_2026-11-06/snapshot.json` | Ngày chốt, phiên đầu/cuối, danh sách 21 feature, SHA-256 từng file, nguồn và ngày tải của từng chuỗi thô |
| `final/data/snapshot_2026-11-06/raw/` | Bản sao file thô — chỉ để trên máy (không vào git). Đã xoá 08/12/2026 (không code nào đọc) |

- Thí nghiệm **phải** đọc qua `final.data_pipeline.snapshot.load_snapshot()`: hàm kiểm tra SHA-256, file bị sửa dù một
  byte sẽ báo lỗi. Snapshot đang dùng khai báo ở `data.snapshot` trong `final/config/data.yaml`.
- Dữ liệu "sống" trong `final/data/processed/` **vẫn cập nhật mỗi sáng** (Task Scheduler) cho dự báo thực tế; snapshot thì
  không đổi. Script snapshot không cho ghi đè: muốn chốt lại phải tạo tag mới và ghi lý do.
- Test canh giữ (`final/tests/test_features.py`): `concepts.yaml` phải trùng đúng 21 feature của snapshot; tính lại feature
  từ `gold_daily.csv` của snapshot phải ra đúng `features_daily.csv` của snapshot (công thức không bị đổi lén).
- Trong snapshot, GPR mới có đến 02/11/2026 nên 3 phiên cuối (04–06/11) dùng lại giá trị cũ.

## 7. Đánh giá dữ liệu và giới hạn (cho phần giới hạn của luận văn)

**Quyết định thiết kế (KhanhDQ, 09/11/2026): mọi chuỗi ngoài giá vàng đều trễ 1 ngày** (CFTC 7 ngày theo lịch công
bố). Lý do: dự báo giá phiên mai được đưa ra ngay sau phiên hôm nay chốt, nên chỉ dùng thông tin chắc chắn đã có từ hôm
trước; một quy tắc chung cho mọi chuỗi dễ giải thích và kiểm tra. Đánh đổi chấp nhận: bạc chốt 13:25 ET (trước vàng 5
phút) nên về lý thuyết dùng được cùng ngày; lùi 1 ngày chỉ bỏ bớt chút thông tin, không gây rò rỉ.

Kết luận: **đủ tốt cho câu hỏi online vs offline** (không rò rỉ, có drift thật và đo được, dài 24 năm qua nhiều chế
độ thị trường; mọi điểm yếu ảnh hưởng như nhau tới mô hình online và offline), **không đủ để kỳ vọng dự báo giá vàng
tốt** (lợi suất ngày gần như ngẫu nhiên — đó là bản chất bài toán, không phải lỗi dữ liệu).

Đã kiểm tra:
- **Không rò rỉ:** quan hệ cùng ngày với vàng hiện ở dòng kế tiếp chứ không ở cùng dòng (bạc −0,01 → +0,78; DXY
  −0,05 → −0,40; lợi suất thực −0,08 → −0,20); test cắt dữ liệu ở 5 mốc cho feature.
- **Giá vàng:** so với quỹ GLD, tương quan lợi suất ngày 0,89, theo 2 ngày 0,94; 12 phiên biến động mạnh nhất đều là
  sự kiện thật, không thấy bước nhảy giả do chuyển kỳ hạn hợp đồng.
- **Lợi suất từ Treasury trùng 100%** với số FRED của dataset cũ.

Giới hạn cần ghi:
1. **Giá từ Yahoo** (vàng, bạc, dầu, DXY, S&P 500): miễn phí nhưng không phải nguồn chính thức (CME / LBMA tốn phí
   hoặc chặn truy cập tự động); không cam kết giữ nguyên lịch sử.
2. **Giờ chốt giá:** vàng COMEX chốt 13:30 ET, trước giờ Fed công bố (14:00 ET) → tin FOMC phản ánh vào lợi suất **ngày
   kế tiếp** (vd 18/03/2009: vàng −3,1%, GLD +3,3%; hôm sau vàng +7,5%). Khi giải thích theo sự kiện phải gán FOMC vào
   ngày sau. Đây cũng là lý do giữ độ trễ 1 ngày cho các chuỗi khác: dùng giá đóng cửa 16:00 cùng ngày sẽ "đoán" một
   phần đã xảy ra.
3. **GPR bị tác giả sửa lùi** (không phải dữ liệu tại thời điểm; mức sửa đã đo ở mục 2) và **công bố theo đợt, chậm
   khoảng 1 tuần** (ngày 09/11/2026 file mới có số đến 02/11). Dataset dùng độ trễ 1 ngày như mọi chuỗi khác, với lý lẽ
   chỉ số được tính từ báo của ngày t−1 vốn đã công khai. Hệ quả: backtest thấy GPR "tươi" hơn mức thực tế có được
   (hơi lạc quan cho 2 feature GPR); khi chạy dự báo thật, GPR luôn là số cũ ~1 tuần. Không làm lệch so sánh online vs
   offline vì hai bên dùng cùng feature. Nếu cần: phép thử độ nhạy với độ trễ GPR 7 ngày (phân tích phụ, không đổi bộ
   feature).
4. **Kỳ vọng lãi suất gần như đứng yên ở giai đoạn lãi suất 0%:** độ lệch chuẩn thay đổi 5 ngày của (2Y − EFFR) là 0,23
   (2003–08), 0,07 (2009–15), 0,04 (2020–21), 0,19 (2022–26). Với luận điểm online vs offline đây là bằng chứng drift:
   mô hình offline học trên 2003–08 gặp thang đo nhỏ hơn 3–6 lần ở đoạn đánh giá.
5. **Không có cầu của ngân hàng trung ương theo ngày** (động lực lớn nhất 2022–2026; chỉ có số liệu quý, không miễn phí
   theo ngày). Chỉ có tần suất ngày, ~6.000 mẫu (pretrain ~1.500).
6. **GC=F nối hợp đồng không điều chỉnh** (đã phát hiện ở kiểm toán dữ liệu ocl-xai, commit `ff1f3c5`; kiểm lại trên
   snapshot): ở ~3 phiên đầu các tháng giao hàng (2, 4, 6, 8, 10, 12), Yahoo chuyển sang hợp đồng kỳ hạn sau mà không
   điều chỉnh giá. So với GLD: 2005–2021 không đáng kể; **từ 2022 (lãi suất cao, chênh lệch kỳ hạn lớn) các phiên này
   cộng thêm +1,8% (2022), +4,0% (2023), +5,6% (2024), +3,8% (2025), +2,7% (2026)/năm** lợi suất không ai kiếm được (bình
   quân +0,2%/phiên roll so với −0,01% phiên thường). Ảnh hưởng cả `target_return` lẫn feature đà giá; như nhau cho mô
   hình online và offline. Có thể kiểm tra độ vững bằng cách chấm điểm lại sau khi loại các phiên roll. Sửa tận gốc
   cần giá từng hợp đồng hoặc giá giao ngay LBMA (đều không miễn phí).
7. **Lỗi nhỏ để nguyên:**
   - Phiên 24/11/2006 (thứ Sáu sau Lễ Tạ ơn, nửa ngày): Yahoo lặp giá cũ (vàng không đổi, GLD +1,6%). Để nguyên vì
     ảnh hưởng không đáng kể: chỉ làm lợi suất của phiên đó = 0 và dồn vào phiên 27/11, 1/5.957 dòng, nằm trong đoạn
     pretrain.
   - Thiếu vài phiên nửa ngày những năm đầu trong dữ liệu Yahoo (thứ Sáu sau Lễ Tạ ơn 2003–05, 26/12/2003, 02/01/2004,
     03/07/2006).
   - CFTC tuần 14/02/2003 chốt lệch lịch (thứ Sáu), với độ trễ 7 ngày có thể dùng sớm vài giờ — trong đoạn pretrain.

Đặc điểm cần nhớ khi mô hình hoá: biến động vàng 10% (2017) đến 30% (2008) và 29% (2026); lợi suất có đuôi dày
(kurtosis 6,0, lệch âm −0,49) → MAE hợp hơn MSE; quan hệ vàng – lợi suất thực trôi từ −0,01 (2007) lên −0,54 (2019) rồi
về −0,03 (2025).
