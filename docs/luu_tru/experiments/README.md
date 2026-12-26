# Module 3 — Online + Continual Learning (code cũ, lưu tham khảo)

> **Đây là code cũ của module-3 (vòng 1–38), đã gom vào `module-3/experiments/` ngày 09/11/2026 để tham khảo.**
> Code cuối cùng nằm ở [`../final/`](../../../ocl-xai/final) — xem [`../README.md`](../../ocl-xai/README.md).
> Mọi lệnh và đường dẫn bên dưới tính từ thư mục **`module-3/experiments/`** (cấu trúc bên trong giữ nguyên nên
> vẫn chạy được: `cd module-3/experiments` rồi chạy như cũ). Thư mục `experiments/` bên trong là 68 script thí nghiệm.

Phần Member 3 của đề tài: learner online, phát hiện drift, và so sánh online learning với retrain định kỳ trên dữ liệu giá vàng theo ngày.

Đặc tả gốc: [`docs/Report - KhanhDQ/README.md`](../../ocl-xai/dac_ta_online_continual.md) (bản chốt 2026-10-16).
Mọi quyết định trong tài liệu đó đã được chốt; code ở đây bám theo nó, và các hằng số nằm trong [`config/online_config.yaml`](../../../ocl-xai/experiments/config/online_config.yaml) chứ không hardcode.

8 feature chốt của mô hình log return (công thức, nguồn, độ trễ, cách sinh, thống kê, ablation): [`feature.md`](feature.md).

---

## Chạy

```bash
pip install -r requirements.txt     # CẦN JDK 11+ và JAVA_HOME cho CapyMOA
python build_dataset.py             # tải + căn dữ liệu, chạy một lần
python experiments/run_experiment.py                  # nhiệm vụ chính: log-return, h=1
python experiments/run_experiment.py --task volatility  # nhiệm vụ phụ: biến động
python -m pytest tests/ -q          # 13 test chống rò rỉ
```

Tinh chỉnh tham số (chỉ chạy trên cửa sổ pretrain, không bao giờ chạm đoạn đánh giá):

```bash
python experiments/tune_pretrain.py --learner passive_aggressive
python experiments/tune_pretrain.py --task volatility --learner sgd --features full
```

---

## Kết quả hiện tại

Dữ liệu **5.975 phiên, 2003-01-03 → 2026-10-15**, 9 chuỗi. Đoạn đánh giá 2009 → nay, **4.473 phiên**.

### Bảng 1 — cả hai nhiệm vụ

| Cấu hình | Return h=1 | Biến động h=5 | Lần chạm mẫu |
|---|---|---|---|
| B1 persistence | 1,0000 | 1,0000 | 0 |
| B2 retrain quý, cửa sổ 2 năm | 1,0050 | 1,4232 | 10× |
| B2 retrain quý, cửa sổ 8 năm | 1,0014 | 0,9315 | ~42× |
| M1a online + burn-in | 0,9977 | 0,9332 | 1,3× |
| M1b online, khởi động trắng | 0,9977 | 0,9426 | 1,0× |
| **M2 pretrain + online** | **0,9975** | **0,9284** | **1,0×** |
| M3 continual learning | 0,9977 | 0,9367 | 1,0× |
| POOL 3 chuyên gia | 0,9978 | 0,9425 | 4,0× |

> **Cập nhật 20/10 — tinh chỉnh đồng thời (vòng 19):** Polyak 0,95 → 0,98 và α hiệu chuẩn 0,995 → 0,99 (chọn bền trên pretrain, đánh giá một lần) đưa M2 biến động từ **0,9284 → 0,9233** (p=0,0165; so với trung bình lịch sử B0: 0,9525). Giữ được trên bạc, không giữ trên bạch kim/palladium — đây là tinh chỉnh cho vàng. Bảng trên là cấu hình đăng ký ban đầu.

**M2 là phương án tốt nhất** trên cả hai nhiệm vụ, đồng thời rẻ nhất, và đạt năng lực nhanh nhất (2 phiên so với M1a 4, M1b 46).

Nhưng M2 và M1a **thực chất hoà** (DM p = 0,787 và 0,171), và trên nhiệm vụ return **không cấu hình nào thắng baseline có ý nghĩa** (KTC của M2 là [0,9940 – 1,0012], DM p = 0,198). Thắng lợi chắc chắn duy nhất là nhiệm vụ biến động: M2 0,9284, KTC [0,9026 – 0,9559], p < 0,0001.

> **Cập nhật 20/10 — benchmark HAR (vòng 20).** HAR-RV (Corsi 2009) fit OLS lại mỗi ngày trên toàn bộ lịch sử, cùng nhãn, đạt 0,931 so với B1; M2 (đã tinh chỉnh, 0,923) hơn HAR 0,9%, DM p = 0,30 — **ngang nhau**. Kỹ năng biến động là hiệu ứng HAR, không phải từ feature thêm hay học online. Chi tiết: [`EXPERIMENTS.md`](EXPERIMENTS.md).

> **Cập nhật 20/10 — dữ liệu của văn liệu (vòng 21).** Trên biến động 5 phút của Risk Lab (nguồn của Gupta & Pierdzioch 2022): HAR thắng random walk 17–29%; GPR không tái lập (Gkillas 2020); BEX tái lập một phần (Demirer 2019, +1,4% ở h=1). Công thức M2 **thua HAR ~6%** ở h=1 và 5 — hậu kiểm cho thấy do **chuẩn hoá nhân quả** (thống kê trôi), không do học online: RLS online trùng HAR đến 0,00%.

> **Vòng 22–23.** Sửa chuẩn hoá (đóng băng / RLS) trên nhãn log tỉ số của dự án: **không cải thiện**, giữ nguyên cấu hình. Tái lập VRP dự báo lợi suất vàng (Nguyen et al. 2019, JIMF) bằng GVZ: R²oos âm ở mọi kỳ hạn 2014–2026 — **không tái lập**.

> **Vòng 24 — M2 đầy đủ trên RV 5 phút.** M2 + 3 input RV Risk Lab hơn HAR ~3% ở h=5 (chưa có ý nghĩa), ngang RLS-32; RLS-32 thắng HAR có ý nghĩa ở h=1. M2 với 29 input từ lợi suất ngày kém HAR 7%.

> **Vòng 34 — mô hình module-2 so với mô hình hiện tại** (trên chính dữ liệu module-1 mà module-2 dùng, dựng lại đúng công thức). Cả 6 mô hình module-2 (LR, RF, GB, AdaBoost, XGBoost, LightGBM) kém trung bình lịch sử và kém M2 hiện tại 2,3–21,7% MAE (p ≤ 0,002). Nguyên nhân: feature dạng mức, mô hình quá phức tạp so với ~1.800 mẫu, và học nhiễu (4/6 mô hình tốt hơn khi học nhãn bị xáo trộn). `experiments/module2_vs_current.py`.

> **Vòng 32 — dự báo hướng có chọn lọc (log return ngày).** Chỉ dự báo vào ngày tín hiệu mạnh nhất (ngưỡng = phân vị của các ngày trước, nhân quả); cấu hình chọn trên vàng 2010–2017. Kiểm một lần: vàng 2018–2026 **DA 60,3% trên 13,6% số ngày** (mốc đa số 53,8%, p=0,013), bạc 59,1% (p=0,0009); gộp 10 tài sản 51,3% (p=0,49) → theo đăng ký **không đạt**: hiệu ứng chỉ thấy ở kim loại quý. `experiments/selective_direction.py`.

> **Vòng 31 — random forest (ARF-Reg) làm learner online và continual** (như M2: pretrain 2003–2008, online từ 2009). Biến động: hơn trung bình lịch sử 5,4% (R² 9%) nhưng kém HAR+GVZ tuyến tính 0,8–2,1% tuỳ seed. Log return: kém cả trung bình lịch sử và M2 (p≤0,01). Continual learner với ARF (`ContinualLearner(candidate_builder=...)`): drift đầu tiên 17/10/2011; cửa kiểm loại phần lớn ứng viên, các lần promote đều làm tệ hơn. `experiments/rf_online_continual.py`.

> **Vòng 29–30 — log return ngày.** Chọn một mô hình trên 10 tài sản chưa dùng (đăng ký trước): **M2** (DA hơn trung bình lịch sử ~1 điểm, MAE/RMSE kém 0,2–0,4%). Cho M2 thấy 15 yếu tố kinh tế, gồm 4 nguồn mới (dòng vàng ETF GLD, định vị đầu cơ CFTC, EPU, lãi suất Fed funds — `data_io/drivers.py`): MAE **kém** trung bình lịch sử 0,64% (p=0,001); ablation không có feature nào có ích. Lý do (`experiments/driver_timing.py`): các yếu tố giải thích vàng **cùng ngày** (R² 16%), sang ngày hôm sau gần như hết (R² 0,2%).

> **Vòng 28 — mô hình biến động CHỐT: HAR + GVZ học online (RLS).** Xác nhận đăng ký trước trên bạc (VXSLV) và dầu (OVX): biến động kỳ vọng giúp ở cả hai tài sản, và HAR+IV thắng M2+IV trên MSE ở cả hai. Bảng chốt 2009–2026: **0,8978 vs B1 [0,864; 0,927], 0,9260 vs B0, R² 15,0%** (M2+GVZ: 0,9105, R² 10,4%). `learners/har_online.py`. Trên thước đo bền với proxy nhiễu (Patton 2011, thang phương sai): **MSE 0,712 lần, QLIKE 0,831 lần B1** (p < 0,0001).

> **Vòng 27 — GVZ (ĐỔI CẤU HÌNH).** Thêm biến động kỳ vọng từ quyền chọn vàng (CBOE GVZ) vào nhiệm vụ biến động: M2 **0,9233 → 0,9105** vs B1, **0,9391** vs B0, R² 10,4% (đăng ký trước, p=0,0002). HAR+GVZ (OLS) còn tốt hơn: 0,892 vs B1 trên 2011–2026.

> **Vòng 25 — đối đầu Gupta & Pierdzioch (2022), bài dùng đúng Risk Lab.** Trên nhãn và loss của bài (2009–2019): RLS-32 hơn HAR cửa sổ trượt 250 ngày của bài 15,5% ở h=5 (p≈0,02–0,03), M2-32 hơn 13,6% (p≈0,06). Phần lớn lợi thế là do cửa sổ mở rộng — HAR mở rộng đơn thuần đã hơn bài 14%.

> **Cập nhật 20/10 — mọi "kỹ năng" return là drift.** Baseline B1 (`ŷ = 0`) giả định tài sản không có xu hướng, trong khi vàng tăng $1.200 → $4.190 trong 2017–2026. Thêm baseline **B0 = trung bình lịch sử nhân quả** — cái Welch & Goyal (2008) và Campbell & Thompson (2008) thực sự dùng — thì trên 3 tài sản × 4 thiết kế × 2 mô hình: **12/24 thắng B1 có ý nghĩa, 0/24 thắng B0**. Ô tốt nhất (vàng h=5, M1a) hơn B1 0,0131 điểm % nhưng hơn B0 chỉ 0,0013 (p=0,81): ~90% là drift. Sáu vòng đăng ký trước sau đó (combination forecast của Rapach–Strauss–Zhou, momentum dài của Moskowitz–Ooi–Pedersen, nhãn không gối nhau, cổng biến động, xác nhận trên bạch kim/palladium/đồng) đều **không thắng được B0**. Power tính trước cho thấy hiệu ứng cỡ R²oos 0,4% nằm ở trần phát hiện của 18 năm dữ liệu ngày. Chi tiết: [`EXPERIMENTS.md`](EXPERIMENTS.md).

### ⚠️ Sửa lại H2 — phát hiện từ quét độ dài cửa sổ

Cửa sổ retrain của B2 cực nhạy: trên nhiệm vụ biến động, 1 năm cho 1,7364 còn 8 năm cho 0,9412. Chạy lại toàn bộ với cửa sổ 8 năm:

| | B2 (2 năm, đã đăng ký trước) | B2 (8 năm) | M1a | DM p |
|---|---|---|---|---|
| Return | 1,0050 | 1,0014 | 0,9977 | **0,0008** ✅ H2 giữ |
| Biến động | 1,4232 | **0,9315** | 0,9332 | **0,8592** ❌ H2 đổ |

Kết luận "online thắng retrain định kỳ có ý nghĩa thống kê" trên nhiệm vụ biến động **là sản phẩm của việc B2 bị cho cửa sổ quá ngắn**. Báo cáo phải trình cả hai cấu hình: 504 phiên là giá trị đã đăng ký trước (bảng chính), 2016 phiên là phân tích độ nhạy. Đổi mặc định sang 2016 sau khi đã xem kết quả chính là chọn hậu nghiệm — đúng cái quy tắc L10 cấm.

Kết luận đúng, theo kịch bản spec đã chuẩn bị cho trường hợp H2 trượt:

> *Online learning cho độ chính xác tương đương retrain định kỳ trên nhiệm vụ biến động và tốt hơn có ý nghĩa trên nhiệm vụ return, với chi phí tính toán thấp hơn ~40 lần và không cần lưu trữ dữ liệu lịch sử.*

**Cập nhật 20/10 (vòng 10–11, đăng ký trước):** quét B2 theo cửa sổ {504, 2016, mở rộng} × tần suất retrain {21, 63, 252} — **không cấu hình nào chính xác hơn M2 có ý nghĩa** (Romano–Wolf, p_fwer ≥ 0,63). Cấu hình batch rẻ nhất mà ngang ngửa (cửa sổ mở rộng, retrain hằng năm: 0,9216 vs M2 0,9284, p=0,295) đắt gấp **13 lần** M1a, độ trễ xấu nhất gấp **130 lần**, và phải lưu toàn bộ lịch sử. Đồ thị: `results/figures/G3_cost_frontier_volatility.png`. Phát biểu H2 chính xác:

> *Online đạt độ chính xác ngang retrain theo lô trên **toàn bộ lịch sử** (không khác biệt có ý nghĩa) với chi phí nhỏ hơn 1–2 bậc và không lưu dữ liệu; và thắng áp đảo retrain **cửa sổ trượt**, vốn quên.*

### Cập nhật 20/10 — vai trò thật của học online (vòng 14–17)

| Vòng | Kết quả |
|---|---|
| 15 | Hiệu ứng mùa thu của vàng (Baur 2013, *RIBAF*) **đảo ngược** ngoài mẫu: tháng 9+11 từ +4,40%/tháng (2003–2010, t=3,38) thành **−2,65%** (2011–2026, t=−2,82). Một quy luật đã qua bình duyệt bị concept drift phá |
| 16 | Cùng quy luật đó: model **đóng băng** R²oos **−27,3%**, model **online trí nhớ suy giảm** −2,1% (≈ baseline), p=0,0011. Online bỏ niềm tin vào quy luật sau ~3 năm |
| 17 | Model train **một lần** năm 2008 rồi đóng băng: trên biến động **ngang** online suốt 17 năm (0,9309 vs 0,9320, p=0,89); trên return **rơi dưới baseline** còn online giữ ở baseline (p≈0,02) |
| 14 | Tổ hợp online + batch toàn lịch sử (Complementary Learning Systems): **bằng** thành phần tốt hơn, thắng thành phần tệ hơn trên cả 4 kim loại quý — bảo hiểm, không vượt cả hai |

> **Lợi ích đo được của học online ở bài toán này là *hạn chế thiệt hại khi concept drift*.** Nó không tạo ra tín hiệu. Nơi quan hệ trôi (lợi suất, quy luật mùa vụ), online đứng ở baseline trong khi model đóng băng rơi xuống dưới. Nơi quan hệ ổn định (biến động), model train năm 2008 chính xác ngang online — và thứ duy nhất làm hỏng là vứt bỏ dữ liệu.

### Cập nhật 20/10 — XAI: giải thích mô hình biến động theo concept (vòng 18)

Đóng góp `w_j·x_j` trên feature đã chuẩn hóa nhân quả là giá trị Shapley **chính xác** của mô hình tuyến tính. Gộp theo `concepts.yaml`:

- **Volatility Persistence** (các thành phần HAR) dẫn đầu ở **cả 8 chế độ** (32–41%) — khớp ablation: bỏ nó thì RelMAE tăng 0,169, tệ hơn baseline.
- Lời giải thích đổi giữa các chế độ **chủ yếu do dữ liệu**: tương quan bản đồ concept × chế độ giữa model online và model đóng băng 2008 là **0,975**. Ngoại lệ: trong COVID (R5–R6) model online tăng tỷ phần VIX lên 12% so với 5–6% của model đóng băng.
- **Bẫy phương pháp đã bắt được:** cộng `|w_j·x_j|` từng feature rồi gộp theo concept làm concept nhiều feature phình lên — xếp Market Momentum (10 feature) đầu với 49%, trong khi ablation chỉ ra nó gần như không quan trọng. Phải **cộng có dấu trong concept rồi mới lấy trị tuyệt đối** (Shapley nhóm). `module-2/xai/context_engine.py` đã làm đúng cách này.

Hình: `results/figures/explain_regimes.png`.

### Continual learning — đóng góp chính

21 drift xác nhận, **trùng khớp sự kiện thật**: 17/09/2008 (Lehman sụp 15/09, trễ **2 ngày**), 10/2011 (đỉnh vàng 1.920, bắt đầu bear market), 04/2020 (COVID), 06/2006.

Cửa kiểm hai điều kiện bắt được catastrophic forgetting đang xảy ra:

| Bước | Phán quyết | MAE dữ liệu mới | MAE tập thi regime cũ |
|---|---|---|---|
| 2099 | **từ chối: quên** | tốt hơn 8,4% | **tệ hơn 12,7%** |
| 4627 | **từ chối: quên** | tốt hơn 3,9% | **tệ hơn 16,6%** |
| 5811 | promote | tốt hơn 8,4% | chỉ tệ 1,1% |

Ablation chứng minh từng thành phần kiếm được chỗ đứng:

| Cấu hình | RelMAE |
|---|---|
| Đầy đủ (replay 200 + cửa kiểm) | **0,9371** |
| Bỏ cửa kiểm quên | 0,9673 |
| Bỏ replay, giữ cửa kiểm | 0,9369 |
| **Bỏ cả hai** | **1,0221** ← tệ hơn baseline |

Replay và cửa kiểm là hai cơ chế **thay thế nhau**: có một trong hai thì an toàn, không có cái nào thì sụp.

**Cập nhật 20/10 — đọc ablation này cùng hai kết quả sau:**

1. *Ma trận chế độ 8×8* (bootstrap ghép đôi): M3 **không giảm quên** so với online thuần M1a (chênh −0,0028, p=0,684), và M1a chuyển giao sang chế độ mới **tốt hơn** (p=0,026).
2. *Vòng 9b:* quên đến từ việc **vứt dữ liệu cũ bằng cửa sổ cứng**, không từ việc fit theo lô — B2 cửa sổ 2 năm quên 0,856, B2 cửa sổ mở rộng gần như không quên (0,0045), online bước hằng số ở giữa (0,069).

Hai kết quả đó và ablation trên là **cùng một cơ chế**. Candidate của M3 được fit trên 500 mẫu gần nhất — một cửa sổ cứng. Bỏ replay và cửa kiểm thì candidate chỉ còn cửa sổ đó, nên nó quên, nên 1,0221. Replay và cửa kiểm *cần thiết cho thiết kế retrain của M3*, nhưng chúng dọn rủi ro mà chính việc retrain trên cửa sổ cứng sinh ra — và M3 không vượt được online thuần. Một kho model theo chế độ (gọi lại thay vì train lại, vòng 6–8) cũng **không nhân rộng được**. Chi tiết: [`EXPERIMENTS.md`](EXPERIMENTS.md).

### Đã loại dứt điểm, có số liệu

| Đã thử | Kết quả |
|---|---|
| Deep learning (MLP/GRU/LSTM, 5 seed) | Thua tuyến tính cả hai nhiệm vụ. TBPTT 1/5/20 không khác nhau — bộ nhớ hồi quy không đóng góp |
| Model cây (FIMTDD, ARF, ORTO, Shrubs, GBR) | 1,08 – 2,51, tệ hơn hẳn |
| Trải phẳng cửa sổ 20 ngày × 9 chuỗi (180 cột) | Thiết kế **tệ nhất**: 1,0403 / 0,9970 |
| Thêm 5 chuỗi (dầu, S&P, bạc, DGS10, breakeven) | Xấu đi: 1,0170 / 0,9659 |
| Pretrain dài hơn 6 năm | Phẳng sau 4 năm, 10 năm hơi xấu đi |
| Đổi loss Huber → squared | Không tác dụng (δ=1,5 chưa từng kích hoạt) |
| SOKNL (thắng trên pretrain) | Thua trên eval: 1,0006 |
| **Hiệu chỉnh co (giữ lại)** | M2 biến động 0,9335 → **0,9284** |

## Dữ liệu

Cùng nguồn với module-1 để hai module không bất đồng về "giá vàng là giá nào".

| Chuỗi | Nguồn | Mã | Publication lag |
|---|---|---|---|
| Vàng | yfinance | `GC=F` | 0 |
| DXY | yfinance | `DX-Y.NYB` | 1 ngày |
| VIX | yfinance | `^VIX` | 1 ngày |
| Lãi suất thực 10Y | FRED (CSV, không cần API key) | `DFII10` | 1 ngày |
| Biến động kỳ vọng của vàng (vòng 27) | CBOE (file gốc) | `GVZ` | 1 ngày, từ 2009-09 |

**Kiểm toán dữ liệu (vòng 27):** CPI lag sửa 15 → 45 ngày (FRED đóng dấu ngày đầu tháng tham chiếu); bỏ 4 phiên không chốt giá Yahoo vẫn ghi (`data.drop_sessions`); không thấy nhảy giá khi chuyển hợp đồng. OHLC của Yahoo cho GC=F **không dùng được trước 2021** (biên độ chỉ bằng 30–75% RV 5 phút). Bản dữ liệu cũ: `data/processed/v1_truoc_vong27/`.

**Về publication lag:** hợp đồng vàng COMEX chốt lúc 13:30 ET, trước khi VIX đóng cửa (16:15 ET) và trước khi FRED công bố lợi suất. Dùng giá trị ngày `t` của các chuỗi đó để dự đoán return từ `t` sang `t+1` là rò rỉ. Lùi một ngày mất một ngày thông tin và làm pipeline an toàn với mọi cách neo thời điểm.

**Căn lịch:** lịch giao dịch của vàng là lịch chuẩn; các chuỗi khác `ffill`. Inner join sẽ mất ~9% số phiên vì LBMA/ICE nghỉ theo lịch Anh còn FRED theo lịch Mỹ. **Không bao giờ interpolate** — nội suy lấy trung bình trước-sau tức là kéo số liệu ngày mai về hôm nay.

**LBMA PM fix** (đấu giá 15:00 London) có dấu thời gian tốt hơn futures close và lịch sử từ 1968. Hàm `data_io.download.fetch_lbma` vẫn còn để tham khảo, nhưng từ 10/2026 endpoint trả 403 cho client không phải trình duyệt nên không nối vào pipeline.

---

## Cấu trúc

```
module-3/
├── config/online_config.yaml   # MỌI hằng số: mốc chia, 8 chế độ, α, ngưỡng, tham số model
├── build_dataset.py            # tải + căn dữ liệu -> data/processed/gold_daily.csv
├── data_io/
│   ├── download.py             # yfinance + FRED (+ LBMA để tham khảo), có retry/cache
│   └── align.py                # lịch vàng làm chuẩn, ffill, áp publication lag
├── features/online_features.py # bộ tạo feature CÓ TRẠNG THÁI (deque) — tạo trong vòng lặp
├── core/
│   ├── normalizer.py           # Welford running stats + fading mean
│   ├── delay_queue.py          # hàng đợi trễ h — chốt chặn chống rò rỉ
│   ├── prequential.py          # vòng lặp chính, 5 cấu hình một lượt
│   └── pretrain.py             # fit batch cho M2
├── learners/
│   ├── base.py                 # interface + B1 (ZeroForecast)
│   ├── online.py               # CapyMOA + Polyak averaging + seed trọng số M2
│   └── periodic.py             # B2 retrain định kỳ
├── metrics/
│   ├── accuracy.py             # RelMAE, MAE%, MAE USD, đúng hướng, Theil U, theo chế độ
│   ├── fading.py               # L̃t, Q_t^α, thời gian đạt năng lực
│   ├── inference.py            # block bootstrap KTC + Diebold–Mariano
│   ├── drift_response.py       # thời gian phục hồi, độ sụt tối đa
│   └── cost.py                 # D1/D2/D3 + đồ thị lão hoá B2
├── plots/curves.py             # G1, G2, G3
├── experiments/
│   ├── run_experiment.py       # chạy 5 cấu hình, xuất 5 bảng + 4 đồ thị
│   └── tune_pretrain.py        # tinh chỉnh CHỈ trên cửa sổ pretrain
└── tests/test_leakage.py       # 13 test
```

---

## Bốn quyết định thiết kế đáng chú ý

**1. B1 không dùng `NoChange` của CapyMOA.** `NoChange` dự đoán *nhãn trước đó*; với target là log-return thì đó là return của hôm qua, một baseline khác hẳn và tệ hơn. Spec yêu cầu "giá mai = giá nay", tức `ŷ = 0`. Đã tự viết `ZeroForecast`.

**2. Không dùng `prequential_evaluation` có sẵn.** Hàm đó train ngay sau khi predict, đúng khi nhãn có ngay. Ở đây nhãn của phiên `t` là `ln(P_{t+h}/P_t)`, chưa tồn tại. `core/delay_queue.py` là chốt chặn cấu trúc.

**3. Target biến động là *tỉ lệ log* so với biến động hiện tại**, không phải mức tuyệt đối:
`y = ln( σ(t+1..t+5) / σ(t-19..t) )`. Lý do: nó không thứ nguyên và quanh 0 nên dùng chung được toàn bộ máy móc của nhiệm vụ chính; và quan trọng hơn, nó làm baseline có nghĩa — "dự đoán 0" trở thành "biến động giữ nguyên", đúng là persistence. Nếu để mức tuyệt đối, baseline thành "dự đoán biến động bằng 0" và model nào cũng thắng.

**4. Horizon tự nâng cho nhiệm vụ biến động.** Nhãn nhìn tới 5 phiên nên không quan sát được trước `t+5`; chạy với `h=1` là train trên dữ liệu chưa tồn tại. Runner tự nâng `h` lên 5 và in ra cảnh báo.

---

## Hai cái bẫy đã gặp và cách xử lý

**PassiveAggressive mặc định phá hỏng kết quả.** Với `max_step_size=1.0`, model dự đoán ở thang gấp 3,2 lần thực tế và cho RelMAE 2,81 — tệ hơn baseline gần ba lần. Tinh chỉnh trên cửa sổ pretrain cho thấy RelMAE giảm đơn điệu khi bước học nhỏ lại; chốt ở `max_step_size=0.001, epsilon=0.5`.

**SGD mặc định đông cứng giữa chừng.** scikit-learn dùng `learning_rate="invscaling"`, eta giảm dần theo số mẫu. Sau vài nghìn phiên eta ≈ 0, model ngừng học, và kết quả trông như bằng chứng rằng online learning vô dụng. Bắt buộc `learning_rate="constant"`.

---

## Chống rò rỉ

13 test trong `tests/test_leakage.py`, tất cả chạy trên dữ liệu thật:

- **Feature chỉ dùng quá khứ** — cắt bỏ toàn bộ dữ liệu sau `t`, vector feature tại `t` phải không đổi; nhân 1000 lần mọi dòng sau `t`, vẫn không đổi.
- **Bộ chuẩn hoá nhân quả** — transform trước, update sau; một outlier ở phiên 150 không được làm đổi cách chuẩn hoá phiên 50.
- **Hàng đợi trễ** — mẫu phát ở bước `j` không bao giờ được giải phóng trước `j+h`, kiểm với `h ∈ {1, 5, 20}`.
- **Không có backward fill** — mọi giá trị ngoại sinh trong bảng đã căn phải trùng với một quan sát có thật của nguồn.
- **Phép thử dịch target** — lệch nhãn một phiên thì sai số phải xấu đi.
- **Chốt chặn "quá tốt"** — RelMAE < 0,90 hoặc đúng hướng > 57% thì fail build.

---

## Các nghiên cứu đối chứng

Mọi nghiên cứu chấm điểm **chỉ trên cửa sổ pretrain 2003–2008** (quy tắc L10). Kết quả đầy đủ trong `results/`.

```bash
python experiments/validate_detector.py      # tiêm drift giả -> chọn tham số detector
python experiments/compare_features.py       # 5 cách biểu diễn đầu vào
python experiments/compare_learners.py       # 12 regressor của CapyMOA
python experiments/deep_seeds.py             # MLP/GRU/LSTM, 5 seed
python experiments/ablate_continual.py       # replay x cửa kiểm
python experiments/improve_volatility.py     # loss và feature cho nhiệm vụ phụ
python experiments/sweep_offline_length.py   # độ dài pretrain và cửa sổ B2
```

## Ba lỗi đã mắc và sửa — đều đáng ghi vào mục giới hạn

**1. Chuẩn hoá sai thang làm detector câm, không báo lỗi.** Xảy ra ba lần: sai số đưa vào detector đã chia cho σ₂₀ (phép chia đó triệt tiêu chính các chế độ biến động mà detector đi tìm); `error_scale` trong ablation tính theo thang return trong khi target là tỉ lệ log; và Huber δ=1,5 lớn gấp 3,5 lần thang sai số nên chưa từng kích hoạt nhánh tuyến tính.

**2. "k lần báo liên tiếp" làm im detector dạng sự kiện.** ADWIN sau khi báo sẽ cắt bỏ nửa cửa sổ cũ nên theo thiết kế không thể báo liên tiếp. Điều kiện đó cho 0 drift trên 4.473 phiên trong khi ADWIN chạy độc lập tìm được 4.

**3. Kết quả một seed của mạng neural là nhiễu.** LSTM-16 thắng ở một seed (0,9994) nhưng trung bình 5 seed là 1,0029 ± 0,0014 — dải chứa luôn điểm của model tuyến tính.

## Việc còn lại

**Vòng 3 — đã xong (cập nhật 20/10):**
- [x] Drift detector hai tầng (ADWIN/Page-Hinkley trên `|e|` + KS trên feature) — đang bật
- [x] Kiểm chứng detector bằng drift giả (`experiments/validate_detector.py`)
- [x] Pool model có trọng số theo sai số phai dần
- [x] Ma trận chế độ 8×8 + forgetting measure, CI bootstrap ghép đôi
- [x] `h = 5, 10, 20` cho nhiệm vụ chính; tuần/tháng không gối nhãn
- [x] B2 ở 3 cửa sổ × 3 tần suất — G3 thành đường biên thật (vòng 11)
- [x] FIMT-DD và ARF-Reg vào bảng so sánh
- [ ] 5 seed cho M3 và POOL — đang chạy (vòng 12)

**Cần chốt với nhóm:**
- [ ] Interface với Module 2: nhận SHAP + metrics, trả signal promote + REST `drift-status` (xem `docs/architecture/system_architecture_and_data_flow.md`)
- [ ] `AGENTS.md` quy ước dữ liệu theo **giờ**, còn đặc tả Member 3 chốt theo **ngày** — module-3 đang theo spec ngày
- [ ] Tài liệu nhóm ghi "River (hoặc CapyMOA)", spec Member 3 ưu tiên CapyMOA — module-3 đang dùng CapyMOA
