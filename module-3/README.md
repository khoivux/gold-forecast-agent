# Module 3 — Online + Continual Learning

Phần Member 3 của đề tài: learner online, phát hiện drift, và so sánh online learning với retrain định kỳ trên dữ liệu giá vàng theo ngày.

Đặc tả gốc: [`docs/Report - KhanhDQ/README.md`](../docs/Report%20-%20KhanhDQ/README.md) (bản chốt 2026-10-16).
Mọi quyết định trong tài liệu đó đã được chốt; code ở đây bám theo nó, và các hằng số nằm trong [`config/online_config.yaml`](config/online_config.yaml) chứ không hardcode.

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

Dữ liệu **5.975 phiên, 2003-01-03 → 2026-10-15**. Đoạn đánh giá 2009 → nay, **4.473 phiên**.

### Nhiệm vụ chính — log-return, h = 1

| Cấu hình | RelMAE | KTC 95% | MAE (%) | Đúng hướng | MAE (USD) |
|---|---|---|---|---|---|
| B1 persistence | 1,0000 | — | 0,7756 | — | 14,66 |
| B2 retrain quý | 1,0056 | [0,9986 – 1,0125] | 0,7800 | 53,13% | 14,78 |
| M1a online + burn-in | 0,9977 | [0,9944 – 1,0010] | 0,7738 | 52,53% | 14,61 |
| M1b online, khởi động trắng | 0,9977 | [0,9951 – 1,0002] | 0,7738 | 52,53% | 14,61 |
| M2 pretrain + online | **0,9975** | [0,9940 – 1,0012] | 0,7737 | 52,17% | 14,61 |

Kiểm định Diebold–Mariano (Newey–West độ trễ 5):

| Cặp | ΔRelMAE | DM | p | Kết luận |
|---|---|---|---|---|
| M1a − B1 | −0,0023 | −1,40 | 0,163 | không có ý nghĩa thống kê |
| M2 − B1 | −0,0025 | −1,29 | 0,198 | không có ý nghĩa thống kê |
| **M1a − B2** | **−0,0079** | **−2,58** | **0,0099** | **M1a thắng, có ý nghĩa** |
| M2 − M1a | −0,0002 | −0,27 | 0,787 | không khác biệt |
| M2 − M1b | −0,0002 | −0,13 | 0,894 | không khác biệt |

### Nhiệm vụ phụ — biến động 5 phiên tới, h = 5

| Cấu hình | RelMAE | KTC 95% |
|---|---|---|
| B1 persistence | 1,0000 | — |
| B2 retrain quý | 1,1707 | [1,0319 – 1,3577] |
| M1a | 0,9363 | [0,9091 – 0,9636] |
| M1b | 0,9465 | [0,9214 – 0,9722] |
| **M2** | **0,9338** | **[0,9061 – 0,9625]** |

Khoảng tin cậy nằm **hẳn dưới 1** — đây là kết quả dương chắc chắn của đề tài.

### Chi phí (nhiệm vụ chính)

| Cấu hình | Lần chạm mẫu | So với M1b | ms/phiên TB | ms tối đa | Mẫu phải lưu |
|---|---|---|---|---|---|
| B2 | 45.612 | **10,2×** | 0,056 | **4,99** | 504 |
| M1a | 5.954 | 1,3× | 0,286 | 1,40 | 0 |
| M1b / M2 | 4.473 | 1,0× | ~0,26 | ~1,1 | 0 |

### Đối chiếu với năm giả thuyết đã chốt trước khi chạy

| | Giả thuyết | Kết quả |
|---|---|---|
| H1 | Model thắng persistence | ❌ RelMAE < 1 nhưng p = 0,16 → *"không có bằng chứng model vượt persistence trên bộ dữ liệu này"* |
| H2 | Online chính xác hơn retrain định kỳ | ✅ **p = 0,0099** |
| H3 | Online rẻ hơn | ✅ 10,2× ít hơn, và không phải lưu 504 mẫu |
| H4 | Pretrain rút ngắn khởi động | ✅ số phiên để đạt năng lực: **M2 = 2, M1a = 4, M1b = 46** |
| H5 | Pretrain có lợi dài hạn | ❌ p = 0,787 → *"pretrain chỉ có giá trị ở giai đoạn khởi động"* |

Kết luận viết được từ H2 + H3:

> *Online learning cho độ chính xác ngang hoặc tốt hơn retrain định kỳ, với chi phí tính toán thấp hơn 10 lần và không cần lưu trữ dữ liệu lịch sử.*

Một quan sát ngoài dự kiến: **tốc độ lão hoá của B2 là −2,32%** — model của B2 *không* xấu đi giữa hai lần retrain. Theo bảng đọc đồ thị trong spec, đường phẳng nghĩa là "retrain định kỳ đã đủ", và đó vẫn là một kết quả báo cáo được.

---

## Dữ liệu

Cùng nguồn với module-1 để hai module không bất đồng về "giá vàng là giá nào".

| Chuỗi | Nguồn | Mã | Publication lag |
|---|---|---|---|
| Vàng | yfinance | `GC=F` | 0 |
| DXY | yfinance | `DX-Y.NYB` | 1 ngày |
| VIX | yfinance | `^VIX` | 1 ngày |
| Lãi suất thực 10Y | FRED (CSV, không cần API key) | `DFII10` | 1 ngày |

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

## Việc còn lại

**Vòng 3 (chưa làm):**
- [ ] Drift detector hai tầng: KSWIN trên feature + ADWIN/Page-Hinkley trên `|e|` — `config.drift` đã có sẵn tham số, `drift.enabled: false`
- [ ] Kiểm chứng detector bằng drift giả (đo độ trễ phát hiện ↔ tỉ lệ báo nhầm)
- [ ] Pool model có trọng số theo sai số phai dần + đồ thị trọng số theo thời gian (nguyên liệu cho XAI)
- [ ] Ma trận chế độ 8×8 + forgetting measure
- [ ] Thêm `h = 5`, `h = 20` cho nhiệm vụ chính
- [ ] B2 ở 4 tần suất retrain để G3 thành đường biên thật, không phải điểm rời
- [ ] FIMT-DD và ARF-Reg vào bảng so sánh (`make_learner` đã hỗ trợ)

**Cần chốt với nhóm:**
- [ ] Interface với Module 2: nhận SHAP + metrics, trả signal promote + REST `drift-status` (xem `docs/architecture/system_architecture_and_data_flow.md`)
- [ ] `AGENTS.md` quy ước dữ liệu theo **giờ**, còn đặc tả Member 3 chốt theo **ngày** — module-3 đang theo spec ngày
- [ ] Tài liệu nhóm ghi "River (hoặc CapyMOA)", spec Member 3 ưu tiên CapyMOA — module-3 đang dùng CapyMOA
