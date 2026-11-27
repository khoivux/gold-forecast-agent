# Sổ thí nghiệm — Module 3

Mỗi vòng ghi: giả thuyết, tiêu chí thành công, commit, phán quyết. Từ vòng 4,
tiêu chí được **khóa bằng một commit riêng TRƯỚC khi chạy** — timestamp của git
là bằng chứng không tự hợp lý hóa sau khi thấy kết quả.

> **Trung thực về quy trình:** vòng 1–3 *không* có commit đăng ký riêng —
> tiêu chí được viết trong docstring và commit cùng kết quả. Chúng là thăm dò.
> Vòng 4–14 đăng ký bằng commit riêng trước khi chạy. Từ vòng 15, theo yêu cầu
> không commit từng vòng, tiêu chí được ghi vào `results/preregistration.log`
> (có giờ hệ thống) trước khi viết script — bằng chứng yếu hơn commit vì file
> sửa được, nhưng giữ được thứ tự.

---

## Tóm tắt một dòng

**Nhiệm vụ lợi suất:** mọi kỹ năng so với dự báo 0 là drift; không gì thắng
trung bình lịch sử trên MAE; tín hiệu nhỏ trên loss bình phương trượt cả hai
lần xác nhận ngoài mẫu và nằm ở trần phát hiện của dữ liệu.
**Nhiệm vụ biến động:** dương và vững — cấu hình đăng ký ban đầu 0,9284 so với B1, 0,9578 so với B0 (p=0,0002); ~40% phần hơn B1 là độ chệch của nhãn. **Sau tinh chỉnh đồng thời (vòng 19): 0,9233 so với B1, 0,9525 so với B0.** **Nhưng chỉ ngang HAR (vòng 20):** HAR fit OLS mỗi ngày đạt 0,931; M2 hơn 0,9%, p=0,30 — kỹ năng biến động chính là hiệu ứng HAR. **Trên RV 5 phút của văn liệu (vòng 21), công thức M2 thua HAR ~6%** — do chuẩn hoá nhân quả, không do học online (RLS online = HAR). Sửa chuẩn hoá trên nhãn của dự án (vòng 22): **không cải thiện** — giữ nguyên.
**Tái lập kết quả lợi suất mạnh nhất của văn liệu (vòng 23, VRP — Nguyen et al. 2019):** R²oos âm ở mọi kỳ hạn 2014–2026 — **không tái lập**.
**Kiến trúc M2 đầy đủ trên RV 5 phút (vòng 24):** M2 + 3 feature RV hơn HAR 3% ở h=5 (chưa có ý nghĩa); RLS-32 thắng HAR có ý nghĩa ở h=1 (+1,9% / +2,8%).
**Vòng 35 — mọi mô hình, từng mốc chia (dữ liệu module-2):** kết luận vòng 34 không đổi theo mốc; không cấu hình nào thắng B0/"luôn tăng" ổn định.
**Vòng 34 — model module-2 vs hiện tại (dữ liệu module-1):** cả 6 model module-2 kém trung bình lịch sử và kém M2 hiện tại 2,3–21,7% (p ≤ 0,002): feature dạng mức, quá phức tạp, học nhiễu.
**Vòng 33 — pretrain đến 2017, online từ 2018:** DA M2 52,1% → 53,4% (đoán "tăng" nhiều hơn), vẫn dưới "luôn tăng" 53,8%.
**Vòng 32 — hướng có chọn lọc (log return ngày):** chọn cấu hình trên vàng 2010–2017 → vàng 2018–2026 đạt **DA 60,3% trên 13,6% số ngày** (mốc 53,8%, p=0,013), bạc 59,1%; gộp 10 tài sản thì không (51,3%, p=0,49) → theo đăng ký KHÔNG ĐẠT, hiệu ứng chỉ thấy ở kim loại quý.
**Vòng 31 — random forest (ARF) cho OL và CL (pretrain 2003–2008, online từ 2009):** biến động: hơn B0 5,4% (R² 9%) nhưng kém HAR+GVZ 0,8–2,1%; log return: kém B0 và M2 (p≤0,01). Cửa kiểm CL loại phần lớn ứng viên RF; các lần promote đều làm tệ hơn.
**Vòng 29–30 — log return ngày:** chọn trên 10 tài sản chưa dùng → M2 (DA hơn B0 ~1 điểm, MAE/RMSE kém B0 0,2–0,4%). 15 yếu tố kinh tế (+ GLD, CFTC, EPU, EFFR) làm M2 **kém** B0 (MAE −0,64%, p=0,001): các yếu tố giải thích vàng **cùng ngày** (R² 16%) nhưng gần như không gì sang ngày sau (R² 0,2%).
**Vòng 28 — mô hình biến động CHỐT mới: HAR + GVZ học online (RLS).** Xác nhận trên bạc (VXSLV) và dầu (OVX): biến động kỳ vọng giúp ở cả hai, và HAR+IV thắng M2+IV trên MSE ở cả hai → đổi. Bảng chốt 2009–2026: **0,8978 vs B1, 0,9260 vs B0, R² 15,0%**.
**Vòng 27 — sửa dữ liệu + GVZ (đổi cấu hình):** CPI lag 15→45 ngày, bỏ 4 phiên không chốt giá (không đổi kết quả); OHLC Yahoo bị loại vì sai đến 2020; thêm GVZ (CBOE) vào nhiệm vụ biến động: **M2 0,9233 → 0,9105 vs B1 (0,9391 vs B0, R² 10,4%)**. HAR+GVZ (OLS) còn tốt hơn M2+GVZ.
**RLS trên dữ liệu ban đầu (vòng 22, 26):** biến động h=5 ngang M2; lợi suất ngày MAE/B0 = 1,0000, R²oos −0,23% — không dự báo được. Ưu thế của RLS chỉ thấy trên dữ liệu 5 phút Risk Lab.
**Đối đầu Gupta & Pierdzioch 2022 trên dữ liệu & thước đo của họ (vòng 25):** RLS-32 thắng benchmark của bài ở h=5 (+15,5%, p≈0,02–0,03, cả 2 cột Risk Lab); M2-32 +13,6% (p≈0,06); phần lớn lợi thế đến từ cửa sổ mở rộng so với cửa sổ trượt 250 ngày của bài.
**Continual learning:** quên do **vứt dữ liệu cũ bằng cửa sổ cứng**, không do
fit theo lô (vòng 9b). Gọi lại model chế độ cũ **không nhân rộng được** (vòng 8).
**H2 phát biểu lại:** online **ngang** retrain-trên-toàn-bộ-lịch-sử về độ chính
xác, với chi phí nhỏ hơn 1–2 bậc và không lưu dữ liệu; thắng áp đảo retrain cửa sổ trượt.
**Vai trò thật của học online (vòng 16–17):** *hạn chế thiệt hại khi concept drift*.
Nơi quan hệ trôi (lợi suất, quy luật mùa vụ), online đứng ở baseline còn model
đóng băng rơi xuống dưới. Nơi quan hệ ổn định (biến động), model train năm 2008
chính xác ngang online suốt 17 năm.

---

## Nhiệm vụ lợi suất

| # | Giả thuyết | Tiêu chí | Commit | Phán quyết |
|---|---|---|---|---|
| 1 | Horizon dài + nhãn không gối nhau (MOP 2012) thắng B1 | p_fwer<0,05 & replicate & 2 nửa | `f7f3b09` | ÂM — và phát hiện mọi chiến thắng là **drift** |
| 1b | Kỹ năng có còn khi so với trung bình lịch sử B0 | — | `f7f3b09` | **0/24 thắng B0** (12/24 thắng B1) |
| 2 | Combination forecast / residual-on-drift thắng B0 | p_fwer<0,05 & 2 nửa & replicate | `bf42ebe` | ÂM 0/20. Clark–West gợi ý tín hiệu trên loss bình phương |
| 3 | H3: tín hiệu tập trung ở biến động cao | (thăm dò) | `557e8fe` | H3 đúng 5/6, đơn điệu ở h=5, bền khi cắt 1–2% ngày cực đoan |
| 4 | Bộ dự báo có cổng, tháng h=1, xác nhận trên 4 tài sản mới | R²oos>0 & CW p<0,05 trên ≥2/4 | đăng ký `d95bc14` 00:31:37 → `5783cf8` | **THẤT BẠI** 0/3 |
| 5 | Cổng theo biến động *dự báo* tốt hơn cổng theo RV quá khứ | B tốt hơn A ≥3/4 & CW gộp p<0,05 | đăng ký `3b3c336` 00:35:20 → `5ca752e` | **THẤT BẠI** 1/4 (hai cổng trùng 82–88% ngày) |

**Power analysis (không chạy phép thử 2005–2008):** gộp 4 kim loại quý, power
chỉ ~26% để phát hiện hiệu ứng cỡ của vàng 2009–2026 (t=1,75). Một phép thử
thất bại 74% số lần *khi hiệu ứng có thật* thì thất bại của nó không nói gì.

### Con số then chốt
```
O tot nhat (vang, ngay h=5, M1a):
  vs B1 (du bao 0):          1.8013% -> 1.7881%   hon 0.0131   p=0.042
  vs B0 (trung binh qua khu): 1.7894% -> 1.7881%   hon 0.0013   p=0.81
  -> ~90% "cai thien" la drift
```

---

## Continual learning (nhiệm vụ biến động)

| # | Giả thuyết | Tiêu chí | Commit | Phán quyết |
|---|---|---|---|---|
| 6 | Kho model theo chế độ (gọi lại khi drift) thắng M1a | thắng M1a p<0,05 & tốt hơn M3 & replicate bạc; <3 lần gọi lại = "không kích hoạt" | đăng ký `5bb6b66` 00:40:35 → `5df128a` | **KHÔNG KÍCH HOẠT** (1 lần gọi lại) — dù cả 3 điều kiện số học đạt |
| 6b | Tách hiệu ứng gọi lại khỏi hiệu ứng bỏ reset Polyak | quy tắc (a)/(b)/(c) | đăng ký `b2bc65b` 00:44:22 → `834af39` | **(b) gọi lại có hiệu ứng riêng.** Giả thuyết nhiễu của tôi sai |
| 7 | Hỏi thư viện định kỳ (mỗi 63 phiên) + 2 tài sản mới | thắng NR p<0,05 ≥3/4 & ≥5 lần gọi lại ≥3/4 | đăng ký `6ae0b0f` 00:47:27 → `a73a2d0` | **THẤT BẠI**, và làm *tệ hơn* |

### Vòng 6b — con số
```
              LIB vs NR (goi lai)     NR vs M1a (reset Polyak)
vang          p=0.0115  LIB tot hon   p=0.137  khong khac
bac           p=0.0273  LIB tot hon   p=0.579  khong khac
```
- **Vàng** lưu model **04/2011** (chạy lên đỉnh $1.920) → gọi lại **01/2026**
  (vàng lại lập đỉnh). **Bạc** lưu **05/2013** (sau cú sập) → gọi lại **04/2024**.
- Giới hạn: **n = 1 lần gọi lại mỗi tài sản.**

| 8 | Nhân rộng 6b trên 7 tài sản task biến động chưa thấy | ≥⅔ tài sản kích hoạt thắng & ≥2 có p<0,05 | đăng ký `9558d83` 00:52:31 → `7e394c6` | **KHÔNG KÍCH HOẠT** (1/7) — và ở đậu tương LIB **thua** NR p=0,0013 |
| 9 | H9: quên do train lại theo lô | B2−M1a-raw Forgetting & BWT CI dưới > 0 | đăng ký `70c0598` 00:57:01 → `4d0888f` | **ỦNG HỘ** — B2-504 quên gấp 12,5 lần |
| 9b | Do fit theo lô hay do vứt dữ liệu? (B2 cửa sổ 504 / 2016 / mở rộng) | B2-2016 vẫn quên hơn (độ bền) | đăng ký `363a87c` 00:59:09 → `1a7dc57` | **ĐỘ BỀN THẤT BẠI.** Quên do **cửa sổ cứng**; B2 mở rộng gần như không quên. **Sửa lại kết luận vòng 9** |

### Vòng 7 — bài học
Hỏi thư viện thường xuyên hơn → **tệ hơn**. Palladium gọi lại 18 lần, nhảy
lib0 ↔ lib1 gần như mỗi quý: so sánh MAE trên 60 phiên quá nhiễu, ngưỡng 2%
nhỏ hơn nhiễu đó. Hai lần gọi lại có ích ở vòng 6b đều do **drift** kích hoạt,
tức đúng lúc model đang hỏng thật. **"Khi nào hỏi" quan trọng hơn "giữ cái gì".**

### Vòng 9 → 9b — một kết luận bị sửa
```
             RelMAE    Forgetting
M1a-raw      0.9364     +0.0686     online, buoc hang so
B2-504       1.2359     +0.8557     vut moi thu cu hon 2 nam
B2-2016      0.9300     +0.0319     vut cu hon 8 nam    -> quen IT hon online
B2-exp       0.9222     +0.0045     khong vut gi        -> gan nhu khong quen
```
Vòng 9 kết luận "học online là lời giải cho quên". **Sai.** Online chỉ tốt hơn
cửa sổ **ngắn**. Quên đến từ việc **vứt bỏ dữ liệu**; online có trí nhớ mềm
suy giảm theo hàm mũ nên nó quên vừa phải — nhiều hơn batch giữ toàn bộ lịch sử.

---

## H2 — online vs retrain định kỳ (nhiệm vụ biến động)

| # | Giả thuyết | Tiêu chí | Commit | Phán quyết |
|---|---|---|---|---|
| 10 | M2 (online tốt nhất) vs B2 cửa sổ mở rộng, thiết lập chính | p<0,05 một trong hai chiều; ổn định trên bạc | đăng ký `0cecfce` 01:01:25 → `33a043c` | **HÒA về độ chính xác** (p=0,296; bạc cùng chiều p=0,090) → phân quyết theo chi phí |

```
vang         RelMAE   vs M2      mau cham   ms max   luu tru
M2           0.9284              4,469        2.5        0
B2-exp       0.9220   p=0.296  283,097      221.5    5,910
B2-504       1.4232   p=0.000   47,628      365.0      504
```
**H2 phát biểu lại:** online đạt độ chính xác **ngang** retrain theo lô trên
toàn bộ lịch sử, với **1/63** số mẫu phải tính, độ trễ xấu nhất nhỏ hơn 89 lần,
và **không lưu dữ liệu**; còn retrain **cửa sổ trượt** thì quên và thua áp đảo.

| 11 | Có B2 nào (3 cửa sổ × 3 tần suất) chính xác hơn M2? | Romano–Wolf p_fwer<0,05 | đăng ký `adeee22` 01:06:07 → `9357d38` | **KHÔNG** (p_fwer ≥ 0,63). Online nằm trên biên; B2 ngang ngửa rẻ nhất đắt gấp 13× M1a. Hình G3 |
| 13 | "Online thắng retrain" trên task return có phải artefact cửa sổ 2 năm? | M1a thắng B2-exp/63 p<0,05 ở h=5 | đăng ký `f23356d` 01:13:26 → `ce2c094` | **ARTEFACT** (p=0,176). Chỉ B2 cửa sổ 2 năm thua. Đã sửa mục 8 file gửi thầy |

| 14 | Complementary Learning Systems: tổ hợp online (M2) + batch toàn lịch sử | CLS-avg thắng M2 p<0,05 trên vàng & MAE thấp hơn M2 ≥3/4 tài sản | đăng ký `c3abab1` 01:16:48 | **ĐẠT** — nhưng đọc kỹ: CLS **bằng** thành phần tốt hơn và thắng thành phần tệ hơn trên cả 4 tài sản; là bảo hiểm, không vượt cả hai |

### Vòng 14 — tổ hợp là bảo hiểm, không phải phép màu
```
            thanh phan tot hon   CLS vs M2        CLS vs B2-exp
vang        B2-exp               thang p=0.012    ~ (p=0.67)
bac         B2-exp               thang p=0.0008   ~ (p=0.96)
bach kim    M2                   ~ (p=0.96)       thang p=0.000
palladium   M2                   ~ (p=0.17)       thang p=0.010
```
Sai số hai thành phần tương quan 0,977 — lợi ích không đến từ giảm phương sai mà
từ việc không phải đoán trước bên nào tốt hơn trên tài sản nào.

---

## Hiệu ứng mùa thu và giá trị của học online (vòng 15–17)

Đăng ký: `results/preregistration.log`.

| # | Giả thuyết | Phán quyết |
|---|---|---|
| 15 | Hiệu ứng mùa thu của vàng (Baur 2013, *RIBAF*; mẫu 1980–2010) nhân rộng được 2011–2026 | **KHÔNG — ĐẢO NGƯỢC.** Trong mẫu 2003–2010 b=+4,40%/tháng (t=3,38); ngoài mẫu b=**−2,65%** (t=−2,82). Dự báo theo Baur tệ hơn B0 có ý nghĩa. Khớp Potrykus & Augustynowicz (2024) |
| 16 | Học online hạn chế thiệt hại khi quy luật đã học bị gãy | **ĐẠT** — FADING −2,1% vs STATIC −27,3% (p=0,0011). Online bỏ niềm tin vào phần bù mùa thu sau ~3 năm |
| 17 | Online thắng model offline train-một-lần (2008, đóng băng) | **Chính: THẤT BẠI** trên biến động (0,9320 vs 0,9309, p=0,89). **Phụ:** trên return online thắng (p≈0,02) vì model đóng băng rơi dưới baseline |

```
vong 16 -- "phan bu mua thu" ma moi model tin, %/thang
         STATIC    EXPANDING   FADING
2011     +3.57      +3.06      +2.57
2014     +4.22      +1.87      -1.53
2020     +4.30      +0.13      -3.02
```

---

## XAI — giải thích mô hình biến động theo concept (vòng 18)

Đăng ký: `results/preregistration.log`. Đóng góp của mô hình tuyến tính `w_j·x_j`
trên feature đã chuẩn hóa nhân quả là giá trị Shapley chính xác; gộp theo
`module-2/config/concepts.yaml` (đã bổ sung 8 feature HAR/semivol còn thiếu).

| # | Câu hỏi | Phán quyết |
|---|---|---|
| 18 | Giải thích đổi giữa các chế độ là do dữ liệu hay do model đổi ý? | Tương quan online vs đóng băng 0,996 — **nhưng phương pháp gộp sai**, xem 18b |
| 18b | Tỷ phần `Σ\|w_j·x_j\|` theo concept có đáng tin? (kiểm bằng ablation) | **KHÔNG.** Xếp Market Momentum (10 feature) đầu với 49%; ablation cho Volatility Persistence đầu (+0,169 RelMAE khi bỏ, so với +0,021). Cộng **có dấu** trong concept rồi mới `\|·\|` (Shapley nhóm) khớp ablation, Spearman 0,96 vs 0,86. Code của **module-2 đã làm đúng**; lỗi là của vòng 18 |
| 18c | Tính lại 18 bằng Shapley nhóm | **ĐẠT** — tương quan 0,975: giải thích đổi chủ yếu do **dữ liệu**. Volatility Persistence dẫn đầu cả 8 chế độ |

```
Safe-Haven Demand (VIX)     R4      R5 COVID   R6
model online               7.5%     12.2%     12.1%     <- phan "model doi y"
model dong bang 2008       4.2%      5.5%      6.1%
```
Hình: `results/figures/explain_regimes.png`.

---

## Tinh chỉnh siêu tham số đồng thời (vòng 19)

Đăng ký: `results/preregistration.log`. Lần tinh chỉnh trước chọn learning rate trên
21 feature **không hiệu chuẩn**, lưới 1 điểm/thập phân, rồi thêm HAR + hiệu chuẩn với
learning rate giữ nguyên; Polyak và α hiệu chuẩn chưa bao giờ được tinh chỉnh.

- 45 cấu hình: eta0 {0,0005…0,005} × Polyak {0,90; 0,95; 0,98} × α hiệu chuẩn {0,99; 0,995; 0,998}
- **Chọn bền** chỉ trên pretrain: phải top 25% ở **cả** 2005–2007 và 2008. Cấu hình
  hiện tại hạng 3 ở giai đoạn yên nhưng hạng 12 ở 2008 → không đủ điều kiện.
- Đánh giá đúng 1 lần: **0,9284 → 0,9233** (vs B0 0,9578 → 0,9525), p=0,0165 → **ĐỔI**.
- Chuyển giao pretrain → 2009–2026: Spearman **+0,88**. Tốt nhất nếu nhìn trước: 0,9207
  → quy trình lấy được ~2/3 khoảng cải thiện tối đa.
- **19b (hậu kiểm):** giữ trên bạc (p=0,07), **không** giữ trên bạch kim/palladium →
  tinh chỉnh cho vàng, không phải cải tiến chung.
- Áp dụng: `tasks.volatility.polyak: 0.98`, `calibration_alpha: 0.99` — α hiệu chuẩn được
  tách khỏi `metrics.fading_alpha` để không làm đổi thước đo báo cáo.

---

## Benchmark HAR (vòng 20)

Đăng ký: `results/preregistration.log` (09:54). Đọc văn liệu uy tín về biến động vàng
(Demirer et al. 2019, Bonato et al. 2021, Gupta & Pierdzioch 2022, Luo et al. 2022):
benchmark chuẩn là HAR-RV (Corsi 2009), dự án chưa từng so. `experiments/compare_har.py`
fit HAR bằng OLS trên cửa sổ mở rộng từ 2003, **fit lại mỗi ngày**, chỉ dùng nhãn đã đáo
hạn, trên **đúng nhãn của M2**. Hai dạng chọn trước: HAR-log (log độ lệch chuẩn) và HAR-lvl
(phương sai).

```
4469 phien     MAE (/B1)        RMSE (/B1)       QLIKE (/B1)      QLIKE hieu chinh (/B1)
M2        0.3710 (0.923)   0.4806 (0.928)   0.5352 (1.012)   0.4683 (0.926)
HAR-log   0.3742 (0.931)   0.4823 (0.932)   0.5375 (1.016)   0.4618 (0.913)
HAR-lvl   0.4247 (1.057)   0.5474 (1.057)   0.4594 (0.869)   0.4620 (0.913)
M2 vs HAR-log: DM |e| p=0.298, e^2 p=0.681, QLIKE hieu chinh p=0.711 (HAR nhinh hon)
```

**Phán quyết theo đăng ký: M2 KHÔNG thắng HAR — ngang nhau.** Toàn bộ phần hơn baseline
của nhiệm vụ biến động là hiệu ứng HAR (trí nhớ của biến động — khớp XAI vòng 18: concept
Volatility Persistence dẫn đầu). 20 feature thêm và học online không thêm gì có ý nghĩa;
mức chênh 0,9% nằm trong khoảng 0–4% mà văn liệu tìm thấy khi thêm biến vào HAR. Điều còn
lại của học online: đạt độ chính xác của HAR fit lại mỗi ngày trên toàn lịch sử mà không lưu
dữ liệu (nhất quán với H2).

Hai lưu ý thước đo: (1) QLIKE thô phạt mô hình fit trên log (dự báo phương sai lệch thấp) —
M2 và HAR-log kém B1 1–2%; nhân mọi dự báo với cùng hệ số mức nhân quả thì cả hai thắng
7–9%. (2) Theo Patton (2011), với proxy nhiễu chỉ MSE và QLIKE xếp hạng đúng, MAE thì
không → báo cả bốn cột. Cấu hình M2 giữ nguyên (đây là benchmark, không phải tinh chỉnh).

So sánh với văn liệu uy tín: `docs/Report - KhanhDQ/sosanh-voi-paper-uy-tin.txt`.

---

## Chọn feature từ 21 bằng loại ngược, theo MAE / MSE / DA (vòng 38)

8 feature core **không** được chọn bằng ablation: chúng là bộ gọn định sẵn theo spec (vòng 1), `compare_features.py` chỉ
so cả bộ (8/21/77/trải phẳng) bằng RelMAE. Vòng này chọn đúng chuẩn: loại ngược toàn bộ đường đi 21 → 1 **trên cửa sổ
pretrain** (PassiveAggressive online, chấm 2005–2008, ~1.000 phiên), mỗi thước đo một đường; rồi kiểm **một lần** trên
2009–2026 với M2 đầy đủ. `experiments/feature_selection.py`.

```
Bo duoc chon (tren 2005-2008)                       2009-2026:  MAE %   MSE %^2  RMSE %   DA %   MAE so voi core
core 8 (dinh san, hien tai)                                     .7741   1.2319   1.1099   52.00   --
theo MAE: vol_5, dxy_ret_1, real_yield_diff_1, vix_diff_5       .7769   1.2349   1.1112   52.70   +0.36% (p=.019)
theo MSE: dxy_ret_1, real_yield_diff_1, vix_level               .7762   1.2337   1.1107   52.92   +0.28% (p=.075)
theo DA: 15 feature (DA 53.4% luc chon)                         .7775   1.2351   1.1113   51.69   +0.45% (p=.014)
full 21                                                         .7788   1.2395   1.1133   51.58   +0.61% (p=.0036)
B0 (TB lich su = luon tang)                                     .7748   1.2288   1.1085   52.74
```

Các bộ được chọn **tốt hơn core trên cửa sổ chọn** (MAE 0,9835 so với 0,9931) nhưng **kém core ngoài mẫu**; DA 53,4% lúc
chọn chỉ còn 51,7% lúc kiểm. Chọn feature bằng dữ liệu trên cửa sổ nhỏ là quá khớp; bộ 8 định sẵn theo lý thuyết giữ MAE
ngoài mẫu tốt nhất. Theo đăng ký: không đổi bộ chốt.

---

## Ablation 8 feature core theo MAE / MSE / RMSE / DA (vòng 37)

`experiments/ablation_core.py`. Mô hình M2 chốt, log return 1 ngày, 2009–10/2026 (4.471 phiên), dữ liệu đã sửa.
Đầy đủ: MAE 0,7741%, MSE 1,2319 %², RMSE 1,1099%, DA 52,00% ("luôn tăng" 52,74%).

```
BO tung feature   MAE %   MSE %^2  RMSE %   DA %   doi MAE   p      (doi > 0 = bo di thi TE hon = feature co ich)
ret_lag_1         .7754   1.2331   1.1105   51.69  +0.17%   .034   (Holm .27)
vol_20            .7750   1.2341   1.1109   52.00  +0.12%   .14
dxy_ret_5         .7747   1.2325   1.1102   52.49  +0.08%   .28
mom_5             .7743   1.2318   1.1099   52.00  +0.02%   .50
real_yield_diff_5 .7741   1.2322   1.1100   52.52   0.00%   .97
ret_lag_2         .7740   1.2315   1.1097   52.02  -0.01%   .80
vol_ratio_5_20    .7738   1.2320   1.1099   52.54  -0.04%   .44
dist_ma_20        .7737   1.2308   1.1094   52.18  -0.04%   .067
THEM tung ung vien (13): MAE doi -0.01% .. +0.07%, MSE -0.02% .. +0.12%, DA -0.13 .. +0.60 diem; moi Holm = 1.0
```

Mọi feature, bỏ hay thêm, chỉ xê dịch kết quả ở mức nhiễu (≤ 0,17% MAE, ≤ 0,6 điểm DA); không gì có ý nghĩa sau Holm.

**Sự cố môi trường (phát hiện khi chạy vòng này):** ngày 29/10 một lần cài đặt khác hạ scikit-learn 1.9.0 → 1.5.2.
CapyMOA truyền bước tối đa của PassiveAggressive qua `eta0` (cách của scikit-learn ≥ 1.8); bản 1.5.2 cố định C = 1,0 →
bước lớn gấp 1.000 lần, M2 phân kỳ (MAE 1,84%) mà không báo lỗi. Đã sửa tương thích trong `learners/online.py` và thêm
`tests/test_learners.py`; dự báo M2 trùng bản cũ tới 10⁻¹⁶. Chỉ mô phỏng theo M2 bị ảnh hưởng (đã chạy lại); các vòng
trước 29/10 chạy trên 1.9.0, vòng 36 không dùng PassiveAggressive (chạy lại: trùng khớp).

---

## Giá trị kinh tế: mô phỏng đầu tư (vòng 36 và mô phỏng theo M2)

Theo **dấu dự báo của M2** (`experiments/backtest_m2.py`, GLD, phí 0,02%; M2 báo "tăng" 88% số phiên): 2009–2026 mua-giữ
10.000 → 45.175 USD; chỉ mua khi báo tăng → 29.458; mua/bán khống theo dấu → 17.917. 6 tháng cuối: −14,0% / −15,6% / −17,7%.
Khớp kết luận M2 không đoán được hướng. *(Bản đầu của mô phỏng này — 12.129 / 2.526 — chạy trên môi trường lỗi
scikit-learn 1.5.2, xem vòng 37; đã chạy lại.)*

**Điều chỉnh vốn theo biến động** (vòng 36, `experiments/vol_managed.py`; Fleming, Kirby & Ostdiek 2001; Moreira & Muir
2017) — không đoán hướng, tỉ trọng vàng = min(1,5; biến động mục tiêu / biến động HG dự báo):

```
2010 -> 10/2026 (4219 phien)      %/nam   Sharpe   sut giam   10.000 USD   ty trong TB
Nham bien dong theo HG (CHINH)     8.66    0.467    -56.3%      40,193        1.21
Nghich phuong sai theo HG          9.53    0.464    -65.7%      45,932        1.45
Nham bien dong theo sd20           8.35    0.440    -56.4%      38,309        1.23
Mua va giu                         7.85    0.444    -45.6%      35,419        1.00
6 thang cuoi: HG 9,052 (sut giam -13.5%) | nghich phuong sai 9,332 (-10.0%) | mua-giu 8,671 (-18.2%)
```

Theo đăng ký: **không đạt** — Sharpe cao hơn nhưng không có ý nghĩa (p = 0,35), sụt giảm lớn hơn vì tỉ trọng trung bình
1,21. HG nhỉnh hơn ước lượng thô sd20 (Sharpe 0,467 so với 0,440, p = 0,24). Trong 6 tháng cuối (vàng giảm mạnh) điều chỉnh
theo biến động giảm lỗ rõ, nhưng 128 phiên quá ngắn để kết luận.

---

## Kiểm toán dữ liệu lần 2: chất lượng, phụ thuộc giữa feature, rò rỉ (27/10)

`experiments/data_audit.py` (không phải thí nghiệm mô hình).

- **Phủ dữ liệu:** 5.971 phiên, 01/2003–10/2026, 248–253 phiên/năm, khoảng trống dài nhất 5 ngày.
- **Ngoại lai:** 13 phiên có |r| > 5σ, đều là sự kiện thật (2008, 04/2013, 03/2020…). Phiên 30/01/2026 (−11,4%) được
  GLD xác nhận (−10,8%). Bạc −37,6% (log) hiện ở dòng 02/02/2026 vì cột `silver` lùi 1 ngày; trên dữ liệu thô nó là
  30/01/2026, cùng phiên vàng −11,4% — khớp, không phải lỗi.
- **Trường thừa:** `breakeven` = `nominal_10y` − `real_yield` đúng tuyệt đối (T10YIE được FRED định nghĩa như vậy);
  `gpr_threat`, `gpr_act` tương quan 0,89 / 0,81 với `gpr`. GPR = 0 ở phiên 10/02/2025 (nguồn ghi 0 ngày
  09/02/2025, nhiều khả năng là thiếu dữ liệu tại nguồn).
- **Nối hợp đồng GC=F không điều chỉnh (phát hiện mới):** đối chiếu với GLD (giá giao ngay, không roll), chênh lệch
  lợi suất dồn vào 3 phiên đầu các tháng giao hàng (2, 4, 6, 8, 10, 12). Từ 2022 (lãi suất cao) mỗi lần đổi hợp đồng
  giá "nhảy" ~+0,5% (carry TB 0,78%), cộng lại +2,7% đến +5,6%/năm, bù bằng phần trôi âm giữa các lần roll. Tức là
  ~6 phiên/năm có lợi suất không ai kiếm được. Cách sửa: chuỗi liên tục điều chỉnh (cần giá từng hợp đồng), giá giao
  ngay (LBMA, có bản quyền) hoặc đánh dấu/loại phiên roll.
- **Phụ thuộc giữa feature:** 8 feature core — số điều kiện 3,5, VIF lớn nhất 3,1 (mom_5), cặp mạnh nhất
  mom_5 ~ dist_ma_20 +0,76 → thấp. 22 feature module-1 — VIF tới 11,0 (fed_funds_rate), tips_real_yield ~ fed_funds_rate
  +0,92 → cao; ảnh hưởng độ ổn định trọng số và phân bổ SHAP, không gây rò rỉ.
- **Rò rỉ:** 13/13 test pass; |tương quan| giữa mỗi feature core ngày t và lợi suất cần dự báo ≤ 0,025. Lưu ý duy nhất
  ở dữ liệu module-1: `vix_change_24h` tương quan −0,062 với lợi suất ngày cần dự báo nhưng −0,003 một ngày sau — dấu
  vết giờ chốt lệch (VIX chốt sau vàng), không phải rò rỉ đúng nghĩa; module-3 lùi các chuỗi này 1 ngày.

---

## Mọi mô hình, từng mốc chia, trên dữ liệu module-2 (vòng 35)

Mỗi fold của TimeSeriesSplit là một **mốc chia** riêng (train = mọi ngày trước mốc, test = fold đó, 363 phiên). Ngoài 6
mô hình module-2, **mọi cấu hình module-3 chạy trên chính 22 feature module-1** bằng vòng lặp prequential của dự án (bộ tạo
feature chỉ đọc cột có sẵn): B2, M1a, M1b@k (khởi động lạnh tại mốc), M2@k (seed trên dữ liệu trước mốc rồi online), M3,
POOL, RF-OL, RF-CL. Kết quả ghi file mới. `experiments/module2_folds.py`.

```
Gop 5 moc (1814 phien; luon tang 54.24%)      MAE %   MSE %^2  RMSE %  MAE USD  DA %   moc MAE<B0  moc DA>luon tang
M2 pretrain 2017      (du lieu module-3)      .8283   1.4020   1.1840  21.88    53.97      3            3
M2 pretrain 2009      (du lieu module-3)      .8291   1.4028   1.1844  21.89    52.98      3            1
B0 (= luon tang ve DA)                        .8300   1.4018   1.1840  21.94    54.24      -            -
POOL                  (22 feature module-1)   .8311   1.4047   1.1852  21.94    54.24      2            3
M1b@k / M1a / M3      (22 feature module-1)   .8312-.8325                       52.3-52.8  1-2          0-1
RF-CL / RF-OL         (22 feature module-1)   .8390 / .8413                     52.4       0            1
M2@k                  (22 feature module-1)   .8460   1.4515   1.2048  22.17    53.75      2            3
AdaBoost / LightGBM / XGBoost   (module-2)    .8481 / .8529 / .8671             52.6-53.5  0-1          1-2
B2                    (22 feature module-1)   .8815
RandomForest / LinearRegression / GB (module-2)  .8947 / .9048 / 1.0089        51.2-52.6  0-1          1
```

Kết luận vòng 34 **không phụ thuộc mốc chia**: module-3 (kể cả khi chạy trên dữ liệu module-2) xếp trên module-2 ở gộp và
ở đa số mốc; mọi mô hình module-2 kém B0 có ý nghĩa khi gộp (p ≤ 0,002). Không cấu hình nào thắng B0 hay "luôn tăng" ổn
định qua các mốc. Mốc 4 (11/2023–05/2025, vàng tăng mạnh) là ngoại lệ: gần như mọi mô hình thắng B0 về MAE và M2@k đạt
DA 59,8% (luôn tăng 58,1%). M2@k ở mốc 1 (seed trên ~1 năm dữ liệu) tệ nhất (0,917) — seed trên quá ít dữ liệu có hại.

---

## Mô hình module-2 so với mô hình hiện tại, trên dữ liệu của module-2 (vòng 34)

Module-2 (nhánh `fix/module1-module2-compatibility`, commit 6fa4144) huấn luyện 6 mô hình theo lô — Linear Regression,
Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM — trên bộ đặc trưng của module-1 (22 feature, lợi suất
đơn phiên sau, từ 2018), TimeSeriesSplit 5 fold. File parquet của module-1 không có trong repo nên được **dựng lại
đúng công thức của module-1** từ dữ liệu thô cùng nguồn (khác biệt bắt buộc: FEDFUNDS = TB tháng của EFFR; 3 cột tin
tức = 0 như module-1 khi chưa backfill; CPI YoY tính trên chuỗi đầy đủ). Tham số mô hình chép nguyên từ module-2.
`experiments/module2_vs_current.py`. Chấm trên cùng 1.815 ngày test (hợp 5 fold, 07/2019–10/2026; "luôn tăng" 54,27%).

```
                     MAE %    DA %    MAE so voi M2 hien tai
M2 (hien tai)        .8296    53.00   --
B0 (TB lich su)      .8307    54.27   +0.13%  (p=.57)
ONL-22               .8458    52.29   +1.95%  (p=.012)   <- cach hoc online cua M2 tren 22 feature module-1
AdaBoost             .8488    53.50   +2.31%  (p=.0015)  <- tot nhat cua module-2
LightGBM             .8537    52.56   +2.90%
XGBoost              .8678    52.89   +4.60%
RandomForest         .8953    51.18   +7.91%
LinearRegression     .9054    52.62   +9.14%
GradientBoosting    1.0094    51.79  +21.67%             (p < .0001 cho moi dong tu XGBoost tro xuong)
```

Bảng đầy đủ (cùng 1.815 ngày; USD = sai số của giá suy ra, P_t × sai số lợi suất; thêm 2 mô hình module-3 từ vòng
31/33, dự báo có sẵn):

```
                    MAE %   MSE %^2  RMSE %   MAE USD  RMSE USD   DA %
B0 (= luon tang)    .8307   1.4031   1.1845   21.97    38.20      54.27
M2 pretrain 2017    .8289   1.4031   1.1845   21.91    38.18      53.99   <- module-3
M2 (hien tai)       .8296   1.4039   1.1849   21.92    38.16      53.00   <- module-3
RF-OL (ARF)         .8360   1.4260   1.1942   22.10    38.56      52.29   <- module-3
ONL-22              .8458   1.4417   1.2007   22.35    38.78      52.29   <- module-3 (22 feature module-1)
AdaBoost            .8488   1.4341   1.1976   22.37    38.17      53.50   <- module-2 tot nhat
LightGBM            .8537   1.4499   1.2041   22.63    38.61      52.56
XGBoost             .8678   1.4761   1.2150   23.01    38.85      52.89
RandomForest        .8953   1.5513   1.2455   23.67    39.87      51.18
LinearRegression    .9054   1.5892   1.2606   23.37    38.80      52.62
GradientBoosting   1.0094   1.9575   1.3991   27.12    46.12      51.79
```

AdaBoost so với M2 hiện tại: MAE +2,31% (p = 0,0015), MSE +2,16% (p = 0,20), DA 53,50% so với 53,00% (p = 0,74) — tức
chỉ MAE kém có ý nghĩa, MSE và DA không phân biệt được. Không mô hình nào (cả hai module) hơn "luôn tăng" về DA.

Cả 6 mô hình module-2 **kém trung bình lịch sử** (p ≤ 0,002) và kém M2 hiện tại, dù chúng còn được thấy giá DXY/
S&P/VIX/dầu **cùng ngày** (lợi thế giờ chốt) mà M2 không có. Vì sao — ba chẩn đoán:

1. **Feature dạng mức** (tỉ số vàng/bạc, lợi suất thực, độ dốc đường cong, CPI, Fed funds, RSI, MACD theo USD,
   biến động 30 ngày): bỏ 8 feature này, MAE của mọi mô hình giảm (LR 0,905 → 0,844; GB 1,009 → 0,877).
2. **Quá phức tạp so với ~1.800 mẫu**: cây nông, ít cây → RF 0,895 → 0,831 (≈ B0), GB 1,009 → 0,837.
3. **Học nhiễu**: 4/6 mô hình **tốt hơn khi học nhãn bị xáo trộn** (RF 0,873 so với 0,895 khi học nhãn thật).

Dữ liệu module-1 không phải nguyên nhân chính: cùng 22 feature đó, cách học online của M2 (chuẩn hoá nhân quả,
nhãn chia vol20, PassiveAggressive) đạt 0,8458 — tốt hơn mọi mô hình module-2 — nhưng vẫn kém 8 feature core
(+1,95%, p = 0,012). Cách module-2 tự báo cáo (trung bình fold, không có baseline) cho DA 51–53,5% trông "ổn", trong
khi "luôn tăng" được 54,27%.

---

## Pretrain đến hết 2017, online từ 2018 (vòng 33)

Theo yêu cầu: pretrain 2003–2017 thay vì 2003–2008, online từ 2018; so với bản hiện tại trên **cùng** 2018–2026,
đoán hướng **mọi ngày**. Dữ liệu ban đầu. `experiments/pretrain_2017.py`. (Cửa sổ 2018–2026 đã được xem ở vòng 32
— đây là so sánh thiết kế, không phải tập test mới.)

```
          MAE %   DA %    doan tang   p DA vs "luon tang"
B0        .7688   53.76   100%        --          ("luon tang" = 53.76%)
M2-P08    .7679   52.13    84%        .98
M2-P17    .7673   53.44    90%        .70
RF-P08    .7746   51.22    59%        .97
RF-P17    .7751   52.35    60%        .86
```

M2-P17 hơn M2-P08 về DA +1,3 điểm (p = 0,014) nhưng chỉ vì nó đoán "tăng" nhiều hơn (84% → 90% số ngày), nên DA tiến
về mức "luôn tăng" — **không vượt** (53,44% < 53,76%). MAE không đổi (p = 0,19). Với cả giai đoạn từ 2003 (học online
thuần M1a, chấm được từ 2003): "luôn tăng" 52,75%, M1a 52,15%.

---

## Dự báo hướng có chọn lọc — log return ngày (vòng 32)

Câu hỏi: những ngày tín hiệu **mạnh nhất** có đoán hướng tốt hơn không? Mô hình chỉ dự báo khi |tín hiệu| vượt phân vị
q của |tín hiệu| các ngày trước đó (nhân quả), bỏ qua các ngày còn lại. Tín hiệu có sẵn, không huấn luyện lại: M2, RF-OL
(vòng 31), ENS = z(M2) + z(RF), TR = TB trượt 504 phiên; đều chia vol20. Dữ liệu ban đầu.
`experiments/selective_direction.py`.

**Tối ưu đúng cách:** 16 cấu hình (4 tín hiệu × độ phủ 100/50/30/20%) chỉ được so trên **vàng 2010–2017**; chọn
theo cận dưới Wilson 95% của DA → **ENS, q = 0,8** (DA 62,0%, 187 ngày). Kiểm **một lần** trên vàng 2018–2026 và
10 tài sản của vòng 29. Mốc: luật "luôn theo chiều đa số" trên mọi ngày cùng giai đoạn.

```
                          ngay chon (do phu)   DA       moc da so   p       'luon tang' tren ngay chon
(a) vang 2018 -> 2026     300 (13.6%)          60.33%   53.76%      .013    58.67%
    bac                   479 (11.4%)          59.08%   51.86%      .0009
    9 tai san con lai     612-1174             48.8-52.9%           >= .10
(b) gop 10 tai san        8247                 51.32%   51.30%      .49
```

**Theo đăng ký: KHÔNG ĐẠT** (cần cả (a) và (b)). Nhưng trên **vàng**, chọn lọc giữ được ngoài mẫu theo thời gian:
**60,3% trên ~34 ngày/năm** (p = 0,013), và **bạc** cũng vậy (59,1%, p = 0,0009); không tổng quát sang kim loại công
nghiệp, năng lượng, nông sản. Phần lớn lợi thế là **bắt thời điểm**: vào ngày tín hiệu tăng mạnh, vàng tăng 58,7%
số lần so với 53,8% bình thường. Giả thuyết "chỉ kim loại quý" đặt ra **sau** khi xem, cần dữ liệu mới để khẳng định.
Không tối ưu thêm trên 2018–2026 — làm vậy là dùng tập test để chọn.

**Nếu phải đoán MỌI ngày** (sau đăng ký, theo yêu cầu): ngày tín hiệu mạnh theo ENS, ngày khác theo dấu B0. Vàng 2018–2026:
**53,98%** vs "luôn tăng" 53,76% (p = 0,18); vàng 2010–2017: 51,15% vs 51,20%; gộp 10 tài sản 50,25% vs 50,22%. Tức là
khi đoán mọi ngày, DA bằng tỷ lệ ngày tăng của giai đoạn — 54% ở 2018–2026 là do vàng tăng mạnh, không phải kỹ năng.
Phần chọn lọc chỉ còn giá trị như **mức tự tin** đi kèm dự báo hằng ngày.

---

## Random forest cho học online và continual learning (vòng 31)

Thay learner tuyến tính bằng **Adaptive Random Forest** (ARF-Reg, Gomes et al. 2018 — mỗi cây có ADWIN
riêng và cây nền thay thế khi cây drift), giữ nguyên mọi thứ khác (chuẩn hoá nhân quả, bộ điều khiển drift,
hiệu chỉnh co của nhiệm vụ, cửa sổ đánh giá). Tham số ARF có sẵn trong config (10 cây, grace 400,
split confidence 0,001), không tinh chỉnh lại. `experiments/rf_online_continual.py`.

Thiết kế như M2: **pretrain 2003–2008, online từ 2009**. Rừng không có vector trọng số để "seed", nên pretrain
theo cách chuẩn của cây Hoeffding: cho ARF học một lượt ma trận pretrain của M2 (cùng chuẩn hoá, cùng nhãn) theo
thứ tự thời gian. Từ 2009 mới học online, bật bộ điều khiển drift và hiệu chỉnh co.

- **RF-OL**: ARF đã pretrain, học online từ 2009.
- **RF-CL**: continual learner của dự án với ARF bên trong, pretrain qua chính learner đó (2003–2008 = segment 0
  của replay buffer). Từ 2009: drift xác nhận → ARF ứng viên học theo dòng trên replay (regime cũ trước) rồi 500
  mẫu gần nhất, shadow 20 phiên, cửa kiểm 2% / 5% (`ContinualLearner(candidate_builder=...)`).

*Lần chạy đầu cho cả hai học và phát hiện drift ngay từ 2003 (đường M1a) — không đúng thiết kế M2, người dùng chỉ
ra; đã sửa và chạy lại, cả hai lần đều trong `results/preregistration.log`. Bảng dưới là bản đã sửa.*

```
                       MAE        x B0            x mo hinh chot     R2
Log return (%)  B0     .7748
                M2     .7741      0.9990          --
                RF-OL  .7804      1.0072 (p=.011) 1.0082 (p=.008)   seed 2/3: 1.0144 / 1.0113 x M2
Bien dong h=5   B0     .3895
                HG     .3606      0.9259          --                .150
                RF-OL  .3684      0.9458 (p<.0001) 1.0214 (p=.024) .091   seed 2/3: 1.0079 (p=.36) / 1.0122 (p=.16) x HG
                RF 31 feature .3857 0.9903        1.0696            .012
```

Đọc: trên **biến động**, RF học online dự báo được thật (hơn B0 5,4%, R² 9–11%) nhưng kém HAR+GVZ tuyến tính
0,8–2,1% (seed 1 có ý nghĩa, seed 2–3 thì không); đưa cho RF cả 31 feature của M2 thì tệ hơn nhiều (cây tốn mẫu cho
feature nhiễu). Trên **log return**, RF kém cả trung bình lịch sử lẫn M2 có ý nghĩa ở cả 3 seed. Theo đúng chữ quy
tắc đăng ký, seed 1 return "ngang" M2 (kém 0,82% ≤ ngưỡng 1%) — ngưỡng 1% đặt quá rộng cho log return, ghi nhận sau
khi xem. DA 53,6% của seed 1 không lặp lại ở seed 2–3 (51,2–51,4%).
**Continual learning (từ 2009):** 1–4 drift xác nhận mỗi lần chạy, drift đầu tiên **17/10/2011** (sau đỉnh vàng
09/2011, đầu thị trường giảm) ở 6/7 lần chạy. Cửa kiểm loại phần lớn ứng viên RF (promote 0–1/1–4); cả 3 lần
promote đều làm MAE tệ hơn RF-OL 0,2–0,7%. Cơ chế CL không giúp RF. Cấu hình chốt **chưa đổi** (người dùng quyết).

---

## 15 yếu tố kinh tế + 4 nguồn mới cho log return ngày (vòng 30) — ÂM

Câu hỏi: M2 có dự báo được log return 1 ngày khi được thấy các **yếu tố kinh tế** thay vì giá quá khứ của vàng?
15 feature chọn **trước khi xem kết quả** theo các kênh văn liệu nêu (WGC GRAM + định vị đầu cơ, cầu ETF,
chính sách), trong đó 4 từ nguồn mới thêm cho vòng này (`data_io/drivers.py`, lùi theo giờ công bố):

```
8 yeu to   real_yield_diff_5, dxy_ret_5, vix_diff_5, gpr_ratio_30, breakeven_diff_5, nominal_2y_diff_5, sp500_ret_5, mom_20
4 moi      gldf_level   (thay doi log 5 phien cua tan vang GLD -- SPDR, lui 1 ngay)
           cftcn_level  ((NC long - NC short)/OI, CFTC COT COMEX gold 088691 -- lui 7 ngay)
           epu_log_ratio_30 (ln EPU / TB 30 phien -- Baker-Bloom-Davis, lui 1 ngay)
           effr_diff_20 (thay doi EFFR 20 phien -- NY Fed, lui 1 ngay)
3 san co   vix_level, yield_curve_slope, cpi_ret_252
```

Feature engineering: mọi input không thứ nguyên (log change, hiệu, tỷ số); chuẩn hoá nhân quả của pipeline
(TB/độ lệch mở rộng, biến đổi trước rồi cập nhật), cắt ±3σ; nhãn chia vol20. M2 giữ nguyên tham số.
`experiments/driver_features.py`, 4.471 phiên 2009–10/2026:

```
          MAE%    RMSE%   R2oos%   DA%    MAE USD | DM MAE p vs B0   CW p
B0       .7748   1.1085    0.00   52.74   14.64
M2-core  .7741   1.1099   -0.25   52.00   14.62   | .51              .13
M2-D8    .7774   1.1120   -0.63   52.20   14.67   | .020 (te hon)    .50
M2-D11   .7779   1.1116   -0.56   52.16   14.67   | .020 (te hon)    .23
M2-D15   .7798   1.1122   -0.66   50.91   14.70   | .001 (te hon)    .12
```

**CHÍNH không đạt** — ngược lại, D15 **kém** B0 0,64% MAE (p=0,001). 4 nguồn mới (D15 vs D11): MAE −0,24%
(p=0,041) — không giúp. Không arm nào hơn "luôn tăng" về DA. Ablation bỏ từng feature: không feature nào có
ích có ý nghĩa (Holm ≥ 0,06); bỏ phần lớn feature làm MAE tốt lên — đúng chi phí k/n của ước lượng.

Vì sao — chẩn đoán `experiments/driver_timing.py` (OLS trong mẫu 2009–2026, 7 yếu tố thị trường):

```
R2 cung ngay          (yeu to ngay t   -> vang ngay t)  16.0%
R2 ngay hom sau       (yeu to ngay t-1 -> vang ngay t)   1.96%   <- phan lon do gio chot lech (vang 13:30 ET)
R2 thong tin pipeline (yeu to ngay t-2 -> vang ngay t)   0.22%
```

Các yếu tố **giải thích** vàng rất rõ trong cùng ngày (DXY tương quan −0,35, lợi suất thực −0,25) nhưng thị
trường hấp thụ chúng ngay trong ngày; sang ngày sau gần như không còn gì. Mô hình log return giữ M2-core (vòng 29).

---

## Chọn MỘT mô hình log return ngày (vòng 29)

Trên vàng các chỉ số bất đồng (M2 MAE thấp nhất, B0 RMSE thấp nhất, trend 2 năm DA cao nhất) và vàng
2009–2026 đã bị xem quá nhiều. Ứng viên cố định: B0, M2 (8 feature core), R504 (TB trượt 504 phiên); chọn
trên **10 tài sản chưa dùng** (bạc, bạch kim, palladium, đồng, WTI, khí, ngô, lúa mì, đậu tương, cà phê),
dữ liệu ban đầu. Quy tắc: DA gộp hơn B0 với p<0,05 (kiểm định dấu trên các ngày đoán khác hướng) VÀ MAE,
RMSE gộp không kém B0 quá 0,5%. `experiments/select_return_model.py`.

```
Gop 10 tai san (44.730 phien)   DA      vs B0 49.98%   MAE/B0   RMSE/B0
M2                              51.07%  p=.0001        1.0016   1.0037   -> DAT
R504                            50.91%  p=.0022        0.9927   0.9935   -> DAT
```

→ Theo đăng ký: **M2**. Hậu kiểm: chuỗi Yahoo của bạch kim/palladium đứng giá nhiều ngày 2008–2009 → vol20 ≈ 0
→ B0 (nhãn chia vol20) bùng nổ; bỏ 2 tài sản này vẫn ra M2 (DA 51,15% vs 49,85%, p<0,0001). Đọc đúng: M2 hơn
B0 ~1 điểm DA nhưng kém B0 0,2–0,4% về MAE/RMSE — **không mô hình nào dự báo được độ lớn log return tốt hơn
trung bình lịch sử**. Trên vàng (tham khảo): DA M2 52,00% < "luôn tăng" 52,76%.

---

## Xác nhận trên tài sản mới + mô hình biến động chốt (vòng 28) — ĐỔI CẤU HÌNH

Vòng 27 đã nhìn dữ liệu vàng 2011–2026, nên so lại HAR+GVZ với M2+GVZ trên đó không còn là phép thử mới.
Phép thử mới: hai tài sản có chỉ số biến động kỳ vọng riêng của CBOE — **bạc** (SI=F + VXSLV, đánh giá
2012–01/2022 vì VXSLV đứt 02/2022→05/2025) và **dầu WTI** (CL=F + OVX, 2011–2026). Giá gốc, không lùi
(vòng 4/19b dùng cột `silver` đã lùi 1 ngày → VIX cùng ngày với bạc, rò rỉ ~3 giờ; đã sửa ở đây).
`experiments/iv_confirm.py`.

```
                        HAR+IV vs HAR (MSE)   M2+IV vs M2 (MAE)    HAR+IV vs M2+IV (MSE)
bac  (2481 phien)       +8.4% (p=.0001)       +1.0% (p=.018)       +5.5% (p=.007)
dau  (3963 phien)       +8.8% (p<.0001)       +2.0% (p=.0001)      +14.4% (p<.0001)
```

**C1 đạt ở cả hai** → "biến động kỳ vọng giúp" tổng quát hoá. **C2 đạt ở cả hai** → theo đăng ký, mô hình
biến động của vàng đổi sang **HAR + GVZ học online bằng RLS** (`learners/har_online.py`; khi chưa đủ 250
nhãn có GVZ thì dùng HAR thuần học cùng cách). Bản online trùng OLS mở rộng đến 9,4·10⁻⁸. Config:
`tasks.volatility.chosen_model: har_iv_online` (xoá dòng này = quay lại M2).

Bảng chốt 2009–2026 (`experiments/final_metrics.py`, 4.467 phiên):

```
        MAE     RMSE    R2      x B1                    x B0
M2     .3657   .4729   .1039   0.9105 [0.884, 0.936]   0.9391
HG     .3606   .4607   .1496   0.8978 [0.864, 0.927]   0.9260
HG vs M2: MAE +1.40% (p=.20), MSE +5.10%  (chi bao cao; quyet dinh dua tren bac + dau)

Thuoc do ben (Patton 2011), thang phuong sai, hieu chinh muc nhan qua -- them 26/10:
        MSE x B1   MSE x B0   QLIKE x B1   QLIKE x B0      (moi p < .0001)
M2      0.7242     0.7304     0.8707       0.8690
HG      0.7119     0.7179     0.8307       0.8291
HG vs M2: MSE +1.70% (p=.66), QLIKE +4.60% (p=.053)
```

Theo Patton (2011), khi proxy biến động nhiễu chỉ MSE và QLIKE xếp hạng mô hình đúng; MAE trên log tỉ số thì không.
Trên hai thước đo bền này, kỹ năng của HG còn rõ hơn: sai số bình phương bằng 0,72 lần, QLIKE 0,83 lần baseline.

Đọc: trên dữ liệu ngày, mô hình tốt nhất cho biến động là mô hình **đơn giản nhất có đúng thông tin** —
HAR (trí nhớ biến động) + biến động kỳ vọng từ quyền chọn. SGD 31 feature (M2) không thêm được gì; RLS
giữ nguyên tính học online (chỉ lưu ma trận 6×6) và cho đúng nghiệm OLS.

---

## Kiểm toán dữ liệu + GVZ (vòng 27) — ĐỔI CẤU HÌNH

Bản cũ được lưu: tag git `truoc-vong-27`, `data/processed/v1_truoc_vong27/` (dữ liệu + config),
`results/v1_truoc_vong27/` (kết quả). Cấu hình cũ chạy lại được bằng `tasks.volatility.features: vol`
và bỏ khối `data.gvz`.

**Kiểm toán dữ liệu gốc** — đạt: 5.975 phiên, 248–253/năm, không có dòng cuối tuần; không thấy nhảy
giá ở 225 ngày chuyển hợp đồng (TB −0,06% vs +0,04%, p=0,19); các phiên cực trị khớp sự kiện thật.
Hai lỗi đã sửa (không phải thí nghiệm):

- **CPI rò rỉ ~4 tuần**: FRED đóng dấu CPI vào ngày đầu tháng tham chiếu, công bố ~ngày 10–15 tháng sau
  → lag 15 ngày là sai, sửa thành 45. Chỉ ảnh hưởng nhóm `m1_set` (kết quả vốn đã âm), không vào M2.
- **4 phiên không chốt giá** Yahoo vẫn ghi (2006-09-04, 2007-01-02, 2023-11-23, 2025-07-04): bỏ qua
  `data.drop_sessions`.

Chạy lại bảng chốt sau khi sửa: M2 biến động 0,9233 → 0,9233; return M2/B0 0,9990 → 0,9990 — không đổi.

**OHLC Yahoo (GC=F) bị LOẠI trước khi thử:** 735 phiên High=Low, 440 phiên OHLC tự mâu thuẫn (2003–2011);
biên độ Garman–Klass chỉ bằng 30–75% RV 5 phút Risk Lab đến 2020, chỉ từ 2021 mới khớp (tương quan 0,71–0,82).

**GVZ (đăng ký trước):** `experiments/gvz_volatility.py`. Hai input không thứ nguyên, lùi 1 ngày, = 0 trước
2009-09: `gvzr` = ln(GVZ/100/√252) − ln sd20 (kỳ vọng so với thực hiện), `gvzd` = thay đổi 5 phiên của ln GVZ.

```
Danh gia 2011-01 -> 2026-10, 3963 phien     MAE x B1
HAR-log                                     0.931
HAR-log + GVZ (OLS)                         0.892
M2-29 (cau hinh cu)                         0.922
M2-31 (+ GVZ)                               0.907
M2-31 vs M2-29     MAE +1.55% (p=.0002)  MSE +3.46% (p=.0001)  QLIKE +6.37% (p=.002)  -> DAT
HAR+GVZ vs HAR     MAE +4.15% (p=.0001)  MSE +9.56% (p<.0001)  QLIKE +10.27% (p=.0002)
M2-31 vs HAR+GVZ   MAE -1.70% (p=.14)    MSE -5.54% (p=.007)   QLIKE -4.27% (p=.07)
```

**Phán quyết theo đăng ký: ĐỔI** `tasks.volatility.features` sang `vol_gvz` (31 feature). Bảng chốt
toàn giai đoạn 2009–2026: **M2 0,9233 → 0,9105 vs B1** [0,8840; 0,9363], **0,9525 → 0,9391 vs B0**,
R² 7,5% → **10,4%**. HAR+GVZ (OLS) tốt hơn M2+GVZ — dùng nó làm cấu hình cần vòng đăng ký riêng
(bản online chính xác của nó là RLS trên cùng feature). Concept mới trong `module-2/config/concepts.yaml`:
*Option-Implied Volatility (M3 daily)*. Lựa chọn feature gom vào `features.online_features.feature_names_for`.

---

## Dữ liệu của văn liệu: RV 5 phút Risk Lab (vòng 21)

Đăng ký: `results/preregistration.log` (trước khi viết script). `experiments/literature_rv.py`
dùng biến động thực hiện 5 phút của vàng COMEX từ Risk Lab (D. Xiu) — nguồn của Gupta &
Pierdzioch (2022) — đến 26/05/2023 (nguồn dừng ở đó), GPR (Gkillas 2020) và chỉ số ngại rủi ro
BEX (Demirer 2019). Nhãn ln(trung bình phương sai h ngày tới), h = 1/5/22; đánh giá 2009 → 05/2023
(~3.540 phiên). Hai loss MSE (log) và QLIKE (hiệu chỉnh mức nhân quả như nhau cho mọi mô hình);
"thắng" chỉ khi p<0,05 trên cả hai.

```
giam loss so voi doi chung        h=1                   h=5                   h=22
HAR vs RW            MSE / QLIKE  +28.8% / +21.2% THANG  +16.4% / +8.3%(p=.10)  +17.1% / +16.2% THANG
HAR+GPR vs HAR                    -0.4% / -0.4%  THUA    ngang                  ngang
HAR+BEX vs HAR                    +1.4% / +1.1%  THANG   +1.0%(p=.08)/+1.6%     ngang
ONL (cong thuc M2) vs HAR         -5.6% / -5.9%  THUA    -6.0% / -8.5%  THUA    ngang
ONL+GPR+BEX vs ONL                ngang                  ngang                  ngang
MZ-R2 cua HAR (log)               0.58                   0.64                   0.56
```

- **Tái lập văn liệu:** HAR thắng random walk lớn (đúng như mọi bài). **GPR không tái lập**
  (Gkillas 2020) — còn hơi hại ở h=1. **BEX tái lập một phần** (Demirer 2019): có ý nghĩa ở h=1,
  ở h=5 chỉ một loss; độ lớn 1–1,6%, nhỏ hơn 2,6–4,0% của bài (bài chọn cửa sổ tốt nhất sau khi xem).
- **Phương pháp của dự án:** công thức M2 **thua HAR ~6%** ở h=1 và 5. Trên proxy 5 lợi suất ngày
  (vòng 20) chênh lệch này bị nhiễu che mất.

**Hậu kiểm (không đăng ký, không đổi cấu hình)** — `experiments/literature_rv_diagnose.py`:

```
MSE log so voi HAR             h=1      h=5
RLS, feature tho              0.00%    0.00%    <- hoc online bac 2 = HAR dung tuyet doi
RLS, chuan hoa co dinh        0.00%    0.00%
RLS, chuan hoa nhan qua      -6.1%    -5.9%    <- thu pham
M2,  chuan hoa co dinh       -1.3%    -1.6%    <- phan con lai do SGD bac 1
M2,  chuan hoa nhan qua      -5.6%    -6.0%
```

**Thủ phạm là chuẩn hoá nhân quả**, không phải học online: thống kê mở rộng trôi theo thời gian
(mức biến động thời sàn giao dịch, 2008, 2020) nên cùng một giá trị feature ánh xạ khác nhau qua
các năm và trọng số cũ lệch. RLS — thuật toán online chỉ giữ ma trận k×k, không lưu dữ liệu — trùng
HAR đến 0,00%. Đổi cấu hình (chuẩn hoá cố định / RLS) cần **vòng 22 có đăng ký**, kiểm trên cả nhãn
của dự án.

---

## Sửa chuẩn hoá (vòng 22)

Đăng ký trước 2 ứng viên và quy tắc chọn. `core/prequential.py` thêm `freeze_scaling_after`;
`learners/online.py` thêm `RLSLearner` (bình phương tối thiểu đệ quy, online, chỉ giữ ma trận k×k).
`experiments/fix_scaling.py`.

```
Bien dong h=5 (nhan cua du an), 4469 phien     MAE x B1   so voi M2 hien tai
M2 hien tai (chuan hoa nhan qua)                0.9233
A  M2 + chuan hoa dong bang tu 2009             0.9261     -0.30%  p=0.011 (Holm 0.022)  TE HON
B  RLS + chuan hoa dong bang                    0.9198     +0.38%  p=0.54                ngang
Phu: Risk Lab MSE log vs HAR  A -1.3% / -1.6% / +1.9%   B 0.00% (h = 1 / 5 / 22)
Phu: return h=1  A vs hien tai -0.005%, p=0.86
```

**Phán quyết: giữ nguyên.** Lỗi chuẩn hoá chỉ gây hại khi nhãn là *mức* (log phương sai trên
Risk Lab); nhãn *log tỉ số* của dự án đã tự chuẩn hoá theo biến động quá khứ nên chuẩn hoá nhân
quả không hại — đóng băng còn hại nhẹ (winsorize theo thống kê 2003–2008 cắt mất giá trị mới).
Bài học thiết kế: chuẩn hoá nhân quả phải đi cùng nhãn không thứ nguyên; với nhãn mức, dùng RLS.

---

## Kiến trúc M2 đầy đủ trên dữ liệu Risk Lab (vòng 24)

Vòng 21 chỉ chạy *công thức* M2 trên 3 input HAR. `experiments/m2_on_risklab.py` chạy M2 đúng như dự
án cấu hình (29 feature, SGD, Polyak 0,98, hiệu chuẩn 0,99, seed Huber, cảnh báo drift) trong vòng
prequential của dự án, trên nhãn dạng M2: ln(TB v tới h ngày) − ln(TB v 22 ngày qua), v = RV 5 phút
Risk Lab. Sai số bằng sai số trên nhãn vòng 21 → so trực tiếp. Khung ghép 5.012 phiên 2003-02 → 2023-05
(bỏ 90 ngày không có Risk Lab); đánh giá 2009 → 05/2023.

```
h=5           MSE     QLIKE   MSE/B1      so voi HAR (MSE / QLIKE)
HAR          .1528    .0962   .803
M2-29        .1641    .1008   .862        -7.4% (p=.010) / -4.8% (p=.16)  ngang (MSE thua)
M2-32        .1483    .0916   .779        +2.9% (p=.21)  / +4.7% (p=.13)  ngang
RLS-32       .1481    .0911   .778        +3.1% (p=.13)  / +5.3% (p=.048) ngang
M2-32 vs M2-29: +9.6% / +9.1%, p<.0001 -> feature RV giup M2 ro rang
h=1:  RLS-32 vs HAR +1.9% (p=.037) / +2.8% (p=.009) THANG; M2-32 ngang; M2-29 thua (-10.9% / -8.3%)
h=22: tat ca ngang HAR
```

**Tốt nhất (h=5, theo đăng ký): nhóm ngang nhau RLS-32 và M2-32** (p=0,92), cả hai hơn HAR ~3% nhưng
chưa có ý nghĩa — đúng khoảng 0–4% của văn liệu. Chỉ RLS-32 thắng HAR có ý nghĩa, ở h=1. Kiến trúc M2
giữ được trên dữ liệu sạch **khi có input sạch**; với 29 feature từ lợi suất ngày thì kém HAR. Không đổi
cấu hình dự án (Risk Lab dừng 05/2023, không dùng được cho dự báo hiện tại).

---

## Đối đầu Gupta & Pierdzioch 2022 (vòng 25)

Bài duy nhất trong văn liệu uy tín dùng đúng nguồn Risk Lab. Thiết kế của bài: HAR trên **mức** vol,
RV_w = TB t−5..t−1, RV_m = TB t−22..t−1, nhãn h>1 = TB h ngày tới, OLS **cửa sổ trượt 250 ngày**,
2000-01-05 → 2019-11-27. `experiments/vs_gupta_pierdzioch.py` (cột 5 phút; `--column qmle` hậu kiểm).

**Phần A — tái lập số của bài (Bảng 1, vàng, HAR + 5 biến khí hậu: adj R² 0,522 / 0,705 / 0,703):**
cột 5 phút cho 0,457 / 0,648 / 0,674 — lệch > 0,05 theo đăng ký. Hậu kiểm: cột **QMLE** cho
0,542 / 0,708 / 0,724, khớp trong 0,02 → bài nhiều khả năng dùng cột QMLE (không phải dữ liệu đổi).

**Phần B — đối đầu trên nhãn và loss của bài** (2009-01 → 2019-11, ~2.718 phiên; mọi dự báo nhân cùng
một hệ số mức nhân quả; MSE so với HAR trượt 250 của bài):

```
                         cot 5 phut                        cot QMLE (hau kiem)
                    h=1           h=5           h=22        h=1        h=5            h=22
HAR mo rong     +3.7% THANG   +14.4% THANG   +32.9%     +2.1%     +14.3% THANG   +33.4%
HAR-log         +2.1%         +12.0% THANG   +31.6%     -3.0%     +10.4%         +32.8%
M2-32           +2.3%         +13.7% (p=.06) +28.3%     -0.8%     +13.6% (p=.06) +28.9%
RLS-32          +4.0% THANG   +15.5% THANG   +34.1%     +1.0%     +15.6% THANG   +34.9%
(h=22: p .07-.12, ngang theo quy tac)
```

**Phán quyết:** RLS-32 thắng benchmark của bài có ý nghĩa ở h=5 trên cả hai cột (và h=1 với cột 5 phút);
M2-32 hơn ~13,6% nhưng p≈0,06. **Phần lớn lợi thế đến từ cửa sổ mở rộng** — HAR mở rộng đơn thuần đã
hơn bài 14% ở h=5 và ~33% ở h=22: cửa sổ trượt 250 ngày của bài vứt dữ liệu cũ, đúng cơ chế quên vòng 9b.
So với HAR mở rộng, RLS-32 chỉ hơn thêm ~1,5% (h=5). Bảng 2 của bài (biến khí hậu giúp ở h=22) **chưa tái
lập** được vì file biến khí hậu (Faccini, OneDrive) không tải tự động được.

---

## Tái lập VRP của Nguyen, Prokopczuk & Wese Simen 2019 (vòng 23)

Kết quả lợi suất dương mạnh nhất tìm được trong văn liệu uy tín (JIMF): VRP + LJP của vàng dự báo
lợi suất tháng, R²oos +2,5% (1 tháng) đến +12,8% (24 tháng), mẫu 1996–2015. Bản miễn phí:
VRP = GVZ²/12 − tổng bình phương lợi suất ngày trong tháng; GVZ lấy từ file gốc của CBOE
(FRED không truy cập được — sai lệch dữ liệu đã ghi vào log TRƯỚC khi chạy). Không có LJP.
`experiments/replicate_vrp.py`.

```
205 thang 2009-09 -> 2026-09, OOS 2014-09 -> 2026-08, cua so mo rong, 60 thang dau
h (thang)      1        3        6        12
R2oos       -0.66%   -4.20%   -3.74%   -7.86%
CW p         0.67     0.92     0.89     0.996
He so VRP toan mau h=1: -2.76 (bai bao +0.45)
```

**Không tái lập (0/3 kỳ hạn).** Giới hạn: thiếu LJP; GVZ là quyền chọn GLD chứ không phải COMEX;
GC=F không điều chỉnh roll. Nhưng chiều của kết quả rõ ràng: trên giai đoạn sau bài báo, VRP không
giúp dự báo lợi suất vàng tốt hơn trung bình lịch sử.

---

## Đối chiếu với 10 bài báo tham khảo (không phải vòng thí nghiệm)

`experiments/compare_papers.py` dựng lại giai đoạn test của từng bài trong
`docs/Report - KhanhDQ/Tài liệu tham khảo` trên dữ liệu COMEX, rồi tính naive
(giá mai = giá nay) và M2 quy ra giá ở đúng giai đoạn đó. Không có tiêu chí
đăng ký vì không chọn mô hình nào — chỉ đặt số đã công bố cạnh naive.

- 5 bài so được cùng thang đo: mô hình tốt nhất của bài **kém naive 1,2–9,5 lần**
  (vd. CNN-Bi-LSTM PLOS ONE 2024: RMSE 34,87 vs naive 14,93; LSTM+sentiment
  2025: MAPE 1,51% vs naive 0,73% trên chính 38 phiên test của bài).
- R² trên giá của các bài (0,91–0,989) đều thấp hơn R² của naive (0,9945–0,9963).
- Bài phân loại hướng duy nhất chia theo thời gian: mô hình tốt nhất = luôn đoán
  Tăng (MCC 0, AUC 0,5); cùng nhãn trên USD: luôn Tăng 0,591, M2 0,581.
- Hồi quy cùng ngày + chia ngẫu nhiên tái tạo được R² 0,990; chia theo thời gian −0,71.
- M2 ngang naive ở mọi giai đoạn (chênh < 3%).

Phân tích từng bài: `docs/Report - KhanhDQ/sosanh-ketqua-voi-paper.txt`.

---

## Độ bền theo seed (vòng 12)

Đăng ký `fbb5506` 01:11:08. M3 và POOL có thành phần ngẫu nhiên; mọi số trước đây là 1 seed.

```
               M1a (tat dinh)   M3 qua 5 seed            POOL qua 5 seed
bien dong        0.9332        0.9367 x4, 0.9611 x1     0.9403 - 0.9442
return h=1       0.9977        0.9977 x4, 1.0011 x1     0.9977 - 0.9989
thang M1a:                       0/5 ca hai task          0/5 ca hai task
```
**BỀN:** không cải thiện M1a ở seed nào. Và M3 có **đuôi rủi ro**: ở 1/5 seed
mỗi task, cửa kiểm thăng hạng một model tồi (biến động 0,9611; return 1,0011 —
tệ hơn baseline). Cơ chế continual không bao giờ giúp, thỉnh thoảng gây hại.

---

## Những lỗi của chính tôi mà quy trình bắt được

| Lỗi | Bắt ở đâu |
|---|---|
| Nhóm C (phản hồi drift) đo bằng đường có bộ nhớ 200 phiên → luôn ra 0 | tự kiểm metrics |
| `mean_recovery` loại bỏ các mốc không phục hồi → B2 trông như M1a | tự kiểm metrics |
| Christoffersen ra p=0,0000 cho mọi cấu hình do nhãn gối nhau | dự báo mật độ |
| "M3 giảm forgetting 8%" — không có CI, sau bootstrap p=0,684 | ma trận 8×8 |
| Chọn "best" theo MAE nên kiểm nhầm model | vòng 1 |
| Ngưỡng tercile lấy từ lịch sử dự báo (2009) thay vì RV ngày (2003) | vòng 3 |
| WTI giá âm 4/2020 → bị loại khỏi holdout, lẽ ra phải lường trước | vòng 4 |
| Nghi LIB thắng nhờ bỏ reset Polyak — sai, nhánh đối chứng bác bỏ | vòng 6b |
| Kể câu chuyện "vàng gọi lại model 2011" như bằng chứng — nhân rộng đi ngược | vòng 8 |
| "Online là lời giải cho quên" — sai, quên do cửa sổ cứng | vòng 9b |
| "Kết luận vững duy nhất của task return" trong file gửi thầy — artefact cửa sổ 2 năm | vòng 13 |
| Đọc nhanh vòng 14 là "CLS thắng" — thực ra bằng thành phần tốt hơn | vòng 14 |
| Gộp đóng góp theo concept bằng `Σ\|·\|` — đưa concept nhiều feature lên đầu | vòng 18b |
| 8 feature HAR/semivol chưa có concept (vi phạm `AGENTS.md` từ phiên trước) | vòng 18 |
| Nghi module-2 dính lỗi gộp — kiểm code thì họ làm đúng | vòng 18b |
| "R² 13,1%, lấy được 1/4 tín hiệu" — đo so với dự báo 0; so với trung bình là 6,7%, ~1/8 | bảng chốt M2 |
| Siêu tham số chọn trên cấu hình cũ (21 feature, không hiệu chuẩn) rồi giữ nguyên | vòng 19 |
| Cột `mae_bps` hiện trên task biến động (nổ tới 2,66 tỷ) | vòng 19 |

---

## Tái lập

```bash
python experiments/drift_baseline.py           # vong 1b
python experiments/beat_the_mean.py            # vong 2
python experiments/where_is_the_signal.py      # vong 3
python experiments/holdout_assets.py           # vong 4
python experiments/forecast_vol_gate.py        # vong 5
python experiments/regime_library.py           # vong 6
python experiments/regime_library_control.py   # vong 6b
python experiments/regime_library_periodic.py  # vong 7
python experiments/regime_library_replicate.py # vong 8
python experiments/forgetting_mechanism.py     # vong 9
python experiments/forgetting_window.py        # vong 9b
python experiments/h2_volatility.py            # vong 10
python experiments/cost_frontier.py            # vong 11 (+ hinh G3)
python experiments/seed_robustness.py          # vong 12
python experiments/h2_return.py                # vong 13
python experiments/complementary.py            # vong 14
python experiments/autumn_effect.py            # vong 15
python experiments/drift_damage.py             # vong 16
python experiments/offline_vs_online.py        # vong 17
python experiments/explain_regimes.py          # vong 18 / 18c (+ hinh)
python experiments/explain_ablation.py         # vong 18b
python experiments/final_metrics.py            # bang chot M2, ca B1 lan B0
python experiments/tune_joint_volatility.py    # vong 19
python experiments/tune_transfer.py            # vong 19b
python experiments/compare_papers.py           # doi chieu 10 bai bao voi naive
python experiments/compare_har.py              # vong 20: benchmark HAR
python experiments/literature_rv.py            # vong 21: RV 5 phut Risk Lab, GPR, BEX
python experiments/literature_rv_diagnose.py   # vong 21 hau kiem: chuan hoa nhan qua
python experiments/fix_scaling.py              # vong 22: chuan hoa dong bang / RLS
python experiments/replicate_vrp.py            # vong 23: VRP (Nguyen et al. 2019)
python experiments/m2_on_risklab.py            # vong 24: kien truc M2 day du tren Risk Lab
python experiments/vs_gupta_pierdzioch.py      # vong 25: doi dau Gupta & Pierdzioch 2022
python experiments/vs_gupta_pierdzioch.py --column qmle   # vong 25 hau kiem
python experiments/rls_return_daily.py         # vong 26: RLS, loi suat ngay, du lieu ban dau
python build_dataset.py                        # vong 27: dung lai du lieu (CPI lag 45, bo 4 phien, them GVZ)
python experiments/gvz_volatility.py           # vong 27: GVZ cho nhiem vu bien dong
python experiments/iv_confirm.py               # vong 28: xac nhan tren bac (VXSLV) va dau (OVX)
python experiments/final_metrics.py            # bang chot: M2 va HG (HAR+GVZ online)
python experiments/select_return_model.py      # vong 29: chon mo hinh log return tren 10 tai san
python experiments/driver_features.py          # vong 30: 15 yeu to kinh te + ablation (can data/raw/nguon_moi)
python experiments/driver_timing.py            # vong 30 chan doan: cung ngay vs ngay hom sau
python experiments/rf_online_continual.py      # vong 31: random forest (ARF) cho OL va CL
python experiments/selective_direction.py      # vong 32: du bao huong co chon loc (log return ngay)
python experiments/pretrain_2017.py            # vong 33: pretrain 2003-2017, online tu 2018
python experiments/module2_vs_current.py       # vong 34: model module-2 vs model hien tai (du lieu module-1)
python experiments/module2_folds.py            # vong 35: moi model, tung moc chia, du lieu module-2
python experiments/data_audit.py               # kiem toan du lieu: phu, dung im, ngoai lai, noi hop dong, VIF, ro ri
python experiments/backtest_m2.py              # mo phong dau tu theo dau du bao M2
python experiments/vol_managed.py              # vong 36: dieu chinh von theo bien dong (HG)
python experiments/ablation_core.py            # vong 37: ablation 8 feature core (MAE/MSE/RMSE/DA)
python experiments/feature_selection.py        # vong 38: chon feature tu 21 bang loai nguoc (MAE/MSE/DA)
```
Kết quả: `results/*.csv`, log đầy đủ: `results/*.log`.
