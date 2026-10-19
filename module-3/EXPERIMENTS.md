# Sổ thí nghiệm — Module 3

Mỗi vòng ghi: giả thuyết, tiêu chí thành công, commit, phán quyết. Từ vòng 4,
tiêu chí được **khóa bằng một commit riêng TRƯỚC khi chạy** — timestamp của git
là bằng chứng không tự hợp lý hóa sau khi thấy kết quả.

> **Trung thực về quy trình:** vòng 1–3 *không* có commit đăng ký riêng —
> tiêu chí được viết trong docstring và commit cùng kết quả. Chúng là thăm dò.
> Từ vòng 4 trở đi mới là đăng ký trước đúng nghĩa.

---

## Tóm tắt một dòng

**Nhiệm vụ lợi suất:** mọi kỹ năng so với dự báo 0 là drift; không gì thắng
trung bình lịch sử trên MAE; tín hiệu nhỏ trên loss bình phương trượt cả hai
lần xác nhận ngoài mẫu và nằm ở trần phát hiện của dữ liệu.
**Nhiệm vụ biến động:** dương và vững (RelMAE 0,9284).
**Continual learning:** quên do **vứt dữ liệu cũ bằng cửa sổ cứng**, không do
fit theo lô (vòng 9b). Gọi lại model chế độ cũ **không nhân rộng được** (vòng 8).
**H2 phát biểu lại:** online **ngang** retrain-trên-toàn-bộ-lịch-sử về độ chính
xác, với **1/63 chi phí** và không lưu dữ liệu; thắng áp đảo retrain cửa sổ trượt.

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
```
Kết quả: `results/*.csv`, log đầy đủ: `results/*.log`.
