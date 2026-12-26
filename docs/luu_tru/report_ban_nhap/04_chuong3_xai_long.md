# CHƯƠNG 3 — KẾT QUẢ THỰC NGHIỆM: XAI (PHẦN LONG)

> Ghép vào Chương 3 sau phần kết quả Online/Continual Learning của Khánh.
> Số liệu từ `module-3/final/`, snapshot 2026-11-06, M-SGD + P3, thiết kế B.

---

## 3.3. Kết quả XAI — Giải thích dự báo bằng SHAP

### 3.3.1. Phương pháp attribution

Mô hình M-SGD là model tuyến tính với feature đã chuẩn hóa z-score (trung bình = 0 theo đoạn trước test). Khi đó giá trị Shapley của feature $i$ tại phiên $t$ rút gọn thành:

$$\phi_i(t) = w_i(t) \cdot x_i(t)$$

trong đó $w_i(t)$ là trọng số Polyak-averaged và $x_i(t)$ là giá trị feature đã chuẩn hóa. Đây là **giá trị Shapley chính xác** — không xấp xỉ, không cần thư viện ngoài [^lundberg2017]. Tính chất hiệu quả đảm bảo:

$$\sum_{i=1}^{21} \phi_i(t) + b = \hat{y}(t)$$

tức toàn bộ dự báo được "giải thích hết" bởi 21 feature và hệ số chặn.

Các feature sau đó được gom nhóm thành **10 market concept** theo file `final/config/concepts.yaml` (chốt trước khi chạy thực nghiệm, quy tắc L10). Điểm đóng góp của concept $c$ là:

$$\text{score}(c) = \left|\sum_{i \in c} \phi_i\right|$$

Dùng tổng có dấu trước khi lấy trị tuyệt đối để giữ hiệu ứng triệt tiêu bên trong concept, tránh làm phình concept nhiều feature [^explain_ablation].

---

### 3.3.2. Ví dụ minh họa — phiên 2026-11-06

Phiên được chọn để minh họa: ngày 2026-11-06, giá vàng 4.074,9 USD/oz. Dự báo của M-SGD + P3: log return **+0,00211** (hướng UP), tương ứng giá ngụ ý 4.083,5 USD.

#### Hình 3.X — Waterfall SHAP: đóng góp của từng feature

![SHAP Waterfall](figures/shap_waterfall.png)

Hình waterfall thể hiện quá trình tích lũy dự báo từ trái sang phải. Bar đầu tiên (**Baseline**) là phần đóng góp của hệ số chặn cộng với 13 feature còn lại ngoài top 8, giá trị −0,0943 — phần lớn là do intercept của model âm. Mỗi bar tiếp theo cộng thêm giá trị Shapley $\phi_i$ của một feature cho đến khi đạt dự báo cuối (+0,00211, bar cam).

Hai feature **kéo dự báo xuống** (xanh):
- `vol_20` (−0,0338): biến động 20 phiên đang cao hơn trung bình — model học rằng lợi suất thường thấp hơn khi thị trường đang biến động mạnh.
- `real_yield_diff_1` (−0,0180): lãi suất thực tăng trong ngày — chi phí cơ hội giữ vàng tăng, bất lợi cho giá vàng.

Sáu feature **đẩy dự báo lên** (đỏ):
- `sp500_ret_5` (+0,0392): S&P 500 giảm trong tuần — tín hiệu risk-off, nhu cầu trú ẩn vào vàng tăng.
- `cftc_net` (+0,0317): vị thế ròng đầu cơ COMEX dương — đầu cơ đang đặt cược vào chiều tăng.
- `oil_ret_5` (+0,0264): dầu WTI giảm trong tuần — kỳ vọng lạm phát thấp hơn, nhưng model học tương quan thuận trong giai đoạn này.
- `cftc_net_chg_4w` (+0,0193): đầu cơ tăng vị thế mua trong tháng qua.
- `gpr_ratio_30` (+0,0174): rủi ro địa chính trị cao hơn mức nền 30 phiên.
- `mom_5` (+0,0141): đà tăng 5 phiên của vàng dương.

#### Hình 3.X — Tỷ phần đóng góp theo 10 Market Concept

![SHAP Concept Bar](figures/shap_concept_bar.png)

Hình bar chart tổng hợp attribution lên mức concept. Ba concept đóng góp nhiều nhất tại phiên này:

1. **Speculative Positioning (27,8%)**: vị thế đầu cơ COMEX đang tăng mạnh — tín hiệu kỳ vọng ngắn hạn của thị trường phái sinh.
2. **Risk Sentiment (21,4%)**: S&P 500 giảm trong tuần — thị trường đang risk-off, dòng tiền chuyển sang tài sản trú ẩn.
3. **Monetary Policy (15,7%)**: kỳ vọng chính sách Fed — lãi suất 2 năm và chênh lệch EFFR đang phản ánh kỳ vọng cắt lãi suất.

Concept **Investment Demand (0,4%)** và **Precious Metals (0,3%)** đóng góp không đáng kể tại phiên này — không phải vì feature không quan trọng mà vì giá trị thực tế của chúng gần trung bình lịch sử ($x_i \approx 0$ sau z-score nên $\phi_i \approx 0$).

---

### 3.3.3. Explanation Drift — cảnh báo quan hệ trái chiều

Hệ thống đối chiếu chiều của trọng số học được với `expected_sign` khai báo trong `concepts.yaml`:

**Phiên 2026-11-06:** `Risk Sentiment` có `expected_sign = −1` (S&P tăng thì vàng giảm) nhưng trọng số concept đang dương — model đang dùng tín hiệu này theo chiều **ngược lý thuyết**. Hệ thống ghi nhận trong `explanation_drift_flags` và trả về qua API để AI Agent cảnh báo người dùng.

Điều này không nhất thiết là lỗi: ở horizon 1 ngày, sau khi S&P đã giảm mạnh trong 5 ngày (`sp500_ret_5` âm), model có thể học rằng vàng thường phục hồi theo — quan hệ ngắn hạn khác với lý thuyết dài hạn.

---

## Tài liệu tham khảo

[^lundberg2017]: Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*. NeurIPS 30.

[^explain_ablation]: Nhật ký thực nghiệm vòng 18b (`module-3/experiments/experiments/explain_ablation.py`): rank Spearman giữa |attribution| per feature và ablation = 0,61; sau khi sửa sang signed group sum = 0,86.
