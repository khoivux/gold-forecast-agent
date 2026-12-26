# CHƯƠNG 2 (PHẦN LONG PHỤ TRÁCH): CƠ SỞ LÝ THUYẾT — XAI VÀ CONTEXT ENGINE

> **Lưu ý:** File này chứa phần lý thuyết do Long phụ trách trong Chương 2 của báo cáo, viết lại theo code chính
> thức `module-3/final/` (21 feature, 10 concept, 4 model M-SGD/M-PA/M-ARF/M-SGBR, 3 pipeline P1/P2/P3).
> Ghép vào sau phần lý thuyết mô hình (2.1–2.2), Online Learning (2.3), Continual Learning + concept drift (2.4).

---

## 2.5. Trí tuệ nhân tạo có thể giải thích (Explainable AI — XAI)

### 2.5.1. Giới thiệu và động cơ

Các mô hình học máy ngày càng đạt độ chính xác cao nhưng cũng ngày càng khó hiểu hơn đối với người dùng cuối — hiện
tượng được gọi là *accuracy-interpretability trade-off*. Trong lĩnh vực tài chính, sự thiếu minh bạch này đặt ra vấn
đề nghiêm trọng: nhà đầu tư và chuyên gia phân tích không chỉ cần biết *mô hình dự đoán gì* mà còn cần biết *tại sao*,
để có thể kiểm chứng và ra quyết định có trách nhiệm.

Điều này đặc biệt quan trọng trong bối cảnh đồ án này: mô hình vận hành trong chế độ **học trực tuyến** (P2) và **học
trực tuyến kết hợp continual learning** (P3), nơi trọng số mô hình thay đổi sau mỗi phiên giao dịch. Nếu không có cơ
chế giải thích, người dùng không thể biết: mô hình đang học điều gì từ dữ liệu mới, liệu các quan hệ kinh tế đã học
(pretrain 2003–2008) còn được giữ hay đã bị bỏ quên, và hệ số của từng nhóm thông tin đang đi về đâu.

**Trí tuệ nhân tạo có thể giải thích** (*Explainable Artificial Intelligence — XAI*) là lĩnh vực nghiên cứu tập trung
làm cho các mô hình AI trở nên minh bạch, hiểu được và tin cậy đối với con người. Trong đồ án này, XAI đảm nhận hai
nhiệm vụ:

1. **Giải thích dự báo** tại mỗi phiên: đặc trưng nào đang đẩy dự báo lên hay xuống, tổng hợp thành các *concept* thị
   trường có ngữ nghĩa kinh tế.
2. **Theo dõi sự thay đổi của giải thích** (*explanation drift*): giám sát xem cơ chế nội tại của mô hình — tổng trọng
   số theo từng concept — có đổi chiều, đổi độ lớn qua 17 năm học online hay không. Đây là bằng chứng trực tiếp về
   *catastrophic forgetting* hoặc *đổi quan hệ* mà phần continual learning (mục 2.4) đặt vấn đề.

### 2.5.2. Phân loại các phương pháp XAI

Các phương pháp XAI được phân loại theo hai chiều:

**Theo phạm vi giải thích:**
- *Giải thích toàn cục (Global Explanation)*: hiểu hành vi tổng thể của mô hình trên toàn bộ không gian đầu vào —
  "nhìn chung, mô hình dựa vào nhóm thông tin nào nhất?"
- *Giải thích cục bộ (Local Explanation)*: giải thích một dự đoán cụ thể tại một thời điểm — "hôm nay, yếu tố nào
  đang đẩy dự báo lên hay xuống?"

**Theo tính phụ thuộc mô hình:**
- *Model-agnostic*: áp dụng được cho mọi mô hình hộp đen (LIME, SHAP KernelExplainer).
- *Model-specific*: khai thác cấu trúc nội tại của mô hình để tính chính xác và hiệu quả hơn (SHAP TreeExplainer cho
  ensemble cây; attribution dạng đóng góp tuyến tính cho mô hình tuyến tính).

Đồ án này sử dụng hai phương pháp chính, mỗi phương pháp gắn với một họ model:

- **Attribution tuyến tính chính xác** cho M-SGD và M-PA (họ tuyến tính) — trình bày ở mục 2.5.3.
- **Trọng số theo concept** cho mọi model — trình bày ở mục 2.5.4, dùng cho cả cây (M-ARF, M-SGBR) thông qua việc
  theo dõi tổng trọng số của các feature thuộc từng concept.

### 2.5.3. Attribution chính xác cho mô hình tuyến tính

#### 2.5.3.1. Nguồn gốc: giá trị Shapley

SHAP (*SHapley Additive exPlanations*) dựa trên **giá trị Shapley** từ lý thuyết trò chơi hợp tác, được đề xuất bởi
Lloyd Shapley (1953) [^shapley1953]. Ý tưởng cốt lõi: trong một "trò chơi" mà nhiều "người chơi" (đặc trưng) cùng tạo
ra một "phần thưởng" (giá trị dự đoán), giá trị Shapley là cách phân chia phần thưởng *công bằng* cho mỗi người chơi,
dựa trên đóng góp biên của họ trong mọi liên minh có thể.

Cho mô hình $f$ và quan sát $\mathbf{x} = (x_1, \ldots, x_d)$ với $d$ đặc trưng, giá trị Shapley của đặc trưng $i$ là:

$$\phi_i(f, \mathbf{x}) = \sum_{S \subseteq \mathcal{F} \setminus \{i\}} \frac{|S|!\,(|\mathcal{F}| - |S| - 1)!}{|\mathcal{F}|!} \left[ f_S(\mathbf{x}_{S \cup \{i\}}) - f_S(\mathbf{x}_S) \right]$$

trong đó $\mathcal{F}$ là tập đặc trưng, $S$ là tập con không gồm $i$, $f_S(\mathbf{x}_S)$ là dự đoán trung bình khi chỉ
quan sát tập $S$.

#### 2.5.3.2. Thuộc tính lý thuyết

Giá trị Shapley là phương pháp phân bổ **duy nhất** thỏa mãn đồng thời bốn thuộc tính [^shapley1953][^lundberg2017]:

1. **Hiệu quả (Efficiency)**: $\sum_i \phi_i = f(\mathbf{x}) - \mathbb{E}[f(\mathbf{X})]$ — toàn bộ phần chênh giữa dự
   báo và kỳ vọng được giải thích hết.
2. **Đối xứng (Symmetry)**: hai đặc trưng đóng góp như nhau trong mọi liên minh nhận giá trị bằng nhau.
3. **Vô hiệu (Dummy)**: đặc trưng không đóng góp gì nhận giá trị 0.
4. **Cộng tính (Additivity)**: với mô hình hợp thành, giá trị Shapley của từng thành phần cộng lại được.

#### 2.5.3.3. Trường hợp tuyến tính: attribution chính xác không cần xấp xỉ

Tính giá trị Shapley chính xác có độ phức tạp $O(2^d)$. Tuy nhiên Lundberg & Lee (2017) [^lundberg2017] chỉ ra với
**mô hình tuyến tính** $f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} + b$:

$$\phi_i = w_i \cdot (x_i - \mathbb{E}[x_i])$$

Đồ án chuẩn hóa mọi feature bằng **z-score đóng băng** (đóng băng ở cuối đoạn trước test, kẹp ±3σ, quyết định D4),
nên $\mathbb{E}[x_i] = 0$ và attribution rút gọn thành:

$$\phi_i(t) = w_i(t) \cdot x_i(t)$$

với $w_i(t)$ là trọng số tại phiên $t$ (đã gồm trung bình Polyak nếu bật) và $x_i(t)$ là feature đã chuẩn hóa. Đây là
**giá trị Shapley chính xác** — không xấp xỉ, không cần thư viện ngoài, tính được tức thì trong vòng lặp online cho cả
M-SGD và M-PA.

**Tại sao attribution có ý nghĩa trong chế độ online:** vì $w_i(t)$ thay đổi theo từng phiên, chuỗi
$\{\phi_i(t)\}_{t=2009}^{2026}$ cho thấy *từng bước* mô hình đang dịch trọng tâm sang nhóm thông tin nào — thứ mà một
mô hình offline đóng băng không thể có.

### 2.5.4. Context Engine — giải thích ở mức concept thị trường

#### 2.5.4.1. Vấn đề của feature-level explanation

Attribution từng feature (21 giá trị mỗi phiên) chính xác nhưng khó đọc. Người dùng tài chính không tự nhiên nghĩ
theo `dxy_ret_5` hay `gpr_threat_minus_act`; họ nghĩ theo **khái niệm**: USD mạnh hay yếu, lãi suất thực tăng hay
giảm, căng thẳng địa chính trị có bất thường không. Khoảng cách giữa feature-level và concept-level chính là chỗ
Context Engine đứng vào.

#### 2.5.4.2. Kiến trúc 4 bước

```
Bước 1              Bước 2                  Bước 3                Bước 4
───────────────     ──────────────────      ──────────────────    ─────────────────
21 feature      →   Attribution /       →   10 Market         →   Explanation
(thô, đã căn         trọng số theo           Concepts (tổng        (diễn đạt
lịch & chuẩn         feature                     trọng số theo       ngôn ngữ tự
hoá z-score)          φ_i = w_i · x_i             concept)           nhiên)
```

#### 2.5.4.3. Bộ 21 feature và 10 market concept (chốt 09/11/2026, quy tắc L10)

Toàn bộ ánh xạ được khai báo trong `final/config/concepts.yaml` — file này đồng thời là **danh sách feature chính
thức**: code build feature chỉ xuất các feature có tên ở đây, theo đúng thứ tự, và báo lỗi nếu thiếu/sót. Danh sách
được chốt **trước** khi chạy đoạn đánh giá 2009+ (quy tắc L10: không thêm, bớt, đổi công thức sau khi đã xem kết quả).

| # | Concept | Ý nghĩa | Feature |
|---|---------|--------|---------|
| 1 | **Market Momentum** | Đà và độ biến động của chính giá vàng | ret_1, mom_2, mom_5, vol_20 |
| 2 | **Precious Metals** | Kim loại quý cùng chiều; vàng mạnh riêng so với bạc là dấu hiệu trú ẩn | silver_ret_5, gold_silver_ratio_chg_5 |
| 3 | **Real Yield Pressure** | Lãi suất thực tăng → chi phí cơ hội giữ vàng (không sinh lãi) tăng | real_yield_diff_1, real_yield_diff_5 |
| 4 | **Monetary Policy** | Kỳ vọng Fed tăng lãi suất → bất lợi cho vàng; kỳ vọng cắt → có lợi | y2_diff_5, fed_expect_spread, fed_expect_spread_diff_5 |
| 5 | **USD Strength** | USD mạnh → vàng (định giá bằng USD) đắt hơn với người mua ngoài Mỹ | dxy_ret_1, dxy_ret_5 |
| 6 | **Inflation Pressure** | Kỳ vọng lạm phát tăng → vàng được mua để giữ giá trị | breakeven_diff_5, oil_ret_5 |
| 7 | **Risk Sentiment** | Chứng khoán giảm mạnh (risk-off) → nhu cầu trú ẩn tăng | sp500_ret_5 |
| 8 | **Geopolitical Risk** | Căng thẳng địa chính trị bất thường → nhu cầu trú ẩn tăng | gpr_ratio_30, gpr_threat_minus_act |
| 9 | **Investment Demand** | Dòng tiền vào quỹ vàng vật chất (GLD) = cầu đầu tư thật | gld_flow_5 |
| 10 | **Speculative Positioning** | Đầu cơ COMEX đặt cược vào vàng; vị thế quá đông dễ đảo chiều | cftc_net, cftc_net_chg_4w |

Mỗi feature trong `concepts.yaml` còn khai báo thêm:
- **expected_sign** (+1 / −1 / 0): chiều tác động *kỳ vọng theo lý thuyết kinh tế* khi feature tăng. Ví dụ
  `real_yield_diff_5` mang −1 (lãi suất thực tăng thì xấu cho vàng), `dxy_ret_5` mang −1. Mô hình online tự học trọng
  số; đối chiếu trọng số học được với expected_sign cho biết **khi nào quan hệ đổi chiều** — một bằng chứng drift.
- **evidence_templates**: template câu chữ diễn đạt giá trị feature cho người dùng cuối (dùng bởi module 1 khi tổng
  hợp câu trả lời).

#### 2.5.4.4. Tính điểm concept

Với mô hình tuyến tính, điểm của concept $c$ tại phiên $t$ là **tổng có dấu** trọng số của các feature thuộc concept:

$$W_c(t) = \sum_{i \in \text{features}(c)} w_i(t)$$

Vì feature đã chuẩn hóa z-score, $W_c$ có nghĩa đọc trực tiếp: *dự báo thay đổi bao nhiêu đơn vị nhãn (σ20 của lợi
suất) khi mọi feature của concept cùng tăng 1 độ lệch chuẩn.* Đây là thước đo **độ nhạy của mô hình** theo từng
nhóm thông tin, theo dõi được liên tục qua 17 năm (hình 3 chương kết quả: đường đi trọng số theo concept của
M-SGD, P2 và P3).

Với attribution từng phiên (giải thích cục bộ), điểm đóng góp của concept là tổng có dấu các $\phi_i$:

$$\text{score}(c, t) = \left| \sum_{i \in \text{features}(c)} w_i(t) \cdot x_i(t) \right|$$

**Lý do phải tổng có dấu trước khi lấy trị tuyệt đối:** nếu lấy $|\phi_i|$ từng feature rồi cộng, sự triệt tiêu trong
concept bị phá vỡ và concept nhiều feature bị làm phình. Thực nghiệm trên bản cũ (vòng 18b của `experiments/`) đã
chứng minh: xếp hạng theo |attribution| từng feature đưa Market Momentum (10 feature) lên đầu 48% cho một mô hình
biến động, trong khi ablation cho thấy bỏ nó chỉ tăng RelMAE 2,5% so với 14,5% của Volatility Persistence; sau khi
sửa sang tổng có dấu, rank Spearman giữa hai cách đạt 0,86.

#### 2.5.4.5. Explanation Object

Kết quả được đóng gói thành JSON có cấu trúc, giao cho AI Agent (module 1) diễn đạt tự nhiên:

```json
{
  "prediction": {
    "horizon": "1d",
    "log_return_forecast": 0.0008,
    "vol_20": 0.0094,
    "direction": "bullish",
    "model": "SGD + P3 (online + continual)",
    "pipeline": "P3"
  },
  "concepts": [
    {
      "name": "Real Yield Pressure",
      "weight_sum": -0.031,
      "expected_sign": -1,
      "agree_with_theory": true,
      "features": [
        {"name": "real_yield_diff_1", "value": -0.05, "attribution": -0.012},
        {"name": "real_yield_diff_5", "value": -0.18, "attribution": -0.019}
      ],
      "evidence": ["Lợi suất thực 10Y giảm 0,05 điểm % trong ngày",
                    "Lợi suất thực 10Y giảm 0,18 điểm % trong tuần"]
    }
  ],
  "drift_status": "no_drift_confirmed",
  "explanation_drift": {"Volatility": "unchanged", "USD Strength": "+0.02σ (60 phiên)"}
}
```

Nguyên tắc bảo đảm tính trung thực: AI Agent **chỉ được diễn giải** dữ liệu có trong object — không tự tính, không tự
bổ sung số liệu, không đưa ra lời khuyên đầu tư.

### 2.5.5. Explanation drift — theo dõi sự thay đổi của giải thích

**Định nghĩa.** Ngoài theo dõi sai số (performance drift), hệ thống theo dõi **đường đi tổng trọng số theo concept**
$W_c(t)$ của mô hình online. Sự thay đổi có ý nghĩa gồm:

1. **Đổi chiều so với lý thuyết**: $W_c$ trái dấu với expected_sign của concept (ví dụ trọng số Real Yield Pressure
   trở thành dương — mô hình học quan hệ ngược với lý thuyết kinh tế).
2. **Đổi độ lớn đột ngột**: $|W_c|$ nhảy vọt quanh mốc drift đã xác nhận (P3 báo drift) — dấu hiệu mô hình đang
   học lại sau cú sốc.
3. **Đánh đổi giữa các concept**: một concept tăng, một concept giảm cùng lúc — mô hình dịch nguồn thông tin dựa
   vào (ví dụ từ momentum sang macro).

Cách đo trong đồ án: vẽ $W_c(t)$ của P2 và P3 trên cùng trục (hình `fig3_weights_by_concept_A_sgd.png`), với mốc
drift do P3 tự phát hiện; đối chiếu độ dịch chuyển tổng $\sum_c |W_c(t_{end}) - W_c(t_{start})|$ giữa P2 và P3 — P3
học nhiều lượt hơn (replay + học tăng tốc sau drift) nên nếu lớp continual hoạt động, tổng dịch chuyển của P3 phải
lớn hơn P2, và người đọc thấy trực tiếp *mô hình học thêm thì cơ chế nội tại đổi thế nào*.

### 2.5.6. Vai trò của AI Agent trong luồng XAI

AI Agent (LangGraph, module 1) nằm ở tầng trên cùng, nhận Explanation Object và diễn đạt thành câu trả lời tự
nhiên cho người dùng. Hai nhiệm vụ tách bạch:

- **Điều phối**: gọi `get_prediction()`, `get_xai_explanation()`, `get_market_context()`, `retrieve_news()`.
- **Diễn đạt**: chuyển object JSON thành văn bản có cấu trúc (Prediction → Context chính → Evidence → Uncertainty
  → Disclaimer), không tự sinh số liệu.

---

## 2.6. Kết luận chương

Chương 2 đã trình bày nền tảng lý thuyết cho toàn bộ hệ thống. Điểm đặc thù của đồ án này trong phần XAI: vì hai
trên bốn model là tuyến tính (M-SGD, M-PA) và feature được chuẩn hóa z-score, attribution $\phi_i = w_i \cdot x_i$ là
**giá trị Shapley chính xác** tính được trong vòng lặp online, còn với hai model cây (M-ARF, M-SGBR) hệ thống theo
dõi tổng trọng số theo concept qua file trọng số từng phiên. Context Engine ánh xạ 21 feature lên 10 market concept
được chốt trước (L10), mỗi concept mang expected_sign để đối chiếu quan hệ học được với lý thuyết kinh tế. Phần giải
thích vì vậy không chỉ mô tả dự báo — nó là **công cụ đo** continual learning: đường đi trọng số theo concept cho
thấy mô hình giữ, quên hay đổi chiều các quan hệ đã học.

---

## Danh sách tài liệu tham khảo (Chương 2 — XAI)

[^shapley1953]: Shapley, L. S. (1953). *A value for n-person games*. In H. W. Kuhn & A. W. Tucker (Eds.),
Contributions to the Theory of Games (Vol. 2, pp. 307–317). Princeton University Press.

[^lundberg2017]: Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*.
Advances in Neural Information Processing Systems (NeurIPS), 30.

[^lundberg2020]: Lundberg, S. M., et al. (2020). *From local explanations to global understanding with explainable AI
for trees*. Nature Machine Intelligence, 2(1), 56–67. DOI: 10.1038/s42256-019-0138-9

[^welch2008]: Welch, I., & Goyal, A. (2008). *A comprehensive look at the empirical performance of equity premium
prediction*. Review of Financial Studies, 21(4), 1455–1508. (Cơ sở lý thuyết "tín hiệu yếu" — vì sao giải thích
cần thận trọng khi tín hiệu gần nhiễu)
