# XÂY DỰNG AI AGENT DỰ ĐOÁN GIÁ VÀNG VỚI CONTINUAL LEARNING VÀ CONTEXT-LEVEL EXPLAINABLE AI

## 1. Tổng quan đề tài

### 1.1. Mục tiêu

Xây dựng một AI Agent có khả năng:

1. Thu thập và tổng hợp dữ liệu liên quan đến thị trường vàng.
2. Dự đoán biến động giá vàng trong một khoảng thời gian xác định.
3. Giải thích prediction ở cấp **context**, thay vì chỉ hiển thị feature importance.
4. Liên kết prediction với các market concepts có ý nghĩa với con người.
5. Tiếp tục cập nhật mô hình khi dữ liệu thị trường mới xuất hiện.
6. Phát hiện khi thị trường thay đổi regime/data distribution.
7. Sinh ra câu trả lời tự nhiên cho người dùng thông qua AI Agent.

### 1.2. Ví dụ output mong muốn

Thay vì chỉ trả:

> Gold price prediction: +1.8%

hệ thống phải có khả năng trả:

> **Prediction:** Giá vàng dự kiến tăng 1.8% trong 24 giờ tới.
>
> **Context:** Thị trường hiện tại đang có xu hướng hỗ trợ giá vàng.
>
> **Các yếu tố chính:**
>
> * USD weakness: mạnh
> * Falling real yields: vừa
> * Safe-haven demand: mạnh
> * Momentum: vừa
>
> **Evidence:**
>
> * DXY đang giảm.
> * Real yield giảm.
> * VIX tăng.
> * Gold momentum đang tích cực.
>
> **Model explanation:** Các tín hiệu trên là những yếu tố đóng góp lớn nhất vào prediction hiện tại.
>
> **Uncertainty:** Prediction có độ tin cậy trung bình vì thị trường đang biến động mạnh.
>
> **Warning:** Explanation thể hiện cách model sử dụng các tín hiệu để dự đoán, không phải bằng chứng về quan hệ nhân quả.

---

# 2. Phạm vi hệ thống

Hệ thống được chia thành 6 layer:

```text
┌───────────────────────────────────────────────────────┐
│                    AI AGENT / LLM                     │
│        Natural-language reasoning & interaction       │
└──────────────────────────┬────────────────────────────┘
                           │
┌──────────────────────────▼────────────────────────────┐
│                 EXPLANATION ENGINE                    │
│  Context explanation + evidence + uncertainty        │
└──────────────────────────┬────────────────────────────┘
                           │
┌──────────────────────────▼────────────────────────────┐
│                  CONTEXT ENGINE                       │
│                                                       │
│ USD Weakness | Real Yield | Safe Haven | Momentum    │
│ Inflation    | Monetary Policy | Risk Sentiment      │
└──────────────────────────┬────────────────────────────┘
                           │
┌──────────────────────────▼────────────────────────────┐
│                 PREDICTION MODEL                      │
│        XGBoost / LightGBM / baseline models           │
│                                                       │
│          Gold return / direction prediction           │
└──────────────────────────┬────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              │                         │
┌─────────────▼─────────────┐ ┌─────────▼──────────────┐
│     MARKET DATA           │ │     NEWS / MACRO DATA  │
│ Gold / DXY / Yield / VIX │ │ Fed / CPI / News etc.  │
└───────────────────────────┘ └────────────────────────┘

                           ▲
                           │
                CONTINUAL LEARNING
                           │
                 New data / feedback
                           │
                 Drift detection
                           │
                 Model retraining
3. Ý tưởng XAI chính: Context-level Explanation3.1. Vấn đề của feature-level XAISHAP có thể cho:PlaintextDXY              -0.31
Real Yield       -0.25
VIX              +0.21
Momentum         +0.17
Oil              +0.08
Nhưng người dùng khó hiểu:"Vậy thị trường đang ở trạng thái gì?"Do đó hệ thống bổ sung một lớp Context Engine.4. Context EngineContext Engine ánh xạ nhiều features thành các market concepts.Ví dụ:Plaintext                    FEATURES
                       │
        ┌──────────────┼──────────────┐
        │              │              │
       DXY          Real Yield       VIX
        │              │              │
        ▼              ▼              ▼
  USD Weakness    Yield Pressure   Risk Sentiment
        │              │              │
        └──────────────┼──────────────┘
                       ▼
                MARKET CONTEXT
                       │
              Safe Haven Demand
                       │
                       ▼
                 Gold Forecast
4.1. Bộ concepts đề xuấtTrong phiên bản đầu tiên chỉ cần 6–8 concepts:ConceptÝ nghĩaUSD WeaknessUSD suy yếu, thường hỗ trợ giá vàngReal Yield PressureThay đổi real yield và opportunity cost của vàngSafe-Haven DemandNhu cầu trú ẩn khi risk-offInflation PressureÁp lực lạm phátMonetary PolicyKỳ vọng về chính sách tiền tệ/FedMarket MomentumXu hướng và động lượng của vàngRisk SentimentRisk-on/risk-off của thị trườngCentral Bank DemandTín hiệu liên quan đến nhu cầu ngân hàng trung ươngKhông nhất thiết phải có dữ liệu trực tiếp cho từng concept.Ví dụ tính điểm Context:PlaintextUSD Weakness
    =
DXY trend
+ DXY momentum
+ EUR/USD
+ USD volatility
Các công thức ban đầu có thể là rule-based hoặc weighted scoring. Sau đó nhóm có thể thử học trọng số từ historical data.5. Kiến trúc XAI & Minh họa luồng dữ liệuXAI không để LLM tự suy luận explanation. Luồng chính sẽ đi từ dữ liệu thô qua Model, qua SHAP, rồi gom nhóm tại Context Engine trước khi giao cho LLM.5.1. Minh họa luồng dữ liệu (Data & Code Example)Bước 1: Input dạng bảng đưa vào mô hình & SHAPDữ liệu đầu vào cho Feature XAI (SHAP) phải là ma trận số dạng bảng 2 chiều chuẩn hóa.Pythonimport pandas as pd

# Mẫu dữ liệu quan sát tại thời điểm t
X_sample = pd.DataFrame([{
    "dxy_return_24h": -0.012,     # USD giảm 1.2%
    "us10y_yield_change": -0.05,  # Lợi suất trái phiếu giảm
    "vix_change": 0.15,           # Chỉ số biến động VIX tăng 15%
    "gold_rsi_14": 58.0,          # RSI vàng
    "oil_return_24h": 0.008       # Giá dầu tăng nhẹ
}])
Bước 2: SHAP tính toán Feature AttributionSHAP xuất ra giá trị đóng góp của từng cột vào dự đoán:Pythonshap_values_output = {
    "dxy_return_24h": 0.007,      # Đóng góp +0.7% vào đà tăng của vàng
    "vix_change": 0.006,          # Đóng góp +0.6%
    "us10y_yield_change": 0.004,  # Đóng góp +0.4%
    "gold_rsi_14": 0.001
}
Bước 3: Context Engine tổng hợp thành Market Context ObjectCác feature liên quan được gom vào các khái niệm vĩ mô và chuyển đổi thành dạng JSON để LLM diễn giải tự nhiên.Ví dụ Explanation Object:JSON{
  "prediction": {
    "horizon": "24h",
    "expected_return": 0.018
  },
  "contexts": [
    {
      "name": "USD Weakness",
      "score": 0.78,
      "strength": "strong",
      "evidence": [
        "DXY giảm 1.2% (đóng góp +0.7% vào dự báo)",
        "DXY momentum negative"
      ]
    },
    {
      "name": "Safe-Haven Demand",
      "score": 0.71,
      "strength": "strong",
      "evidence": [
        "VIX tăng 15% (đóng góp +0.6% vào dự báo)",
        "Equity market declining"
      ]
    }
  ],
  "uncertainty": 0.32
}
LLM chỉ chuyển object này thành ngôn ngữ tự nhiên, giúp giảm thiểu tuyệt đối nguy cơ LLM bịa (hallucinate) nguyên nhân.6. Prediction ModelCó bắt buộc phải train model không?Có, bắt buộc phải train. Bài toán Tabular ML trên dữ liệu tài chính không có mô hình pre-trained tải về là dùng ngay được. Thư viện XGBoost chỉ cung cấp khung thuật toán, nếu không gọi model.fit(X_train, y_train) thì model hoàn toàn rỗng. Hơn nữa, thư viện SHAP (TreeExplainer) bắt buộc phải đọc cây quyết định từ một model đã được fit dữ liệu thì mới tính toán được mức độ đóng góp (feature attribution).6.1. TargetKhông nên bắt đầu bằng việc dự đoán trực tiếp giá tuyệt đối (Gold price tomorrow = $xxxx). Nên ưu tiên dự đoán tỷ suất sinh lời:PlaintextTarget = Gold return over next 24h
y(t) = [Gold(t+24h) - Gold(t)] / Gold(t)
6.2. Baseline & Candidate Models"Candidate model" đại diện cho các mô hình ứng viên được thử nghiệm hoặc huấn luyện lại.Bắt đầu với:Linear Regression: Baseline đơn giản nhất.Random Forest: Tree-based baseline.XGBoost hoặc LightGBM: Mô hình chính có hiệu năng tốt nhất.Trong quá trình Continual Learning (Week 6 - Week 7), khi phát hiện data drift, hệ thống tự động train một phiên bản mô hình mới bằng dữ liệu gần nhất. Phiên bản này gọi là Candidate Model, sẽ đối đầu với mô hình đang chạy thực tế (Champion Model).7. Feature EngineeringCác nhóm feature:Goldprice, return, rolling return, volatility, RSI, MACD, momentumUSDDXY, DXY return, DXY volatility, DXY momentumInterest RateUS 10Y yield, real yield, yield changeRiskVIX, S&P 500 return, equity volatilityCommoditiesOil, SilverMacroCPI, unemployment, Fed rate, Fed expectationNewsnews sentiment, event category, geopolitical-risk score8. Continual Learning8.1. Mục tiêuModel phải có khả năng thích nghi với dữ liệu mới theo luồng:PlaintextNew Market Data
       ↓
Prediction
       ↓
Actual Outcome
       ↓
Calculate Error
       ↓
Store Experience
       ↓
Drift Detection
       ↓
Retraining Decision
       ↓
Candidate Model
       ↓
Validation
       ↓
Model Registry
       ↓
Deploy
8.2. Không retrain sau mỗi predictionKhông nên liên tục train -> replace model mỗi khi có dữ liệu mới.Nên áp dụng cơ chế Trigger:Plaintextnew data
   ↓
drift?
   ├── No → continue current (Champion model)
   │
   └── Yes
        ↓
    retrain candidate
        ↓
    evaluate
        ↓
    compare with champion
        ↓
    deploy only if validation passes
8.3. Model versioningSử dụng MLflow lưu lại từng phiên bản (Model v1, v2...) kèm theo:training period, features, hyperparametersvalidation metrics, explanation statistics, drift statistics9. Explanation DriftKhông chỉ monitor Accuracy, mà còn monitor: Model đang sử dụng context khác trước không?Ví dụ:Tháng 1PlaintextUSD Weakness       45%
Real Yield          30%
Momentum             15%
Safe Haven           10%
Tháng 2PlaintextSafe Haven           38%
USD Weakness         25%
Central Bank Demand  20%
Real Yield           12%
Momentum              5%
Hệ thống báo: Explanation Drift Detected: Safe-Haven contribution increased significantly. Possible regime change.10. Vai trò của AI AgentAI Agent không phải là mô hình ML trực tiếp dự đoán giá, mà nằm ở tầng trên cùng (Orchestration & Reasoning Layer), đứng giữa người dùng và toàn bộ hệ thống ML/XAI.Nó đóng vai trò orchestration:Nhiệm vụ điều phối: Gọi các API/tools nội bộ (ví dụ: get_prediction(), get_xai_explanation(), get_market_context(), retrieve_relevant_news()).Nhiệm vụ diễn giải (Language Synthesizer): Nhận JSON từ XAI Engine rồi dùng LLM chuyển đổi thành câu trả lời tự nhiên có bằng chứng, đảm bảo không tự bịa số liệu.PlaintextUser
 │
 │ "Tại sao dự báo vàng tăng?"
 ▼
AI Agent
 │
 ├── Gọi XGBoost Model -> Lấy +1.8%
 │
 ├── Gọi SHAP -> Lấy feature weights
 │
 ├── Gọi Context Engine -> Dịch ra USD Weakness, Safe-Haven...
 │
 └── Gọi LLM (OpenAI API) tổng hợp text
 │
 ▼
Explanation tự nhiên
11. Phân chia nhóm 3 ngườiMember 1 — Data + PredictionNhiệm vụ: Data collection, pipeline, Feature engineering, train XGBoost/LightGBM (Target, Candidate models), backtesting.Deliverables: data_pipeline/, features/, models/, prediction API.Member 2 — XAI + Continual LearningNhiệm vụ: Tích hợp SHAP, xây dựng Context Engine, ánh xạ Feature -> Concept, phát triển Continual Learning pipeline (Drift detection, retraining).Deliverables: xai/, context_engine/, continual_learning/, explanation API. (Phần nghiên cứu chính).Member 3 — AI Agent + ApplicationNhiệm vụ: Agent orchestration (tạo luồng LangGraph/tools), LLM integration, thiết kế UI (Streamlit/React), tổng hợp RAG.Deliverables: agent/, api/, frontend/, chatbot/dashboard final.12. Timeline — 8 tuầnWeek 1 — Research + ArchitectureChốt data sources, thiết kế kiến trúc, setup MLflow.Week 2 — Data PipelineThu thập dữ liệu, clean, chuẩn bị SHAP, Agent interface.Week 3 — Prediction BaselineXây Baseline (Linear Reg, Random Forest, XGBoost), đánh giá, tạo Agent skeleton.Week 4 — Context XAIXây luồng Feature -> SHAP -> Concept Mapper -> Context Score. Hiển thị UI.Week 5 — AI AgentTích hợp User -> Agent -> Prediction API -> XAI API -> LLM. (Phân biệt Model Evidence vs External Evidence).Week 6 — Continual LearningXây Drift Detection, Retraining Trigger, Model Registry (sử dụng Evidently, MLflow).Week 7 — Integration + EvaluationĐánh giá toàn diện 4 khía cạnh: Prediction, XAI (Consistency/Faithfulness), Continual Learning, Agent (Factuality).Week 8 — FinalizationBug fix, Demo scenarios, Final report.13. Công nghệ và thư việnCore: Python, Pandas, scikit-learn.Prediction: XGBoost / LightGBM.XAI: SHAP (TreeExplainer).Continual Learning/Drift: River (optional), Evidently.Model Tracking: MLflow.Agent / LLM: LangGraph, OpenAI API (hoặc tương đương).App: FastAPI, Streamlit.14. Repository structure (Đề xuất)Plaintextgold-ai-agent/
├── data/
├── features/
├── models/
├── xai/
├── continual_learning/
├── agent/
│   ├── graph.py
│   ├── tools.py
│   └── prompts.py
├── api/
├── frontend/
└── requirements.txt
15. Evaluation FrameworkPrediction: MAE, RMSE, Directional Accuracy.Context XAI: Consistency (ổn định), Faithfulness (trung thực với model), Concept correctness.Continual Learning: So sánh Static Model vs Continual Learning Model. Đánh giá khả năng recovery khi bị drift.Explanation Drift: Theo dõi mức độ thay đổi sự đóng góp của các context qua các tháng (phát hiện Regime Change).16. Research QuestionsRQ1: Can context-level explanations make gold-price predictions more understandable than feature-level explanations?RQ2: Can continual learning maintain prediction performance under changing market conditions?RQ3: How do the explanations and market-context contributions change when the underlying market distribution changes?17. Core contribution của projectThông điệp chính của hệ thống này không phải là "Một chatbot dự đoán giá vàng", mà là:Một AI Agent dự đoán biến động giá vàng, có khả năng giải thích prediction thông qua các market contexts có ý nghĩa với con người, đồng thời theo dõi sự thay đổi của market distribution và tự động quản lý vòng đời mô hình theo thời gian.