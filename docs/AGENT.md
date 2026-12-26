# Agent

Trợ lý hỏi đáp trong `data-pipeline/agent/`, dựng bằng LangGraph. Người dùng hỏi qua khung chat trên web (cổng 3333) hoặc giao diện Streamlit. Nguyên tắc: mọi con số phải lấy từ dữ liệu hệ thống, không bịa và không khuyên mua bán.

## 1. Luồng xử lý

```mermaid
flowchart LR
    U["Câu hỏi"] --> I["intent_analyzer<br/>nhận ý định bằng từ khoá"]
    I --> G["gather<br/>gọi công cụ, tra khái niệm"]
    G --> S["synthesizer<br/>mẫu câu hoặc LLM"]
    S --> K{"guardrail"}
    K -->|đạt| R["Câu trả lời của LLM"]
    K -->|không đạt| T["Câu trả lời theo mẫu"]
```

Đồ thị có ba nút; guardrail chạy bên trong `synthesizer`.

| File | Việc |
|---|---|
| `graph.py` | Đồ thị, nhận ý định, mẫu câu trả lời |
| `tools.py` | Công cụ lấy dữ liệu |
| `guardrails.py` | Kiểm tra đầu vào và đầu ra |
| `llm.py`, `prompts.py` | Gọi LLM và chỉ dẫn cho LLM |

## 2. Ý định và công cụ

Agent nhận ý định bằng **từ khoá**, không phải để LLM tự chọn công cụ. Một câu hỏi có thể khớp nhiều ý định.

| Ý định | Khi nào | Công cụ |
|---|---|---|
| `MARKET_DATA` | Mặc định, khi không khớp ý nào khác | `get_latest_market_data` |
| `EXPLAIN_PREDICTION` | Hỏi vì sao, dự báo, yếu tố, tăng giảm | `get_xai_explanation` và dữ liệu thị trường |
| `DRIFT` | Hỏi drift, mô hình, huấn luyện lại | `check_drift_status` |

- Dữ liệu thị trường luôn được kèm theo. Một công cụ lỗi không làm hỏng các công cụ khác.
- Lời chào và câu hỏi về chức năng được trả lời ngay, không gọi công cụ hay LLM.
- Câu hỏi khái niệm (drift, SHAP, DXY...) tra từ `config/concepts.yaml` và bảng thuật ngữ có sẵn.
- `get_gold_prediction` và `trigger_retrain_task` có trong `tools.py` nhưng đồ thị chưa gọi.

## 3. Tạo câu trả lời

1. Hệ thống luôn dựng sẵn một câu trả lời theo mẫu từ dữ liệu công cụ.
2. Có khóa API thì LLM diễn đạt lại: thử Claude trước, lỗi thì sang Gemini.
3. Câu của LLM phải qua guardrail. Không đạt, hoặc không gọi được LLM, thì dùng câu theo mẫu.

## 4. Guardrail

| Lớp | Kiểm tra |
|---|---|
| Đầu vào | Chặn câu đòi bỏ quy tắc, hỏi chỉ dẫn nội bộ, khóa API, mật khẩu; bỏ ký tự thẻ trong câu hỏi |
| Số liệu | Mọi số phải có trong dữ liệu công cụ, sai lệch tối đa 2% |
| Trích dẫn | Đoạn trong ngoặc kép phải có thật trong dữ liệu |
| Nội dung | Không lộ chỉ dẫn nội bộ, không khuyên mua bán trực tiếp |
| Cuối câu | Luôn kèm câu "không phải lời khuyên đầu tư" |

API chat giới hạn 500 ký tự mỗi câu hỏi và 15 câu mỗi phút cho mỗi địa chỉ IP.

## 5. Cấu hình (`data-pipeline/.env`)

| Biến | Ý nghĩa |
|---|---|
| `M2_XAI_URL`, `M3_CONTINUAL_URL` | Địa chỉ API của `ocl-xai`; `run_project.py` tự đặt. Để trống thì trả số mô phỏng, có ghi rõ trong câu trả lời theo mẫu |
| `ANTHROPIC_API_KEY`, `LLM_MODEL` | Claude |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini, dùng khi không có hoặc lỗi Claude |
| `USE_LLM_SYNTH` | `false` để chỉ dùng mẫu câu |

## 6. Thử nhanh

Khi web đang chạy:

```powershell
Invoke-RestMethod http://127.0.0.1:3333/api/v1/chat -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes('{"query":"Vì sao dự báo như vậy?"}'))
```

Test: `tests/test_agent.py`.

## 7. Giới hạn

- Câu hỏi diễn đạt lạ, không chứa từ khoá, được coi là hỏi giá thị trường.
- Không nhớ lịch sử hội thoại: mỗi câu hỏi được xử lý riêng.
- Guardrail so độ lớn, không so dấu tăng giảm. Số nguyên từ 31 trở xuống, năm, 95 và 100 không bị kiểm tra.
- Không có dữ liệu tin tức; bối cảnh địa chính trị chỉ lấy từ chỉ số GPR.
