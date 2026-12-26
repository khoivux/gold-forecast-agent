# OCL-XAI

Thư mục `ocl-xai/`: học online + continual, phát hiện drift, dự báo phiên kế tiếp và giải thích. Module chỉ đọc bảng `features_daily`, không tự tải dữ liệu hay tính feature.

| Thư mục | Nội dung |
|---|---|
| `final/config/` | Cấu hình thí nghiệm, tham số đã chọn, ngưỡng drift, concept |
| `final/experiment/` | Mô hình, vòng học, dự báo, API, bảng và hình |
| `final/xai/` | Đóng góp feature, concept, bằng chứng, lời giải thích |
| `final/results/`, `final/data/snapshot_2026-11-06/` | Kết quả và dữ liệu chốt cho đồ án |
| `experiments/` | Thí nghiệm cũ, `final/` không dùng |

## 1. Bài toán

Dự báo lợi suất log của phiên kế tiếp, ln(P_{t+1} / P_t). Mô hình học nhãn chia cho `vol_20`, rồi nhân lại khi dự báo. Feature được chuẩn hoá z-score và chặn ở ±3.

Mỗi phiên chạy đúng thứ tự: biết kết quả phiên trước, học nó, rồi mới dự báo phiên này. Không chia ngẫu nhiên.

## 2. Bốn cách học

| Pipeline | Cách học |
|---|---|
| P1 | Học một lần rồi đóng băng |
| P2 | Online: học thêm một mẫu sau mỗi phiên |
| P3 | P2 + ôn mẫu cũ + phản ứng khi có drift |
| P3 không replay | P3 nhưng bỏ phần ôn mẫu cũ, dùng để đối chiếu |

Bốn mô hình được so sánh: SGD (mất mát Huber), PA (Passive-Aggressive), ARF, SGBR.

**P3 hoạt động thế nào**

- **Ôn mẫu cũ (replay):** mỗi phiên ôn 2 mẫu từ các đoạn trước, ưu tiên mẫu gần đây. Mỗi đoạn giữ tối đa 500 mẫu.
- **Phát hiện drift:** ADWIN và Page-Hinkley theo dõi ba thứ: sai số dự báo (quan hệ feature và lợi suất), trung bình lợi suất, độ biến động.
- **Phản ứng:** mở đoạn nhớ mới, đặt lại trung bình Polyak, học mỗi mẫu mới 2 lần trong 50 phiên. Bỏ qua drift trong 200 phiên đầu và 50 phiên sau mỗi lần xác nhận.

## 3. Kết quả

MAE (%), thấp hơn là tốt hơn. Thiết kế A chấm 4.487 phiên từ 02/01/2009 đến 05/11/2026; thiết kế B chấm 716 phiên từ 02/01/2024.

| Mô hình | Thiết kế | P1 | P2 | P3 | P3 không replay |
|---|---|---|---|---|---|
| SGD | A | 0,7767 | 0,7761 | 0,7775 | **0,7760** |
| SGD | B | **0,9922** | 0,9937 | 0,9943 | 0,9935 |
| PA | A | 0,7870 | 0,7841 | 0,7859 | **0,7837** |
| ARF | A | 0,7816 | 0,7818 | 0,7842 | **0,7811** |
| SGBR | A | 0,8261 | 0,8246 | 0,8287 | **0,8230** |
| Dự báo 0 | A / B | 0,7772 / 1,0007 | | | |
| Trung bình lịch sử | A / B | 0,7758 / 0,9969 | | | |

- SGD là mô hình tốt nhất. Trong ba pipeline chốt trước, SGD + P2 có hạng trung bình theo 4 thước đo tốt nhất.
- Không tổ hợp nào hơn rõ rệt cách dự báo ngây thơ. SGD + P2 hơn trung bình lịch sử trung bình 0,14%, và thua ở thiết kế A.
- Hệ thống demo dùng **SGD + P3** để có đủ phát hiện drift, replay và thích nghi, không phải vì sai số thấp nhất.

Bảng đầy đủ: `ocl-xai/final/results/metrics_all_pipelines.md` (do script sinh ra).

## 4. Dự báo hằng ngày

`forecast_xai` nạp trạng thái đã lưu, học các phiên mới, dự báo rồi lưu lại; không học lại từ đầu. Chưa có phiên mới thì bỏ qua. Bản chạy hằng ngày theo thiết kế B.

| File trong `final/data/processed/` (không vào git) | Nội dung |
|---|---|
| `forecast_xai_latest.json` | Dự báo và giải thích mới nhất |
| `forecast_state.pkl.gz` | Trạng thái mô hình để hôm sau học tiếp |
| `forecast_log.csv` | Mỗi phiên một dòng, kết quả thật tự điền |

## 5. Giải thích (XAI)

```mermaid
flowchart LR
    A["Đóng góp từng feature<br/>φ = w · x · σ20"] --> B["Gộp thành<br/>10 concept"]
    B --> C["Bằng chứng<br/>từ mẫu câu YAML"]
    C --> D["LLM diễn đạt<br/>hoặc mẫu câu"]
```

- Mô hình tuyến tính nên φ là giá trị SHAP chính xác (coi các feature độc lập), không phải ước lượng.
- Điểm concept là tổng có dấu của các feature trong nhóm: dương đẩy dự báo tăng, âm kéo giảm. Mức độ theo tỉ phần: mạnh từ 20%, vừa từ 10%, còn lại nhẹ.
- Trọng số trái dấu lý thuyết được ghi ở `explanation_drift`.
- Khoảng tin cậy 95% tính từ sai số 60 phiên gần nhất.
- LLM (Claude, dự phòng Gemini) chỉ diễn đạt lại. Câu trả lời có số không nằm trong dữ liệu thì bị bỏ và thay bằng mẫu câu.

## 6. API cổng 3334

| Endpoint | Trả về |
|---|---|
| `GET /api/v1/dashboard` | Dữ liệu cho trang web |
| `GET, POST /api/v1/xai/explain` | Dự báo, concept, bằng chứng, lời giải thích |
| `GET /api/v1/predict`, `/api/v1/forecast` | Chỉ dự báo; toàn bộ JSON |
| `GET /api/v1/continual/drift-status` | Trạng thái drift và hiệu năng gần đây |
| `POST /api/v1/continual/retrain` | Học phiên mới; `?force=true` để ép chạy |
| `GET /api/v1/continual/retrain/{task_id}` | Trạng thái lần học |

Chạy riêng module này thì cổng mặc định là 8001; `run_project.py` đặt 3334.

## 7. Lệnh (chạy trong `ocl-xai/`)

```powershell
.venv\Scripts\python.exe -m final.experiment.forecast_xai              # học phiên mới và dự báo
.venv\Scripts\python.exe -m final.experiment.forecast_xai --rebuild    # học lại từ 2003
.venv\Scripts\python.exe -m final.experiment.api --port 3334           # bật API
.venv\Scripts\python.exe -m final.experiment.tables                    # dựng lại bảng kết quả
.venv\Scripts\python.exe -m final.experiment.reproduce                 # chạy lại và so với kết quả đã lưu
```

Chạy lại thí nghiệm từ đầu theo thứ tự: `calibrate_detectors`, `tune`, `run --design A`, `run --design B`, `tables`.
