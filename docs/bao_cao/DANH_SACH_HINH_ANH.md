# Danh sách hình ảnh của báo cáo ĐATN và hướng dẫn tạo lại

Tệp này đi kèm `docs/Dan y.docx`. Số hình là số trong báo cáo (Word đánh số liên tục Hình 1, 2, …).
Mọi ảnh đang dùng nằm trong `docs/bao_cao/figures/`. Mọi lệnh chạy từ thư mục gốc `C:\DATN` trừ khi ghi khác.

Trạng thái:
- **Đã tạo**: ảnh đã có và đã chèn vào báo cáo.
- **Có sẵn trong repo**: ảnh do code ocl-xai sinh ra từ trước, đã chèn.
- **CẦN LÀM**: trong báo cáo đang là ô trống tô vàng `[CHÈN HÌNH: …]`, cần chụp/tạo rồi chèn.

## Chuẩn bị môi trường cho các script vẽ hình của báo cáo

```bat
pip install matplotlib pandas numpy scipy pyyaml pillow
```

Các script vẽ hình của báo cáo nằm ở `docs/bao_cao/scripts/` (không đụng vào code của các module).

## Bảng tổng hợp

| Hình | Nội dung | Tệp ảnh | Trạng thái | Cách tạo lại |
|---|---|---|---|---|
| 1 | Kiến trúc tổng thể 3 module | kien_truc_tong_the.png | Đã tạo | A |
| 2 | Đánh giá tuần tự (prequential) | prequential.png | Đã tạo | A |
| 3 | Các bước của Context Engine | context_engine.png | Đã tạo | A |
| 4 | Luồng thu thập, xử lý, lưu trữ dữ liệu M1 | luong_du_lieu_m1.png | Đã tạo | A |
| 5 | Giá vàng 2003–2026 + 8 chế độ thị trường | gia_vang_che_do.png | Đã tạo (dữ liệu thật, snapshot 06/11/2026) | B |
| 6 | Phân phối lợi suất log + độ biến động 20 phiên | phan_phoi_loi_suat.png | Đã tạo (dữ liệu thật) | B |
| 7 | Ma trận tương quan 21 đặc trưng | tuong_quan_21_dac_trung.png | Đã tạo (dữ liệu thật) | B |
| 8 | Ba pipeline P1/P2/P3 | ba_pipeline.png | Đã tạo | A |
| 9 | Chênh lệch \|sai số\| cộng dồn (SGD, thiết kế A) | fig1_cum_abs_error_A_sgd.png | Có sẵn trong repo | C |
| 10 | Mốc drift P3 + độ biến động | fig2_drift_volatility_A_sgd.png | Có sẵn trong repo | C |
| 11 | Ma trận quên 8×8 | fig5_forgetting_A_sgd.png | Có sẵn trong repo | C |
| 12 | Chi phí cập nhật P2/P3 | chi_phi_cap_nhat.png | Đã tạo (số liệu thật từ run_info.json) | D |
| 13 | MAE so với trung bình lịch sử, 4×5×5 | fig4_mae_vs_hist_mean.png | Có sẵn trong repo | C |
| 14 | SHAP waterfall phiên 06/11/2026 | shap_waterfall.png | Có sẵn (docs/luu_tru/report_ban_nhap/figures) | E |
| 15 | Tỉ phần 10 concept phiên 06/11/2026 | shap_concept_bar.png | Có sẵn (docs/luu_tru/report_ban_nhap/figures) | E |
| 16 | Tổng trọng số theo concept qua thời gian | fig3_weights_by_concept_A_sgd.png | Có sẵn trong repo | C |
| 17 | Biểu đồ tuần tự luồng dự báo + giải thích | luong_xai_sequence.png | Đã tạo | A |
| 18 | Đồ thị xử lý của AI Agent (LangGraph) | langgraph_agent.png | Đã tạo | A |
| 19 | Ảnh chụp trang tổng quan web | demo_dashboard.png | **CẦN LÀM** | F |
| 20 | Ảnh chụp khung hội thoại AI Agent | demo_chat.png | **CẦN LÀM** | F |

## Hướng dẫn từng cách

### A. Sơ đồ minh họa (Hình 1, 2, 3, 4, 8, 17, 18)

```bat
python docs\bao_cao\scripts\diagrams_min.py docs\bao_cao\figures
```

Chỉ cần chạy `diagrams_min.py` (`diagrams.py` là bản cũ nhiều chữ, không còn dùng). Script vẽ 7 sơ đồ
còn lại bằng bản tối giản: mỗi khối chỉ còn tên ngắn, các luồng được đánh số ①②③…, phần mô tả chi tiết của từng số nằm
trong nội dung báo cáo ngay dưới hình. Nếu sửa số thứ tự trong sơ đồ thì sửa danh sách đánh số tương ứng trong
`input.md`. Muốn sơ đồ đẹp hơn có thể vẽ lại bằng draw.io theo đúng các khối và số trong ảnh.

### B. Hình dữ liệu (Hình 5, 6, 7) và các bảng số liệu tự tính

```bat
python docs\bao_cao\scripts\datafigs.py C:\DATN docs\bao_cao\figures
```

Script đọc `ocl-xai/final/data/snapshot_2026-11-06/` và `ocl-xai/final/results/A/sgd/seed1/`, vẽ 3 hình và in ra
màn hình: thống kê mô tả lợi suất (Bảng 6), MAE theo 8 chế độ (Bảng 13), tỉ lệ đồng thuận lý thuyết (Bảng 18).

### C. Hình kết quả của ocl-xai (Hình 9, 10, 11, 13, 16)

```bat
cd ocl-xai
python -m final.experiment.figures --bare
```

Ảnh ghi vào `ocl-xai/final/results/figures/`. Báo cáo hiện dùng bản **có tiêu đề**; nên chạy lại với `--bare` (bỏ
tiêu đề, dòng hướng dẫn, ghi chú nguồn) để chèn vào luận văn cho gọn, rồi chép đè vào `docs/bao_cao/figures/` và
thay ảnh trong Word (chuột phải vào ảnh → Change Picture). `--only 1 3` để vẽ riêng hình 1 và 3 của script.
Không cần chạy lại thí nghiệm: script vẽ lại từ các tệp kết quả đã có.

### D. Hình chi phí cập nhật (Hình 12)

```bat
python docs\bao_cao\scripts\costfig.py docs\bao_cao\figures
```

Số liệu đang ghi cứng trong script, lấy từ khóa `cost` của `ocl-xai/final/results/A/<sgd|pa|arf|sgbr>/seed1/run_info.json`.

### E. Hình SHAP cho một phiên (Hình 14, 15)

1. Tạo Explanation Object trên snapshot (cần `.venv` có CapyMOA + Java như hướng dẫn của ocl-xai):
   ```bat
   cd ocl-xai
   python -m final.experiment.xai_llm --snapshot
   ```
   (Tệp `docs/bao_cao/scripts/explain_demo_out.json` hiện có chính là đầu ra cho phiên 06/11/2026.)
2. Vẽ:
   ```bat
   python docs\bao_cao\scripts\shap_figs.py docs\bao_cao\scripts\explain_demo_out.json docs\bao_cao\figures
   ```

### F. Ảnh chụp giao diện web (Hình 19, 20) — CẦN LÀM

1. Chạy API dự báo của ocl-xai (chế độ snapshot không cần dữ liệu sống):
   ```bat
   cd ocl-xai
   python -m final.experiment.forecast_xai --snapshot
   python -m final.experiment.api --snapshot
   ```
   Khi data-pipeline đã có bảng `features_daily`, có thể bỏ `--snapshot` để dùng dữ liệu sống. Trong `data-pipeline/.env`
   đặt `M2_XAI_URL=http://localhost:8001` và `M3_CONTINUAL_URL=http://localhost:8001`.
2. Ở cửa sổ khác, dựng dữ liệu và chạy web của data-pipeline:
   ```bat
   cd data-pipeline
   python -m scripts.backfill
   streamlit run frontend/app.py
   ```
3. Mở trình duyệt (mặc định http://localhost:8501), phóng to toàn màn hình, chụp:
   - Hình 19: toàn trang (hàng chỉ số, biểu đồ giá 250 phiên, Market Concepts).
   - Hình 20: khung "Hỏi AI Agent" sau khi hỏi 2–3 câu, ví dụ "Tại sao dự báo vàng tăng?", "Giá vàng hôm nay thế
     nào?", "Mô hình có đang drift không?". Đặt `ANTHROPIC_API_KEY` trong `data-pipeline/.env` để có câu trả lời do
     LLM sinh; không có khóa thì agent trả lời bằng mẫu câu.
4. Lưu thành `docs/bao_cao/figures/demo_dashboard.png` và `demo_chat.png`, rồi trong Word bấm vào ô tô vàng
   `[CHÈN HÌNH: …]`, xóa chữ và Insert → Pictures.

## Các số liệu đang giả lập (tô vàng trong báo cáo) cần thay bằng số thật

| Vị trí | Nội dung giả lập | Cách lấy số thật |
|---|---|---|
| Trang bìa, Lời cam đoan | Họ tên, mã SV, lớp, khóa | Điền thông tin nhóm (sửa YAML đầu `input.md` rồi dựng lại, hoặc sửa trực tiếp trong Word) |
| Bảng 8 (môi trường) | CPU, RAM, hệ điều hành | Settings → System → About trên máy chạy thực nghiệm |
| Bảng 19 (độ đo XAI) | Sai số cộng tính, độ ổn định Spearman, độ trung thành, tỉ lệ qua guardrail, độ trễ LLM | Cần viết script đánh giá (chưa có trong repo): duyệt các phiên của `weights_p3.csv` + `features_daily.csv`, tính φ = w·x, so với dự báo trong `predictions.csv`; gọi `xai_llm` cho ~100 phiên và đếm số lần guardrail/mẫu câu |
| Mục 3.3.2 | Đoạn lời giải thích LLM mẫu | Chạy `python -m final.experiment.xai_llm --snapshot` với khóa API, chép đoạn văn trả về |
| Bảng 21 (kịch bản chạy thử) | Đạt/không, độ trễ API, thời gian trả lời agent | Chạy theo mục F, đo bằng trình duyệt (F12 → Network) hoặc `curl -w "%{time_total}" http://localhost:8000/forecast` |

Các số liệu còn lại trong chương 3 (bảng kết quả 4 độ đo, kiểm định, drift, quên, chi phí, xếp hạng, MAE theo chế độ,
tỉ lệ đồng thuận lý thuyết) là **số thật** lấy từ `ocl-xai/final/results/` và snapshot dữ liệu.

## Dựng lại file Word sau khi sửa nội dung

Nội dung gốc của báo cáo là `docs/bao_cao/input.md` (Markdown). Sau khi sửa:

```bat
cd docs\bao_cao
pip install python-docx pyyaml pillow matplotlib
python prep.py input.md input_built.md
python build_report.py input_built.md "..\Dan y.docx"
```

- `prep.py` đổi các tham chiếu `@fig:<tên_ảnh>`, `@tab:<id>` thành số hình/bảng.
- Ảnh thiếu tệp sẽ hiện ô `[CHÈN HÌNH: …]` tô vàng; đặt ảnh đúng tên vào `figures/` rồi dựng lại là ảnh tự vào.
- Đoạn `==…==` trong `input.md` là phần tô vàng (số liệu giả lập); bỏ dấu `==` khi đã thay số thật.
- Mở file Word, chọn **Yes** khi được hỏi cập nhật trường (hoặc Ctrl+A rồi F9) để hiện Mục lục, Danh mục hình, bảng.
