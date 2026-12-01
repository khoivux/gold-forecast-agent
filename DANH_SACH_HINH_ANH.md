# Danh sách hình ảnh của báo cáo ĐATN và hướng dẫn tạo lại

Tệp này đi kèm `docs/Dan y.docx`. Số hình là số trong báo cáo (Word đánh số liên tục Hình 1, 2, …).
Mọi ảnh đang dùng nằm trong `docs/bao_cao/figures/`. Mọi lệnh chạy từ thư mục gốc `C:\DATN` trừ khi ghi khác.

Trạng thái:
- **Đã tạo**: ảnh đã có và đã chèn vào báo cáo.
- **Có sẵn trong repo**: ảnh do code module-3 sinh ra từ trước, đã chèn.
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
| 8 | Lược đồ đồ thị tri thức | luoc_do_kg.png | Đã tạo | A |
| 9 | Ba pipeline P1/P2/P3 | ba_pipeline.png | Đã tạo | A |
| 10 | Chênh lệch \|sai số\| cộng dồn (SGD, thiết kế A) | fig1_cum_abs_error_A_sgd.png | Có sẵn trong repo | C |
| 11 | Mốc drift P3 + độ biến động | fig2_drift_volatility_A_sgd.png | Có sẵn trong repo | C |
| 12 | Ma trận quên 8×8 | fig5_forgetting_A_sgd.png | Có sẵn trong repo | C |
| 13 | Chi phí cập nhật P2/P3 | chi_phi_cap_nhat.png | Đã tạo (số liệu thật từ run_info.json) | D |
| 14 | MAE so với trung bình lịch sử, 4×5×5 | fig4_mae_vs_hist_mean.png | Có sẵn trong repo | C |
| 15 | SHAP waterfall phiên 06/11/2026 | shap_waterfall.png | Có sẵn (docs/report/figures) | E |
| 16 | Tỉ phần 10 concept phiên 06/11/2026 | shap_concept_bar.png | Có sẵn (docs/report/figures) | E |
| 17 | Tổng trọng số theo concept qua thời gian | fig3_weights_by_concept_A_sgd.png | Có sẵn trong repo | C |
| 18 | Biểu đồ tuần tự luồng dự báo + giải thích | luong_xai_sequence.png | Đã tạo | A |
| 19 | Đồ thị xử lý của AI Agent (LangGraph) | langgraph_agent.png | Đã tạo | A |
| 20 | Ảnh chụp trang tổng quan web | demo_dashboard.png | **CẦN LÀM** | F |
| 21 | Ảnh chụp khung hội thoại AI Agent | demo_chat.png | **CẦN LÀM** | F |
| 22 | Ảnh chụp trực quan hóa đồ thị tri thức | demo_kg.png | **CẦN LÀM** | G |

## Hướng dẫn từng cách

### A. Sơ đồ minh họa (Hình 1, 2, 3, 4, 8, 9, 18, 19)

```bat
python docs\bao_cao\scripts\diagrams.py docs\bao_cao\figures
```

Muốn sửa chữ/bố cục thì sửa trực tiếp các hàm `box(...)`, `arrow(...)` trong `diagrams.py` rồi chạy lại. Nếu muốn sơ
đồ đẹp hơn, có thể vẽ lại bằng draw.io theo đúng các khối trong ảnh.

### B. Hình dữ liệu (Hình 5, 6, 7) và các bảng số liệu tự tính

```bat
python docs\bao_cao\scripts\datafigs.py C:\DATN docs\bao_cao\figures
```

Script đọc `module-3/final/data/snapshot_2026-11-06/` và `module-3/final/results/A/sgd/seed1/`, vẽ 3 hình và in ra
màn hình: thống kê mô tả lợi suất (Bảng 6), MAE theo 8 chế độ (Bảng 13), tỉ lệ đồng thuận lý thuyết (Bảng 18).

### C. Hình kết quả của module-3 (Hình 10, 11, 12, 14, 17)

```bat
cd module-3
python -m final.experiment.figures --bare
```

Ảnh ghi vào `module-3/final/results/figures/`. Báo cáo hiện dùng bản **có tiêu đề**; nên chạy lại với `--bare` (bỏ
tiêu đề, dòng hướng dẫn, ghi chú nguồn) để chèn vào luận văn cho gọn, rồi chép đè vào `docs/bao_cao/figures/` và
thay ảnh trong Word (chuột phải vào ảnh → Change Picture). `--only 1 3` để vẽ riêng hình 1 và 3 của script.
Không cần chạy lại thí nghiệm: script vẽ lại từ các tệp kết quả đã có.

### D. Hình chi phí cập nhật (Hình 13)

```bat
python docs\bao_cao\scripts\costfig.py docs\bao_cao\figures
```

Số liệu đang ghi cứng trong script, lấy từ khóa `cost` của `module-3/final/results/A/<sgd|pa|arf|sgbr>/seed1/run_info.json`.

### E. Hình SHAP cho một phiên (Hình 15, 16)

1. Tạo Explanation Object trên snapshot (cần `.venv` có CapyMOA + Java như hướng dẫn của module-3):
   ```bat
   cd module-3
   python -m final.experiment.xai_llm --snapshot
   ```
   (Tệp `module-3/explain_demo_out.json` hiện có chính là đầu ra cho phiên 06/11/2026.)
2. Vẽ:
   ```bat
   python docs\bao_cao\scripts\shap_figs.py module-3\explain_demo_out.json docs\bao_cao\figures
   ```

### F. Ảnh chụp giao diện web (Hình 20, 21) — CẦN LÀM

1. Chạy API dự báo của module-3 (chế độ snapshot không cần dữ liệu sống):
   ```bat
   cd module-3
   python -m final.experiment.forecast_xai --snapshot
   python -m final.experiment.api --snapshot
   ```
2. Ở cửa sổ khác, dựng dữ liệu và chạy web của module-1:
   ```bat
   cd module-1
   python -m scripts.backfill
   python -m scripts.sync_knowledge_graph
   streamlit run frontend/app.py
   ```
3. Mở trình duyệt (mặc định http://localhost:8501), phóng to toàn màn hình, chụp:
   - Hình 20: toàn trang (hàng chỉ số, biểu đồ giá 250 phiên, Market Concepts, Evidence).
   - Hình 21: khung "Hỏi AI Agent" sau khi hỏi 2–3 câu, ví dụ "Tại sao dự báo vàng tăng?", "Có tin địa chính trị nào
     đáng chú ý?", "Mô hình có đang drift không?". Đặt `ANTHROPIC_API_KEY` trong `module-1/.env` để có câu trả lời do
     LLM sinh; không có khóa thì agent trả lời bằng mẫu câu.
4. Lưu thành `docs/bao_cao/figures/demo_dashboard.png` và `demo_chat.png`, rồi trong Word bấm vào ô tô vàng
   `[CHÈN HÌNH: …]`, xóa chữ và Insert → Pictures.

### G. Trực quan hóa đồ thị tri thức (Hình 22) — CẦN LÀM

Giao diện Streamlit hiện chưa có khung vẽ đồ thị tri thức, nhưng module-1 đã có hàm `agent.tools.get_kg_visualization(date)`
trả JSON gồm `nodes`, `edges`. Hai cách:
- Gọi hàm đó trong Python, dán JSON vào một công cụ vẽ đồ thị (ví dụ networkx + matplotlib, hoặc pyvis) và chụp ảnh
  đồ thị con quanh một ngày nhiều tin (ví dụ một ngày có GPR cao).
- Hoặc bổ sung một tab hiển thị đồ thị vào web rồi chụp màn hình (việc này là sửa code module-1, nhóm tự quyết).

Nếu không kịp, có thể bỏ Hình 22 và đoạn nhắc tới nó ở mục 3.4.2.

## Các số liệu đang giả lập (tô vàng trong báo cáo) cần thay bằng số thật

| Vị trí | Nội dung giả lập | Cách lấy số thật |
|---|---|---|
| Trang bìa, Lời cam đoan | Họ tên, mã SV, lớp, khóa | Điền thông tin nhóm (sửa YAML đầu `input.md` rồi dựng lại, hoặc sửa trực tiếp trong Word) |
| Mục 3.1.4 | Số nút/cạnh đồ thị tri thức, số tin bài | `sqlite3 module-1/data/*.sqlite "select count(*) from kg_nodes; select count(*) from kg_edges; select count(*) from news_evidence;"` (đường dẫn CSDL xem `module-1/data_agent/config.py`, biến `SQLITE_PATH`) |
| Bảng 8 (môi trường) | CPU, RAM, hệ điều hành | Settings → System → About trên máy chạy thực nghiệm |
| Bảng 19 (độ đo XAI) | Sai số cộng tính, độ ổn định Spearman, độ trung thành, tỉ lệ qua guardrail, độ trễ LLM | Cần viết script đánh giá (chưa có trong repo): duyệt các phiên của `weights_p3.csv` + `features_daily.csv`, tính φ = w·x, so với dự báo trong `predictions.csv`; gọi `xai_llm` cho ~100 phiên và đếm số lần guardrail/mẫu câu |
| Mục 3.3.2 | Đoạn lời giải thích LLM mẫu | Chạy `python -m final.experiment.xai_llm --snapshot` với khóa API, chép đoạn văn trả về |
| Bảng 21 (kịch bản chạy thử) | Đạt/không, độ trễ API, thời gian trả lời agent | Chạy theo mục F, đo bằng trình duyệt (F12 → Network) hoặc `curl -w "%{time_total}" http://localhost:8000/forecast` |

Các số liệu còn lại trong chương 3 (bảng kết quả 4 độ đo, kiểm định, drift, quên, chi phí, xếp hạng, MAE theo chế độ,
tỉ lệ đồng thuận lý thuyết) là **số thật** lấy từ `module-3/final/results/` và snapshot dữ liệu.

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
