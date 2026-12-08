"""Thử nghiệm offline vs online vs online + continual trên 4 model (``final/experiment_protocol.md``).

- ``config``     đọc ``experiment.yaml`` / ``tuned.yaml`` / ``detectors.yaml``
- ``data``       snapshot → mảng numpy, chuẩn hoá đóng băng, các mặt nạ (đề thi, chế độ, roll)
- ``models``     4 model với cùng một giao diện (train / predict / clone)
- ``continual``  lớp continual của P3: bộ nhớ replay + bộ phát hiện drift + tăng tốc học
- ``runner``     chạy P1/P2/P3 chung một lượt prequential (test-then-train, trễ nhãn 1 phiên)
- ``metrics``    DA/MSE/MAE/RMSE, chênh lệch theo cặp, ma trận quên
- ``calibrate_detectors`` / ``tune`` / ``run`` / ``evaluate`` / ``report``: các script chạy
  (python -m final.experiment.<tên>)
- ``variants`` / ``tables``: đối chiếu biến thể P3 và bảng tổng hợp (bổ sung sau kết quả)
- ``forecast``: dự báo hằng ngày SGD + P3 cho demo, ghi JSON cho M1 (không thuộc protocol)
- ``figures``, ``drift_figure``: hình cho chương kết quả, vẽ lại từ file kết quả đã có
- ``cost``, ``min_storage``: thời gian cập nhật và dữ liệu phải lưu của từng pipeline (Bảng 3-5)
"""
