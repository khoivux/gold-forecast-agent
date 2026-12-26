"""Thử nghiệm offline vs online vs online + continual trên 4 model.

- ``config``     đọc ``experiment.yaml`` / ``tuned.yaml`` / ``detectors.yaml``
- ``data``       snapshot → mảng numpy, chuẩn hoá đóng băng, mặt nạ phiên đề thi
- ``models``     4 model với cùng một giao diện (train / predict / clone)
- ``continual``  lớp continual của P3: bộ nhớ replay + bộ phát hiện drift + tăng tốc học
- ``runner``     chạy P1/P2/P3/P3-NR chung một lượt prequential (test-then-train, trễ nhãn 1 phiên); ``Setup`` đọc
                 cấu hình + chuẩn bị dữ liệu một lần cho mọi script
- ``metrics``    DA/MSE/MAE/RMSE
- ``calibrate_detectors`` / ``tune`` / ``run``: các script chạy
  (python -m final.experiment.<tên>)
- ``tables``: bảng tổng hợp 4 pipeline × 4 model (+ dự báo 0, trung bình lịch sử)
- ``forecast``: dự báo hằng ngày SGD + P3 cho demo, ghi JSON cho M1 (không thuộc protocol)
- ``report``: tên model và định dạng số dùng chung
- ``figures``, ``drift_figure``: hình 6 và hình 8 cho chương kết quả
- ``cost``, ``min_storage``: thời gian cập nhật và dữ liệu phải lưu của từng pipeline (Bảng 3-5)
- ``reproduce``: chạy lại mọi kết quả đã lưu và so từng byte
"""
