"""Thử nghiệm offline vs online vs online + continual trên 4 model (``final/experiment_protocol.md``).

- ``config``     đọc ``experiment.yaml`` / ``tuned.yaml`` / ``detectors.yaml``
- ``data``       snapshot → mảng numpy, chuẩn hoá đóng băng, các mặt nạ (đề thi, chế độ, roll)
- ``models``     4 model với cùng một giao diện (train / predict / clone)
- ``continual``  lớp continual của P3: bộ nhớ replay + bộ phát hiện drift + tăng tốc học
- ``runner``     chạy P1/P2/P3 chung một lượt prequential (test-then-train, trễ nhãn 1 phiên)
- ``metrics``    DA/MSE/MAE/RMSE, Diebold–Mariano, McNemar, Pesaran–Timmermann, Holm, ma trận quên
- ``calibrate_detectors`` / ``tune`` / ``run`` / ``evaluate`` / ``report``: các script chạy
  (python -m final.experiment.<tên>)
"""
