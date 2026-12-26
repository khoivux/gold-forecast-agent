# Tài liệu dự án

Mọi tài liệu của dự án nằm trong thư mục này. Mã nguồn: `data-pipeline/` (dữ liệu, feature, Agent, web; trước là `module-1`) và `ocl-xai/` (học online + continual, dự báo, XAI; trước là `module-3`).

## Bắt đầu

| Tài liệu | Nội dung |
|---|---|
| [INSTALL.md](INSTALL.md) | Cài đặt, chạy, tự chạy hằng ngày, lỗi thường gặp |
| [tong_quan/](tong_quan/) | [Định hướng dự án](tong_quan/dinh_huong_du_an.md), [đề cương](tong_quan/project_proposal_summary.md), [tài liệu chi tiết](tong_quan/final_document.md) |
| [kien_truc/](kien_truc/) | [Kiến trúc và luồng dữ liệu](kien_truc/system_architecture_and_data_flow.md), sơ đồ tuần tự (`.puml`) |

## data-pipeline

| Tài liệu | Nội dung |
|---|---|
| [README.md](data-pipeline/README.md) | Tổng quan module, cấu trúc mã nguồn, PostgreSQL |
| [data_catalog.md](data-pipeline/data_catalog.md) | Nguồn dữ liệu, 21 feature, quy tắc chống rò rỉ |
| [m1_m2_collaboration_spec.md](data-pipeline/m1_m2_collaboration_spec.md) | Hợp đồng giao tiếp giữa các module |
| [CHANGELOG_M1.md](data-pipeline/CHANGELOG_M1.md) | Nhật ký thay đổi |
| [BaoCao_Module1_DuLieu.md](data-pipeline/BaoCao_Module1_DuLieu.md) | Báo cáo phần dữ liệu |

## ocl-xai

| Tài liệu | Nội dung |
|---|---|
| [README.md](ocl-xai/README.md) | Tổng quan module, cách chạy thí nghiệm và dự báo |
| [XAI_INTEGRATION.md](ocl-xai/XAI_INTEGRATION.md) | Dự báo + XAI + LLM cho web |
| [dac_ta_online_continual.md](ocl-xai/dac_ta_online_continual.md) | Đặc tả gốc của phần học online + continual |
| [feature_shortlist.md](ocl-xai/feature_shortlist.md) | Quá trình chọn feature |
| [code_can_dung_va_thua.md](ocl-xai/code_can_dung_va_thua.md) | Phần code nào báo cáo đang dùng |
| [KET_QUA_gold_inr8.md](ocl-xai/KET_QUA_gold_inr8.md) | Thử nghiệm phụ với giá vàng INR |

Bảng kết quả do script sinh ra (`metrics_all_pipelines.md`, `summary.md`) vẫn nằm trong `ocl-xai/**/results/`, vì script ghi và đối chiếu chúng tại đó.

## Báo cáo đồ án

| Tài liệu | Nội dung |
|---|---|
| [bao_cao/quyen/](bao_cao/quyen/) | Quyển đồ án (Word, PDF, bản chữ), slide |
| [bao_cao/demo/](bao_cao/demo/) | Video và ảnh demo |
| [bao_cao/input.md](bao_cao/input.md) | Bản md của báo cáo |
| [bao_cao/DANH_SACH_HINH_ANH.md](bao_cao/DANH_SACH_HINH_ANH.md) | Danh sách hình và cách vẽ lại |
| [bao_cao/doi_chieu_quyen_do_an_va_code.md](bao_cao/doi_chieu_quyen_do_an_va_code.md) | Đối chiếu quyển với code |
| [references/](references/) | Tài liệu tham khảo |

## Lưu trữ

[luu_tru/](luu_tru/) giữ tài liệu cũ để tra lịch sử, không còn cập nhật: thiết kế ban đầu của data-pipeline, sổ thí nghiệm vòng 1–38 của ocl-xai, dàn ý và các bản nháp báo cáo cũ. Tên `module-1`, `module-3` trong đó được giữ nguyên.
