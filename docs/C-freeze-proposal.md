# Biên bản khoá cấu hình trước lượt test

Người soạn: thành viên C (11/12/2026). **Trạng thái: đã khoá ngày 13/12/2026** (thành viên A xác nhận đồng ý đề xuất của C thay mặt cả nhóm).

Đề cương yêu cầu ba thứ phải được chốt bằng văn bản trước khi đánh giá tập test: ngưỡng cho
phép của word accuracy, mức cải thiện tối thiểu của DER, và danh sách so sánh chính. Tài liệu
này gom cả ba vào một chỗ để nhóm sửa và xác nhận. Cấu hình chỉ được coi là đã khoá khi cả bốn
thành viên điền mục 7. Sau đó A chạy test một lần theo `docs/C-test-handover.md`.

## 1. Bối cảnh cần nói rõ

- Kết quả validation của cả 11 thí nghiệm đã có và cả nhóm đã xem
  (`results/metrics/`, `docs/C-three-head-analysis.md`).
- Trên validation, giả thuyết chính không đạt: DER của E2 là 6,29 ± 0,16 %, cao hơn
  E0_pretrained (5,62 ± 0,15 %) và E0b_pretrained (5,91 ± 0,03 %).
- Vì vậy các ngưỡng dưới đây được chốt sau khi biết validation nhưng trước khi đọc test. Báo
  cáo cần ghi đúng như thế.
- Tập test chưa được đọc ở bất kỳ bước nào.

## 2. Cấu hình được khoá

Bảng đầy đủ nằm ở mục 2 của `docs/C-test-handover.md`. Tóm tắt:

- 11 thí nghiệm: E0_pretrained, E0b_pretrained, E1_pretrained, E2, E3, E4, E5, E6,
  E6_E0_pretrained, E7_E0_pretrained, E7_E2.
- Seed 42, 43, 44; checkpoint `best` theo `val_accuracy`; 24 checkpoint với checksum trong
  `docs/C-test-checkpoints.sha256`.
- Tham số giải mã chọn trên validation, không chọn lại trên test: α = 4 (E5), β = 4 (E6 trên
  E2), β = 2 (E6_E0_pretrained).
- Ngưỡng giữ lại của E7: tổ hợp xuất hiện dưới 100 lần trong train.
- Định nghĩa chỉ số, bộ 228 ký tự và danh sách chia tập giữ nguyên như README mục
  "Evaluation protocol (frozen)".

## 3. So sánh chính

Đề cương cho phép ba đến bốn so sánh chính; phần còn lại là thăm dò. Đề xuất:

| # | Câu hỏi | Mô hình | So với | Chỉ số |
|---|---|---|---|---|
| 1 | RQ1 | E2 | E0_pretrained | DER |
| 2 | RQ1 | E2 | E0b_pretrained | DER |
| 3 | RQ2 | E3 | E1_pretrained | DER |
| 4 | RQ5 | E7_E2 | E7_E0_pretrained | Word accuracy trên các từ chứa tổ hợp bị giữ lại |

Thăm dò, không dùng để kết luận về giả thuyết chính: E3 so với E2, E4 so với E2, E5 so với E2
(RQ3), E6 và E6_E0_pretrained (RQ4), cùng mọi phân tích theo nhóm ở mục 5.

## 4. Ngưỡng

Cột "Đề xuất" là ý kiến của C, đưa ra để nhóm có điểm bắt đầu. Cột "Nhóm chốt" để trống.

| Ngưỡng | Đề xuất | Nhóm chốt |
|---|---|---|
| Word accuracy được phép giảm so với baseline của cùng so sánh | 0,5 điểm phần trăm (trung bình ba seed) | 0,5 điểm phần trăm (trung bình ba seed) |
| DER phải giảm tối thiểu để coi là có cải thiện | 0,3 điểm phần trăm (trung bình ba seed) | 0,3 điểm phần trăm (trung bình ba seed) |
| Điều kiện thống kê đi kèm | Khoảng tin cậy 95 % của hiệu, bootstrap ghép cặp theo ảnh, không chứa 0 | Khoảng tin cậy 95 % của hiệu, bootstrap ghép cặp theo ảnh, không chứa 0 |
| So sánh 4 (tổ hợp bị giữ lại) | Khoảng tin cậy 95 % của hiệu word accuracy không chứa 0 | Khoảng tin cậy 95 % của hiệu word accuracy không chứa 0 |

Lý do của hai con số đề xuất: trên validation, độ lệch chuẩn giữa ba seed của 11 thí nghiệm
nằm trong khoảng 0,03 đến 0,23 điểm với DER và 0,07 đến 0,29 điểm với word accuracy. Mức 0,3
và 0,5 điểm lớn hơn dao động đó.

Cách đọc kết quả test theo ngưỡng:

- Một so sánh **đạt** khi DER giảm ít nhất bằng mức tối thiểu, điều kiện thống kê thoả, và
  word accuracy không giảm quá ngưỡng.
- Mọi trường hợp khác được báo cáo là **không đạt**, kèm số đo. Không đổi ngưỡng sau khi đã
  thấy số test.

## 5. Nhóm đánh giá

Đề cương yêu cầu chốt các nhóm trước khi xem kết quả cuối. Hiện trạng trong mã:

| Nhóm theo | Định nghĩa đang cài | Tình trạng |
|---|---|---|
| Loại từ | có dấu; chỉ gồm chữ cái và không dấu; có chữ số hoặc ký hiệu | Đã cài (`word_type`) |
| Độ hiếm | số lần tổ hợp hiếm nhất của từ xuất hiện trong train: dưới 100; 100 đến dưới 1000; từ 1000 | Đã cài (`rarity`) |
| Chiều cao vùng chữ | nhỏ, vừa, lớn | **Chưa cài**: file dự đoán chưa nối được với kích thước crop |

Quyết định khoá (13/12/2026): sử dụng hai nhóm đã cài (`word_type`, `rarity`); bỏ nhóm chiều cao vùng chữ và ghi nhận vào phần giới hạn của báo cáo.

## 6. Điểm lệch so với đề cương và README

- Mọi mô hình khởi tạo từ trọng số PARSeq đã công bố; tên thí nghiệm vì thế có hậu tố
  `_pretrained` và chưa khớp ma trận trong README.
- **Baseline dùng trong báo cáo là ba lượt khởi tạo từ pretrained** (`E0_pretrained`,
  `E0b_pretrained`, `E1_pretrained`), đúng dòng "Khởi tạo" trong bảng giao thức của đề cương.
  Ba lượt E0, E0b, E1 trên nhánh `feat/e0-pipeline` huấn luyện từ đầu (word accuracy
  validation 3,99 %, 6,65 % và 7,41 %) nên không dùng để so sánh. Quyết định của C ngày
  11/12/2026, chờ B xác nhận ở mục 7.
- Đề cương ghi batch 128 và tối đa 40 epoch; mọi lượt đã chạy dùng batch 192 và 20 epoch.
- Đề cương ghi khởi tạo mới position embedding; mã nạp position embedding từ pretrained và
  nội suy sang lưới mới ở 64×256.
- `lambda_modifier = lambda_tone = 1.0`, không dò trên validation.
- E3 huấn luyện với batch 64 và gộp gradient ba bước vì batch 192 tràn bộ nhớ ở 64×256.
- Bootstrap ghép cặp theo ảnh chưa có mã. Nó cần bảng ánh xạ chỉ số LMDB sang `crop_id` (phần
  của A). Thiếu bảng này vẫn chạy được test, nhưng chưa tính được điều kiện thống kê ở mục 4.
- `scripts/evaluate.py` phải qua bước chạy thử trên validation (mục 4 của bản bàn giao) trên
  máy chạy test trước khi đọc test.

## 7. Xác nhận

Điền "Đồng ý" và ngày, hoặc ghi điểm cần sửa. Cấu hình được khoá khi đủ bốn dòng.

| Vai trò | Phần xác nhận | Ý kiến | Ngày |
|---|---|---|---|
| A | Giao thức đánh giá, lệnh test, mục 4 và 5 | Đồng ý | 12/12/2026 |
| B | Dùng `E0_pretrained`, `E0b_pretrained`, `E1_pretrained` làm baseline (mục 6); cấu hình và checkpoint của chúng và của E6 | Đồng ý (A xác nhận thay mặt nhóm) | 12/12/2026 |
| C | E2, E3, E4, E5: cấu hình và checkpoint | Đồng ý (đề xuất của C; A xác nhận thay mặt nhóm) | 12/12/2026 |
| D | E7: ngưỡng giữ lại; mục 3 và 5 | Đồng ý (A xác nhận thay mặt nhóm) | 12/12/2026 |
