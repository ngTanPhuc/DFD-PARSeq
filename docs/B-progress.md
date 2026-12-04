**E0b là gì**: README chỉ ghi "Split-sequence baseline", không có chi tiết. Cách hiểu của mình
(chưa được nhóm xác nhận, nhưng đã thống nhất là cứ làm trước, nếu có ý kiến khác thì rebase
lại commit gần nhất làm lại): giữ nguyên kiến trúc PARSeq gốc (1 chuỗi sequence, KHÔNG phải
kiến trúc 3-head song song như E2 của bạn Quí), chỉ đổi cách biểu diễn nhãn. Mỗi nhãn được
tách theo chuẩn NFD (chữ cái gốc + dấu thanh/dấu mũ tách riêng thành token liền kề) thay vì
giữ nguyên 1 ký tự NFC gộp chung. Mục tiêu: xem việc tách nhãn đơn giản này (không đổi kiến
trúc) có giảm lỗi dấu không, trước khi đầu tư vào E2 (kiến trúc phức tạp hơn).

**Đã làm những gì**:
- `configs/charset/vietnamese_228_nfd.yaml` — bộ charset 105 ký tự, tách NFD từ bộ charset
  228 ký tự gốc (228 → 105 vì nhiều tổ hợp chữ+dấu trùng nhau sau khi tách).
- `configs/experiment/E0b.yaml` — giống E0 (cùng model, cùng dataset), chỉ đổi charset sang
  NFD và tăng `max_label_length` lên 60 (chuỗi NFD dài hơn NFC vì mỗi dấu là 1 token riêng).
- `src/dfstr/data/nfd_patch.py` — một hàm "monkeypatch" (vá lúc chạy, không sửa file gốc)
  cho hàm `LmdbDataset._preprocess_labels` của PARSeq (code gốc trong `third_party/parseq/`
  không bị đụng vào, đúng quy định của README). Hàm này tách nhãn sang NFD ngay khi load data.
  Cùng kiểu vá lúc trước đã dùng để fix lỗi numpy/imgaug.
- Sửa `scripts/evaluate_checkpoint.py`: sau khi model dự đoán (dự đoán và nhãn thật đều đang
  ở dạng NFD), ghép lại thành NFC trước khi đưa vào hàm `evaluate()` dùng chung cho cả dự án
  (hàm này vốn được viết để nhận chuỗi NFC bình thường) — để so sánh công bằng, đúng logic.

**Train**: giống hệt quy trình E0, chạy Kaggle GPU T4 (Save & Run All / Commit), 20 epoch,
batch_size=192, 3 seed (42, 43, 44), mỗi seed mất ~40-60 phút (có lúc chậm hơn do GPU Kaggle
dùng chung, không phải lỗi code).

## Kết quả E0b — trên tập validation (seed 42, 43, 44)

| Metric | Trung bình | Độ lệch chuẩn |
|---|---|---|
| Word accuracy | 6.65% | ±5.56% |
| Base accuracy | 7.99% | ±6.62% |
| DER | 21.39% | ±8.70% |
| UDER | 1.33% | ±1.05% |
| 1-NED | 18.73% | ±8.47% |
| Modifier accuracy | 94.80% | ±2.04% |
| Tone accuracy | 79.81% | ±9.75% |

Base_accuracy từng seed: seed42=13.00%, seed43=10.48%, seed44=0.49%. **Seed 44 lại bất ổn
giống y hệt E0** (E0 seed44 cũng chỉ đạt 0.28%) — càng củng cố thêm: đây là vấn đề bất ổn
trong quá trình huấn luyện (20 epoch từ đầu) của riêng baseline này, không phải do E0b gây
ra. Vẫn báo cáo đầy đủ, không loại bỏ số liệu này. Đã kiểm tra checkpoint seed 44 (epoch=18,
global_step=2462) — không rỗng, không hỏng, chỉ là train kém thật.

File kết quả từng seed: `results/metrics/E0b_seed{42,43,44}_validation.json`.
File gộp: `results/metrics/E0b_aggregate_validation.json`.

## So sánh E0 vs E0b

| Metric | E0 (nhãn NFC) | E0b (nhãn NFD) |
|---|---|---|
| Word accuracy | 3.99% ± 3.63% | 6.65% ± 5.56% |
| DER | 13.02% ± 7.03% | 21.39% ± 8.70% |
| UDER | 0.79% ± 0.71% | 1.33% ± 1.05% |
| 1-NED | 14.04% ± 6.33% | 18.73% ± 8.47% |
| Modifier accuracy | 95.73% ± 3.73% | 94.80% ± 2.04% |
| Tone accuracy | 88.07% ± 6.23% | 79.81% ± 9.75% |

**Nhận xét**: tách nhãn theo NFD (không đổi kiến trúc) làm word accuracy tăng lên, nhưng
DER và tone accuracy lại tệ hơn so với baseline NFC. Đây là một phát hiện thật, có giá trị
cho báo cáo: chỉ đơn giản tách nhãn không phải là "chắc chắn tốt hơn" — nó đánh đổi loại
lỗi này lấy loại lỗi khác. Điều này cũng cho thấy vì sao cần thử E2 (đổi cả kiến trúc, tách
riêng 3 nhánh dự đoán base/modifier/tone) để xem có thực sự giải quyết được vấn đề không.

## Tóm tắt tuần qua (tính đến 2026-12-05)

Đã làm được:
1. Hoàn thành E0 (baseline PARSeq, nhãn NFC) trọn vẹn: train 3 seed trên Kaggle GPU,
   evaluate, gộp kết quả.
2. Phát hiện và sửa một lỗi nghiêm trọng: config `normalize_unicode` của PARSeq mặc định
   là `true`, âm thầm xóa hết dấu tiếng Việt khỏi cả nhãn train lẫn nhãn dùng để chấm điểm,
   khiến toàn bộ kết quả E0 lần đầu vô nghĩa (DER/UDER/modifier/tone đều bằng 0/0/1/1 một
   cách máy móc). Đã train và evaluate lại cả 3 seed E0 sau khi sửa.
3. Thiết kế và code xong E0b (baseline tách nhãn NFD): charset mới, config experiment mới,
   một hàm vá (monkeypatch) để xử lý nhãn NFD, thêm bước ghép lại NFC khi evaluate. Đã
   train và evaluate xong cả 3 seed.
4. Lập ra quy trình làm việc an toàn hơn: kiểm tra config Hydra ở máy local
   (`--cfg job`) trước khi chạy Kaggle GPU tốn thời gian; luôn refresh trang log Kaggle
   trước khi kết luận là bị treo (log có thể bị cache cũ); đổi tên file checkpoint tải về
   kèm số seed ngay lúc tải, tránh nhầm lẫn giữa các seed.

Output hiện có: E0 và E0b đều đã train/evaluate/gộp kết quả đầy đủ cho 3 seed, kèm bảng
so sánh trực tiếp giữa 2 experiment (bảng ở trên).

Khó khăn gặp phải: lỗi `normalize_unicode` (nghiêm trọng nhất, làm hỏng toàn bộ vòng kết
quả E0 đầu tiên); Kaggle giữ bản cũ của dataset dù đã upload bản mới (notebook không tự
cập nhật); một lần nhầm tên file checkpoint tải về giữa các seed (phát hiện kịp thời bằng
`md5sum` trước khi gây hậu quả); seed 44 bất ổn lặp lại ở cả E0 và E0b (coi là phát hiện
thật, không loại bỏ).

Tình trạng hiện tại: E0 và E0b đã hoàn tất. Tiếp theo: E1 (tăng độ phân giải ảnh đầu vào)
và E6 (hậu xử lý bằng từ điển), cả hai chưa bắt đầu.