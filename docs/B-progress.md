# Role B progress — PARSeq setup, E0, E0b, E1 (baseline experiments)

Tài liệu này ghi lại toàn bộ công việc của vai trò B (Tri): setup PARSeq, charset/NFC,
và 3 experiment đầu tiên (E0, E0b, E1). Viết để: (1) làm bằng chứng tiến độ, (2) teammate
hiểu và tái tạo được kết quả, (3) làm nguyên liệu cho phần báo cáo cuối kỳ.

## 0. Kaggle notebook — nơi mọi experiment được train

Toàn bộ training chạy trên Kaggle GPU (T4), dùng notebook:

**https://www.kaggle.com/code/trncaotr/e0-dl/edit/run/376134799**

Kaggle lưu lại **toàn bộ lịch sử version** — vào tab **"Versions"** trên trang notebook để
xem lại từng lần "Save & Run All (Commit)" đã chạy, mỗi version đều xem lại được log và tải
lại Output của đúng lần đó (không bị mất, kể cả version cũ).

### Bảng mapping version ↔ experiment/seed

| Version | Experiment | Seed | Ghi chú |
|---|---|---|---|
| 6 | E0 (lần 1, trước khi phát hiện bug `normalize_unicode`) | 42 | Kết quả không hợp lệ — xem mục "Bug nghiêm trọng" |
| 7 | E0 (lần 1) | 43 | Kết quả không hợp lệ |
| 8 | E0 (lần 1) | 44 | Kết quả không hợp lệ |
| 9 | E0 (lần 2, đã sửa bug `normalize_unicode: false`) | 42 | Kết quả chính thức dùng trong báo cáo |
| 10 | E0 (lần 2, đã sửa bug) | 43 | Kết quả chính thức |
| 11 | E0 (lần 2, đã sửa bug) | 44 | Kết quả chính thức — seed này train kém bất thường (xem mục 4) |
| 12 | E0b | 42 | |
| 13 | E0b | 43 | |
| 14 | E0b | 44 | |
| 15 | E1 | 42 | |
| 16 | — | — | Không dùng / chạy lại do lỗi (không khớp vào chuỗi seed E1 liên tục 15→17→18) |
| 17 | E1 | 43 | |
| 18 | E1 | 44 | |

### Cách tải checkpoint và tự chạy evaluate lại (cho teammate)

1. Vào link notebook ở trên → tab **Versions** → chọn đúng version cần (theo bảng trên).
2. Trong version đó, vào mục **Output** → tải file checkpoint (thường tên `last.zip` hoặc
   `last.ckpt`; Kaggle có thể hiển thị là `.zip` dù thực chất là file `.ckpt` của PyTorch —
   **không giải nén / không unzip**, chỉ cần đổi đuôi file thành `.ckpt` hoặc copy thẳng).
3. Trên máy local (đã clone repo, `uv sync` xong), copy file vào đúng chỗ — **tên thư mục
   bắt buộc phải chứa chữ "parseq"** (PARSeq tự nhận diện model qua path, không qua nội
   dung file):

```bash
mkdir -p outputs/parseq_<ten_tuy_chon>_seed<SEED>
cp <đường_dẫn_file_vừa_tải> outputs/parseq_<ten_tuy_chon>_seed<SEED>/last.ckpt
```

4. Chạy evaluate (đổi `<SEED>` và `<EXPERIMENT>` thành E0 / E0b / E1 tương ứng):

```bash
uv run python scripts/evaluate_checkpoint.py \
  --checkpoint outputs/parseq_<ten_tuy_chon>_seed<SEED>/last.ckpt \
  --split validation --seed <SEED> --experiment <EXPERIMENT> \
  --out results/metrics/<EXPERIMENT>_seed<SEED>_validation.json
```

Ví dụ cụ thể cho E1 seed 42:

```bash
mkdir -p outputs/parseq_kaggle_e1_seed42
cp last.zip outputs/parseq_kaggle_e1_seed42/last.ckpt

uv run python scripts/evaluate_checkpoint.py \
  --checkpoint outputs/parseq_kaggle_e1_seed42/last.ckpt \
  --split validation --seed 42 --experiment E1 \
  --out results/metrics/E1_seed42_validation.json
```

Lệnh này chạy trên CPU nếu máy không có GPU NVIDIA (chậm hơn, có thể mất 10 phút tới
vài tiếng tùy độ phân giải ảnh của experiment — E1 dùng ảnh to hơn E0/E0b nên chậm hơn).

## 1. Setup (Phase 0)

- Thêm PARSeq làm git submodule `third_party/parseq`, pin ở commit
  `1902db043c029a7e03a3818c616c06600af574be`.
- Giải quyết xung đột dependency (torch/numpy/opencv, imgaug không tương thích numpy2) —
  xem `docs/dependency-conflicts.md`.
- Verify PARSeq (`strhub`) chạy đúng với bộ dependency thống nhất của repo qua `read.py`
  smoke test.

## 2. Giải thích từng experiment (E0, E0b, E1) — làm gì, trả lời câu hỏi gì

Cả 3 experiment đều dùng chung kiến trúc PARSeq gốc (1 sequence decoder, không phải
kiến trúc 3-head của E2), cùng 3 seed (42, 43, 44), cùng dataset VinText (25,722 ảnh
train / 7,191-7,193 ảnh validation tùy bug fix). Khác nhau duy nhất là cách biểu diễn
nhãn và/hoặc độ phân giải ảnh — để cô lập đúng 1 biến số mỗi lần so sánh.

### E0 — PARSeq baseline (câu hỏi: "PARSeq đọc tiếng Việt có dấu tốt tới đâu?")
- Nhãn: NFC chuẩn (1 ký tự có dấu = 1 token, ví dụ "ầ" là 1 ký tự duy nhất).
- Charset: 228 ký tự gốc (`configs/charset/vietnamese_228.yaml`).
- Ảnh đầu vào: `32×128` (chuẩn PARSeq gốc).
- Đây là baseline tham chiếu — không so với experiment nào khác, các experiment sau đều
  so sánh ngược lại với E0.

### E0b — Split-sequence baseline (câu hỏi: "tách nhãn theo NFD có giảm lỗi dấu không?")
- README chỉ ghi "Split-sequence baseline" không có chi tiết — cách hiểu (đã thống nhất
  là cứ làm, có ý kiến khác thì rebase): giữ nguyên kiến trúc PARSeq (vẫn 1 sequence,
  KHÔNG phải 3-head như E2), chỉ đổi cách biểu diễn nhãn. Mỗi ký tự có dấu được tách
  theo chuẩn NFD (chữ cái gốc + dấu thanh/dấu mũ tách riêng thành token liền kề, ví dụ
  "ầ" → "a" + dấu mũ + dấu huyền, 3 token).
- Charset: 105 ký tự (tách NFD từ bộ 228 gốc — nhiều tổ hợp trùng nhau sau khi tách).
- Ảnh đầu vào: `32×128` (giống E0, chỉ đổi nhãn).
- Monkeypatch `src/dfstr/data/nfd_patch.py` xử lý việc tách nhãn, không sửa code gốc
  PARSeq trong `third_party/parseq/`.
- Mục đích: xem việc tách nhãn đơn giản (không đổi kiến trúc) có đã đủ giảm lỗi dấu
  chưa, trước khi đầu tư vào E2 (kiến trúc phức tạp hơn, 3 đầu dự đoán song song).

### E1 — Higher-resolution input (câu hỏi: "lợi ích có phải chỉ do tăng resolution?")
- README ghi rõ: so sánh với E0, chỉ đổi độ phân giải ảnh đầu vào.
- Nhãn: NFC chuẩn, charset 228 ký tự — giống hệt E0.
- Ảnh đầu vào: `64×256` (gấp 4 lần số pixel so với E0/E0b).
- Đây chính là câu hỏi điều kiện số 3 trong "decision gate" của README: *"Raising the
  resolution does not remove most diacritic errors"* — xem kết quả ở mục 5 bên dưới.

## 3. Nhật ký hoạt động tuần qua — đã làm gì, gặp khó khăn gì

- **Phát hiện và sửa bug nghiêm trọng (03/12)**: `data.normalize_unicode` mặc định là
  `true` trong config gốc của PARSeq (`third_party/parseq/configs/main.yaml`), chạy
  `unicodedata.normalize('NFKD', label).encode('ascii', 'ignore').decode()` trên mọi
  nhãn — **xóa sạch toàn bộ dấu tiếng Việt** khỏi cả nhãn train lẫn nhãn chấm điểm. Vòng
  train E0 lần đầu (version 6, 7, 8 — seed 42/43/44) bị huấn luyện và chấm điểm hoàn
  toàn trên nhãn đã mất dấu, nên DER/UDER = 0.0 và modifier/tone accuracy = 1.0 tuyệt
  đối ở mọi seed (không còn dấu nào để sai). Đã sửa bằng cách thêm
  `normalize_unicode: false` vào `configs/experiment/E0.yaml` và
  `scripts/evaluate_checkpoint.py`, train lại toàn bộ 3 seed (version 9, 10, 11). Số
  liệu cũ (vô nghĩa) đã bị xóa khỏi repo, chỉ còn trong lịch sử git.

- **Hoàn thành E0b (05/12)**: sửa `scripts/evaluate_checkpoint.py` để NFC-recompose
  predictions/references trước khi tính metric (vì model E0b dự đoán ra chuỗi NFD, cần
  ghép lại NFC thì mới so sánh công bằng với E0). Train + evaluate đủ 3 seed trên
  Kaggle (version 12, 13, 14).

- **Thiết kế và chạy E1 (05-07/12)**: tạo `configs/experiment/E1.yaml` (ảnh 64×256,
  batch_size giảm còn 48 vì ảnh to gấp 4 lần tốn VRAM), verify cấu hình bằng Hydra
  `--cfg job` trước khi tốn GPU thật. Train seed 42 trên Kaggle trót lọt (version 15).

- **Sự cố Kaggle hết quota GPU free-tier giữa chừng** — chuyển tạm sang Google Colab để
  train seed 43. Gặp hàng loạt vấn đề: sai đường dẫn LMDB sau khi giải nén
  (`/content/lmdb_data/lmdb/...` chứ không phải `/content/lmdb_data/...`), Google Drive
  rất chậm khi ghi log/checkpoint liên tục (1 epoch mất 41 phút thay vì vài phút), Colab
  hay rớt kết nối ("Connecting...") giữa chừng không rõ VM còn sống hay đã chết.

- **Sự cố mất dữ liệu nghiêm trọng nhất tuần**: thiết kế cơ chế train từng epoch một
  (để chống crash mất dữ liệu) nhưng code tự viết giả định sai đường dẫn checkpoint —
  PARSeq tự sinh đường dẫn `outputs/parseq/<timestamp>/checkpoints/last.ckpt` theo cách
  riêng của nó, không theo override `hydra.run.dir` như kỳ vọng. Hậu quả: chạy 14 epoch
  liên tục trên Colab nhưng **không lưu được checkpoint thật nào**, mọi log báo "đã lưu
  checkpoint" đều sai. Đã nhận lỗi, sửa lại bằng cách dùng `glob.glob()` tìm đúng
  checkpoint PARSeq vừa ghi theo thời gian chỉnh sửa mới nhất, và báo lỗi to rõ ràng nếu
  không tìm thấy file nào thay vì im lặng bỏ qua. Từ đó trở đi mọi bước đều được xác
  minh thủ công bằng `ls -la` xem đúng kích thước file thật trước khi tin tưởng.

- **Quay lại Kaggle khi quota reset**: hoàn thành seed 43 (version 17) và seed 44
  (version 18) bằng phương pháp "Save & Run All (Commit)" vốn đã được chứng minh đáng
  tin cậy nhất xuyên suốt dự án (chạy headless trên server Kaggle, không phụ thuộc máy
  hay trình duyệt của mình có đang mở hay không).

- **Hoàn tất E1**: evaluate đủ 3 seed, gộp kết quả (`aggregate_seeds.py`), xong toàn bộ
  3 experiment pilot (E0, E0b, E1) đúng hạn.

## 4. Kết quả E0 — trên tập validation (seed 42, 43, 44, đã sửa bug — version 9, 10, 11)

Train: Kaggle GPU T4, 20 epoch, batch_size=192, ảnh 32×128, ~38-42 phút/seed.

| Metric | Trung bình | Độ lệch chuẩn |
|---|---|---|
| Word accuracy | 3.99% | ±3.63% |
| DER | 13.02% | ±7.03% |
| UDER | 0.79% | ±0.71% |
| 1-NED | 14.04% | ±6.33% |
| Modifier accuracy | 95.73% | ±3.73% |
| Tone accuracy | 88.07% | ±6.23% |

Base accuracy từng seed: seed42=8.93%, seed43=5.13%, seed44=0.28%. **Seed 44 train kém
hẳn** so với 2 seed kia — đã kiểm tra log Kaggle (chạy sạch, đủ 20 epoch, exit code 0,
không NaN) — là bất ổn huấn luyện thật, không phải lỗi pipeline, nên vẫn báo cáo đầy đủ,
không loại bỏ.

File chi tiết: `results/metrics/E0_seed{42,43,44}_validation_fixed.json`,
`results/metrics/E0_aggregate_validation_fixed.json`.

## 5. Kết quả E0b — trên tập validation (seed 42, 43, 44 — version 12, 13, 14)

Train: Kaggle GPU T4, 20 epoch, batch_size=192, ảnh 32×128 (nhãn NFD), ~40-60 phút/seed.

| Metric | seed 42 | seed 43 | seed 44 | Trung bình | Độ lệch chuẩn |
|---|---|---|---|---|---|
| Words (tổng số) | 7193 | 7193 | 7193 | — | — |
| Base accuracy | 13.00% | 10.48% | 0.49% | 7.99% | ±6.62% |
| Word accuracy | 10.82% | 8.79% | 0.33% | 6.65% | ±5.56% |
| DER | 16.68% | 16.05% | 31.43% | 21.39% | ±8.70% |
| UDER | 2.17% | 1.68% | 0.15% | 1.33% | ±1.05% |
| 1-NED | 24.93% | 22.19% | 9.08% | 18.73% | ±8.47% |
| Modifier accuracy | 93.48% | 93.77% | 97.14% | 94.80% | ±2.04% |
| Tone accuracy | 84.92% | 85.94% | 68.57% | 79.81% | ±9.75% |

**Seed 44 lại bất ổn giống hệt E0** (base accuracy chỉ 0.49%, giống kiểu seed44=0.28%
ở E0) — đã kiểm tra checkpoint (epoch=18, global_step=2462, không rỗng không hỏng) —
xác nhận là bất ổn huấn luyện thật của recipe "20 epoch from scratch", không phải lỗi
riêng của E0b. Lặp lại ở 2 experiment khác nhau → đây là tín hiệu đáng tin cậy, nên giữ
nguyên trong báo cáo, không loại bỏ.

File chi tiết: `results/metrics/E0b_seed{42,43,44}_validation.json`,
`results/metrics/E0b_aggregate_validation.json`.

### So sánh E0 vs E0b

| Metric | E0 (nhãn NFC) | E0b (nhãn NFD) |
|---|---|---|
| Word accuracy | 3.99% ± 3.63% | 6.65% ± 5.56% |
| DER | 13.02% ± 7.03% | 21.39% ± 8.70% |
| UDER | 0.79% ± 0.71% | 1.33% ± 1.05% |
| 1-NED | 14.04% ± 6.33% | 18.73% ± 8.47% |
| Modifier accuracy | 95.73% ± 3.73% | 94.80% ± 2.04% |
| Tone accuracy | 88.07% ± 6.23% | 79.81% ± 9.75% |

**Nhận xét**: tách nhãn NFD (không đổi kiến trúc) làm word accuracy tăng, nhưng DER và
tone accuracy lại tệ hơn so với NFC — đánh đổi loại lỗi này lấy loại lỗi khác, không
phải "chắc chắn tốt hơn". Đây là lý do cần thử E2 (đổi kiến trúc thật, 3 đầu dự đoán
riêng base/modifier/tone) để xem có giải quyết được vấn đề không.

## 6. Kết quả E1 — trên tập validation (seed 42, 43, 44 — version 15, 17, 18)

Train: Kaggle GPU T4, 20 epoch, batch_size=48 (giảm từ 192 vì ảnh to gấp 4 lần tốn
VRAM), ảnh 64×256 (nhãn NFC, giống E0), ~60-90 phút/seed.

| Metric | seed 42 | seed 43 | seed 44 | Trung bình | Độ lệch chuẩn |
|---|---|---|---|---|---|
| Words (tổng số) | 7191 | 7191 | 7191 | — | — |
| Base accuracy | 8.39% | 10.46% | 7.55% | 8.80% | ±1.50% |
| Word accuracy | 6.93% | 8.91% | 6.40% | 7.41% | ±1.33% |
| DER | 17.41% | 14.63% | 15.29% | 15.78% | ±1.46% |
| UDER | 1.46% | 1.53% | 1.15% | 1.38% | ±0.20% |
| 1-NED | 19.87% | 22.12% | 18.25% | 20.08% | ±1.94% |
| Modifier accuracy | 94.53% | 95.48% | 95.40% | 95.13% | ±0.53% |
| Tone accuracy | 84.08% | 87.10% | 86.37% | 85.85% | ±1.58% |

Khác hẳn E0/E0b, **cả 3 seed của E1 đều ổn định**, không seed nào bất thường — độ lệch
chuẩn nhỏ hơn hẳn. Khả năng do batch_size nhỏ hơn (48 so với 192) dẫn tới nhiều bước cập
nhật gradient hơn mỗi epoch, giúp hội tụ ổn định hơn — đáng chú ý khi so sánh giữa các
experiment (điều kiện huấn luyện không hoàn toàn giống hệt nhau về batch_size).

File chi tiết: `results/metrics/E1_seed{42,43,44}_validation.json`,
`results/metrics/E1_aggregate_validation.json`.

### So sánh E0 vs E1 — trả lời decision gate của README

| Metric | E0 (32×128) | E1 (64×256) |
|---|---|---|
| Word accuracy | 3.99% ± 3.63% | 7.41% ± 1.33% |
| DER | 13.02% ± 7.03% | 15.78% ± 1.46% |
| UDER | 0.79% ± 0.71% | 1.38% ± 0.20% |
| 1-NED | 14.04% ± 6.33% | 20.08% ± 1.94% |
| Modifier accuracy | 95.73% ± 3.73% | 95.13% ± 0.53% |
| Tone accuracy | 88.07% ± 6.23% | 85.85% ± 1.58% |

**Nhận xét quan trọng**: README đặt điều kiện quyết định (decision gate) số 3: *"Raising
the resolution does not remove most diacritic errors"*. Kết quả xác nhận đúng như vậy —
word accuracy tăng (ảnh rõ hơn giúp đọc đúng ký tự tổng thể), nhưng **DER lại tệ hơn**
(15.78% so với 13.02%) và tone accuracy giảm nhẹ. Tức là tăng độ phân giải **không giải
quyết được lỗi dấu đặc thù** — ủng hộ việc tiếp tục đầu tư vào kiến trúc 3-head của E2
(và E3, vốn là bước tiếp theo được README ghi là "điều kiện bởi E1") thay vì chỉ đơn
giản tăng độ phân giải ảnh.

## 7. Known issues / gotchas (cho ai tái tạo lại)

- `val_check_interval` phải ≤ số bước mỗi epoch (= dataset_size / batch_size). Gây crash
  khi batch_size=192 làm số bước/epoch còn 134 nhưng val_check_interval để 200 (giá trị
  cũ từ lúc train CPU batch_size=16).
- `load_from_checkpoint()` của PARSeq nhận diện class qua từ khóa ("parseq") **trong
  đường dẫn file checkpoint**, không qua nội dung file — checkpoint tải về phải đặt vào
  thư mục có chữ "parseq" trong tên mới load được.
- Log viewer của Kaggle có thể hiển thị **bản cache cũ** trong khi job thực ra vẫn đang
  chạy — luôn refresh trang trước khi kết luận là bị treo.
- File `.ckpt` tải từ Kaggle về hiển thị là `.zip` trên trình duyệt (vì format `.ckpt`
  của PyTorch tự nó đã là file zip) — **không unzip**, chỉ đổi đuôi lại thành `.ckpt`.
- Google Colab (dùng tạm khi Kaggle hết quota GPU free-tier) **không đáng tin cậy** cho
  training dài: dễ rớt kết nối, và checkpoint của PARSeq lưu vào đường dẫn tự sinh
  (`outputs/parseq/<timestamp>/checkpoints/`, không theo `hydra.run.dir` override như kỳ
  vọng) — gây mất dữ liệu training nếu không cẩn thận glob đúng đường dẫn thật. Khuyến
  nghị: ưu tiên Kaggle "Save & Run All (Commit)" (chạy headless trên server, không phụ
  thuộc kết nối trình duyệt) bất cứ khi nào có thể, kể cả phải đợi quota reset.

## 8. Tiến độ và bước tiếp theo

Đã hoàn thành: E0, E0b, E1 — mỗi experiment train/evaluate/gộp đầy đủ 3 seed, có bảng so
sánh trả lời đúng câu hỏi nghiên cứu của từng cái theo README.

Tiếp theo:
- **E6** (hậu xử lý bằng từ điển, dictionary build từ nhãn train) — chưa bắt đầu.
- **E3** (điều kiện bởi E1 — giờ E1 đã xong nên có thể bắt đầu nếu người phụ trách E2/E3
  đã sẵn sàng).
- Cập nhật README "Pinned versions" và `docs/dependency-conflicts.md` với chi tiết riêng
  cho môi trường Kaggle (vẫn đang pending, ưu tiên thấp hơn việc hoàn thành E6).