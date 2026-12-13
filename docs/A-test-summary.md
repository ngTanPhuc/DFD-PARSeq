# Tổng kết phần hoàn thành của thành viên A (lượt test, bootstrap và phân tích)

Người viết: thành viên A. Ngày: 13/12/2026.

Tài liệu này tóm tắt toàn bộ phần việc đã hoàn tất cho lượt đánh giá tập test đã khoá, kiểm định thống kê bootstrap ghép cặp theo ảnh, và phân tích dự đoán từng từ trên tập test để thành viên C và D dùng trực tiếp cho báo cáo.

---

## 1. Các hạng mục đã hoàn thành

1. **Khoá cấu hình trước lượt test** (`docs/C-freeze-proposal.md`):
   - A xác nhận đồng ý theo đề xuất của C thay mặt cả nhóm ngày 13/12/2026 (chốt 4 so sánh chính, ngưỡng DER giảm tối thiểu 0,3 điểm %, word accuracy giảm tối đa 0,5 điểm %, điều kiện khoảng tin cậy 95 % không chứa 0, dùng hai nhóm `word_type` & `rarity`, bỏ nhóm chiều cao vùng chữ và ghi vào giới hạn).
2. **Chạy thử xác minh trên validation (rehearsal)**:
   - Chạy `scripts/evaluate.py --work-dir outputs/_rehearsal` trên RTX 3060 (`torch 2.15.0+cu132`, Python 3.12).
   - So sánh với kết quả validation lưu từ Kaggle (`Tesla T4`, `torch 2.11.0+cu130`): khớp hoàn toàn hoặc lệch tối đa ±1/7.191 từ (do sai số dấu phẩy động giữa kiến trúc GPU/CUDA).
3. **Chạy lượt đánh giá tập test duy nhất (`--split test --frozen-test-run`)**:
   - Đã chạy đủ **11 thí nghiệm × 3 seed (`42, 43, 44`)** trên tập `test` (`unseen_test_images`: **10.065 từ**, **500 ảnh** — 499 ảnh có vùng chữ hợp lệ).
   - Lưu đầy đủ 55 file metrics (`results/metrics/*_test.json`) và 33 file dự đoán không chứa GT (`results/predictions/*_test.csv`).
4. **Ánh xạ LMDB index → `crop_id` / `image_id` và kiểm định bootstrap ghép cặp theo ảnh**:
   - Bổ sung `lmdb_index_map()` trong `src/dfstr/data/crop_manifest.py` (kèm kiểm tra khớp kích thước PNG trong LMDB với `data/interim/crops/manifest.csv`: **0 sai lệch** trên toàn bộ tập train, validation và test).
   - Cài đặt bootstrap ghép cặp theo ảnh (`src/dfstr/evaluation/bootstrap.py`), script chạy (`scripts/bootstrap_test.py`) và unit test (`tests/test_bootstrap.py`, đã pass `pytest` và `ruff`).
   - Chạy 10.000 lần lấy mẫu lại theo 500 ảnh (`rng_seed=42`) cho đủ 4 so sánh chính; kết quả lưu tại `results/metrics/primary_comparisons_bootstrap_test.json`.
5. **Chạy sẵn phân tích từng từ trên tập test cho C (`scripts/analyze_predictions.py`)**:
   - Đã chạy đủ **7 cặp so sánh** khớp với bản validation và lưu tại `results/analysis/*_test.json` (không chứa GT; các file ví dụ có GT nằm ở `data/interim/analysis/` và bị git bỏ qua).

---

## 2. Kết quả tổng hợp trên tập test (trung bình ± độ lệch chuẩn, 3 seed)

Tất cả số liệu dưới đây trích trực tiếp từ `results/metrics/*_aggregate_test.json` (10.065 từ).

| Thí nghiệm | Tham số giải mã | Word Acc (%) | Base Acc (%) | DER (%) | UDER (%) | 1-NED (%) |
|---|---|---:|---:|---:|---:|---:|
| `E0_pretrained` | — | 87.38 ± 0.20 | 91.90 ± 0.11 | 4.79 ± 0.24 | 4.40 ± 0.22 | 94.16 ± 0.08 |
| `E0b_pretrained` | — | 87.20 ± 0.14 | 91.77 ± 0.05 | 4.84 ± 0.10 | 4.44 ± 0.09 | 94.04 ± 0.07 |
| `E1_pretrained` | — | 87.73 ± 0.19 | 91.98 ± 0.08 | 4.50 ± 0.24 | 4.14 ± 0.22 | 94.34 ± 0.04 |
| `E2` | — | 87.16 ± 0.19 | 91.87 ± 0.14 | 4.99 ± 0.04 | 4.58 ± 0.03 | 94.06 ± 0.10 |
| `E3` | — | 87.34 ± 0.11 | 92.01 ± 0.08 | 4.92 ± 0.11 | 4.53 ± 0.11 | 94.14 ± 0.07 |
| `E4` | — | 86.74 ± 0.23 | 91.62 ± 0.06 | 5.20 ± 0.22 | 4.77 ± 0.20 | 93.96 ± 0.12 |
| `E5` | $\alpha = 4$ (từ `E2`) | 87.23 ± 0.18 | 91.87 ± 0.14 | 4.91 ± 0.03 | 4.51 ± 0.03 | 94.08 ± 0.10 |
| `E6` | $\beta = 4$ (từ `E2`) | 87.92 ± 0.19 | 91.87 ± 0.14 | 4.17 ± 0.08 | 3.84 ± 0.08 | 94.30 ± 0.14 |
| `E6_E0_pretrained` | $\beta = 2$ (từ `E0_pretrained`) | 87.85 ± 0.30 | 91.90 ± 0.11 | 4.27 ± 0.30 | 3.93 ± 0.27 | 94.29 ± 0.13 |
| `E7_E0_pretrained` | holdout `< 100` | 85.07 ± 0.13 | 91.85 ± 0.07 | 7.27 ± 0.19 | 6.68 ± 0.18 | 93.37 ± 0.02 |
| `E7_E2` | holdout `< 100` | 85.51 ± 0.17 | 91.69 ± 0.08 | 6.55 ± 0.09 | 6.00 ± 0.07 | 93.49 ± 0.13 |

Riêng phần **tổ hợp bị giữ lại của E7** (20 tổ hợp xuất hiện dưới 100 lần trong train; **336 từ** thuộc 200/500 ảnh test):

| Thí nghiệm | Held-out Word Acc (%) | Held-out DER (%) | Held-out Char Recall (%) | Other Word Acc (%) | Other DER (%) |
|---|---:|---:|---:|---:|---:|
| `E7_E0_pretrained` | 0.30 ± 0.30 | 98.36 ± 0.87 | 1.79 ± 0.79 | 87.99 ± 0.15 | 4.18 ± 0.16 |
| `E7_E2` | 32.24 ± 0.45 | 62.19 ± 0.75 | 35.02 ± 0.34 | 87.35 ± 0.19 | 4.61 ± 0.12 |

---

## 3. Kiểm định bootstrap ghép cặp theo ảnh (4 so sánh chính)

Trích từ `results/metrics/primary_comparisons_bootstrap_test.json` ($B = 10{,}000$, lấy mẫu theo 500 ảnh, `rng_seed = 42`, hiệu tính theo `Model − Baseline`):

| # | RQ | So sánh | Chỉ số chính | Baseline | Model | Hiệu (điểm %) | KTC 95 % (điểm %) | p-value | Kết luận |
|---|---|---|---|---:|---:|---:|---|---:|---|
| C1 | RQ1 | `E2` vs `E0_pretrained` | DER | 4.79 % | 4.99 % | +0.20 | [-0.10, +0.50] | 0.1854 | **Không đạt** |
| C2 | RQ1 | `E2` vs `E0b_pretrained` | DER | 4.84 % | 4.99 % | +0.15 | [-0.13, +0.43] | 0.2854 | **Không đạt** |
| C3 | RQ2 | `E3` vs `E1_pretrained` | DER | 4.50 % | 4.92 % | +0.42 | [+0.14, +0.71] | 0.0038 | **Không đạt** |
| C4 | RQ5 | `E7_E2` vs `E7_E0_pretrained` | Held-out Word Acc | 0.30 % | 32.24 % | **+31.94** | **[+27.09, +36.99]** | < 0.0001 | **Đạt** |

Hiệu Word Accuracy trên toàn tập test (cho C1–C3):
- **C1 (`E2` vs `E0_pretrained`)**: 87.38 % → 87.16 % (-0.22 điểm %, KTC 95 % [-0.53, +0.11]).
- **C2 (`E2` vs `E0b_pretrained`)**: 87.20 % → 87.16 % (-0.04 điểm %, KTC 95 % [-0.33, +0.26]).
- **C3 (`E3` vs `E1_pretrained`)**: 87.73 % → 87.34 % (-0.39 điểm %, KTC 95 % [-0.70, -0.09], $p = 0.0094$).

**Tóm tắt kết quả chính cho báo cáo:**
- Trên toàn tập test (RQ1, RQ2), mô hình ba đầu (`E2`, `E3`) **không cải thiện DER** so với baseline một đầu pretrained (ở 32×128 không khác biệt có ý nghĩa thống kê; ở 64×256 `E1_pretrained` vượt `E3` có ý nghĩa thống kê). Điều này nhất quán với xu hướng trên tập validation.
- Trên các tổ hợp hiếm chưa từng xuất hiện trong train (RQ5 / `E7`), mô hình ba đầu **đạt kết luận vượt trội rõ rệt**: tăng Held-out Word Accuracy từ **0.30 % lên 32.24 %** (+31.94 điểm %, KTC 95 % [+27.09, +36.99]) và giảm Held-out DER từ **98.36 % xuống 62.19 %**.
- So sánh thăm dò đáng chú ý: giải mã từ điển (`E6`, `E6_E0_pretrained`) giảm DER xuống **4.17 %** (trên `E2`) và **4.27 %** (trên `E0_pretrained`), đồng thời nâng Word Accuracy lên **87.92 %** và **87.85 %**.

---

## 4. Lưu ý bàn giao cho C và D

- **Danh sách file đã đẩy lên repo:**
  - `results/metrics/*_test.json` (55 file kết quả test + `primary_comparisons_bootstrap_test.json`)
  - `results/predictions/*_test.csv` (33 file dự đoán, không chứa nhãn GT)
  - `results/analysis/*_test.json` (7 cặp phân tích từng từ, nhóm `word_type` & `rarity`, DER trên tập giao)
  - Mã nguồn & test: `src/dfstr/data/crop_manifest.py`, `src/dfstr/evaluation/bootstrap.py`, `scripts/bootstrap_test.py`, `tests/test_bootstrap.py`
  - Tài liệu: `docs/C-freeze-proposal.md`, `docs/C-team-tasks.md`, `docs/A-test-summary.md`
- **Lưu ý về 3 bộ checkpoint mới (`E0b_pretrained`, `E3`, `E7_E2`):**
  - 15 checkpoint của `E0_pretrained`, `E1_pretrained`, `E2`, `E4`, `E7_E0_pretrained` khớp 100 % SHA-256 trong `docs/C-test-checkpoints.sha256`.
  - 9 checkpoint của `E0b_pretrained`, `E3`, `E7_E2` được tải từ phiên bản Kaggle chạy lại gần nhất nên tên checkpoint trong `results/metrics/{E0b_pretrained,E3,E7_E2}_seed*_test.json` khác với bản validation ngày 11/12 trong `results/metrics/*_validation.json` và `docs/C-test-checkpoints.sha256`. C và D cần lưu ý điểm này khi đối chiếu bảng validation với test (hoặc cập nhật checksum cho đồng bộ).
- **Tuân thủ điều kiện dữ liệu VinText:** Không có ảnh crop, LMDB hay văn bản nhãn thật nào được đưa vào `results/` hoặc commit lên GitHub.
