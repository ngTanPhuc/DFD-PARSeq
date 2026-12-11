# Bàn giao cho lượt chạy test

Người viết: thành viên C. Người nhận: thành viên A. Ngày 11/12/2026.

Tài liệu này gom những gì lượt chạy test cần từ phía mô hình: cấu hình đề xuất khoá, danh
sách checkpoint kèm checksum, lệnh chạy thử trên validation và lệnh chạy test.

## 1. Tình trạng

- **Chưa khoá.** Mục 2 là cấu hình *đề xuất* khoá. Lượt test chỉ chạy sau khi nhóm xác nhận
  bằng văn bản (mục 7).
- **Tập test chưa được đọc.** Mọi con số hiện có đo trên validation.
- **Lệnh ở mục 4 và 5 chưa từng chạy với checkpoint thật.** `scripts/evaluate.py` mới được
  kiểm bằng dữ liệu giả. Số validation trong `results/` do notebook Kaggle sinh ra, bằng bản mã
  nhúng trong notebook. Vì vậy bước chạy thử ở mục 4 là bắt buộc trước lượt test.
- Phần đã kiểm: `scripts/evaluate.py` tìm ra đúng 24 checkpoint theo `run_info.json` với các
  thư mục ghi ở mục 4; cả 24 file khớp checksum ở mục 3. Cả 22 lệnh ở mục 4 và 5 đi qua phần
  đọc cấu hình, tìm checkpoint và nạp PARSeq, tới bước mở LMDB (thử với một thư mục LMDB không
  tồn tại, nên không dữ liệu nào bị đọc).
- Ngày 11/12 đã thử chạy mục 4 cho E2 trên máy của C (CPU, không có GPU) và dừng sau khoảng
  11 phút khi chưa seed nào xong. Lượt đó không cho kết quả nào. Bước chạy thử vì vậy thuộc về
  A, nên chạy trên máy có GPU.

## 2. Cấu hình đề xuất khoá

Áp dụng cho mọi thí nghiệm: seed 42, 43, 44; checkpoint `best` theo `val_accuracy` trên
validation; bộ 228 ký tự; nhãn dài tối đa 25 ký tự; `lambda_modifier = lambda_tone = 1.0`
(không dò).

| Thí nghiệm | Phụ trách | File cấu hình | Checkpoint lấy từ | Tham số giải mã |
|---|---|---|---|---|
| E0_pretrained | B | `configs/experiment/E0_pretrained.yaml` | chính nó | |
| E0b_pretrained | B | `configs/experiment/E0b_pretrained.yaml` | chính nó | |
| E1_pretrained | B | `configs/experiment/E1_pretrained.yaml` | chính nó | |
| E2 | C | `configs/experiment/E2.yaml` | chính nó | |
| E3 | C | `configs/experiment/E3.yaml` | chính nó (lượt chạy ba seed ngày 10/12) | |
| E4 | C | `configs/experiment/E4.yaml` | chính nó | |
| E5 | C | `configs/experiment/E5.yaml` | E2 | α = 4 |
| E6 | B | `configs/experiment/E6.yaml` | E2 | β = 4 |
| E6_E0_pretrained | B | `configs/experiment/E6_E0_pretrained.yaml` | E0_pretrained | β = 2 |
| E7_E0_pretrained | D, B | `configs/experiment/E7_E0_pretrained.yaml` | chính nó | ngưỡng giữ lại 100 |
| E7_E2 | D, C | `configs/experiment/E7_E2.yaml` | chính nó | ngưỡng giữ lại 100 |

- α và β được chọn trên validation theo một quy tắc cố định: DER trung bình thấp nhất trong
  các giá trị có word accuracy trung bình không thấp hơn mức 0; hoà thì lấy giá trị nhỏ hơn.
  Kết quả quét nằm ở `results/metrics/E5_alpha_sweep_validation.json`,
  `E6_beta_sweep_validation.json` và `E6_E0_pretrained_beta_sweep_validation.json`.
- Trên test không chọn gì: lệnh test truyền thẳng giá trị trên qua `--penalty`.
- Từ điển của E6 và danh sách tổ hợp bị giữ lại của E7 được dựng lại từ nhãn train mỗi lần
  chạy; không file từ điển nào của VinText được dùng.
- Cột "Phụ trách" ghi theo bảng phân công. Cả 11 lượt chạy đều nằm trên tài khoản Kaggle của
  C nên được liệt kê chung ở đây; phần của B và D cần chính hai thành viên đó xác nhận.

## 3. Checkpoint

24 checkpoint, tổng 8,57 GiB. "Từ đúng" là số từ đúng hoàn toàn trên 7.191 từ validation
mà lượt chạy Kaggle đã lưu; bước chạy thử ở mục 4 phải cho lại đúng số này.

| Thí nghiệm | Seed | File checkpoint | Kích thước (MiB) | Từ đúng |
|---|---:|---|---:|---:|
| E0_pretrained | 42 | `epoch=16-step=2278-val_accuracy=83.7158-val_NED=90.8564.ckpt` | 365.5 | 6021 |
| E0_pretrained | 43 | `epoch=15-step=2144-val_accuracy=83.7853-val_NED=90.9792.ckpt` | 365.5 | 6025 |
| E0_pretrained | 44 | `epoch=19-step=2680-val_accuracy=83.8687-val_NED=90.9606.ckpt` | 365.5 | 6034 |
| E0b_pretrained | 42 | `epoch=13-step=1876-val_accuracy=83.5072-val_NED=91.8282.ckpt` | 364.4 | 6005 |
| E0b_pretrained | 43 | `epoch=17-step=2412-val_accuracy=83.4654-val_NED=91.7439.ckpt` | 364.4 | 6001 |
| E0b_pretrained | 44 | `epoch=12-step=1742-val_accuracy=83.1595-val_NED=91.5399.ckpt` | 364.4 | 5979 |
| E1_pretrained | 42 | `epoch=16-step=2278-val_accuracy=83.7019-val_NED=90.8437.ckpt` | 367.8 | 6015 |
| E1_pretrained | 43 | `epoch=16-step=2278-val_accuracy=83.8548-val_NED=90.8478.ckpt` | 367.8 | 6031 |
| E1_pretrained | 44 | `epoch=16-step=2278-val_accuracy=84.2303-val_NED=91.1293.ckpt` | 367.8 | 6056 |
| E2 | 42 | `epoch=17-step=2412-val_accuracy=82.9231-val_NED=90.6116.ckpt` | 364.8 | 5964 |
| E2 | 43 | `epoch=15-step=2144-val_accuracy=83.2986-val_NED=90.8198.ckpt` | 364.8 | 5988 |
| E2 | 44 | `epoch=19-step=2680-val_accuracy=83.2290-val_NED=90.6756.ckpt` | 364.8 | 5985 |
| E3 | 42 | `epoch=19-step=2680-val_accuracy=83.0483-val_NED=90.5670.ckpt` | 367.1 | 5971 |
| E3 | 43 | `epoch=18-step=2546-val_accuracy=83.5350-val_NED=90.8435.ckpt` | 367.1 | 6008 |
| E3 | 44 | `epoch=14-step=2010-val_accuracy=83.3820-val_NED=90.7108.ckpt` | 367.1 | 5996 |
| E4 | 42 | `epoch=17-step=2412-val_accuracy=82.9648-val_NED=90.5174.ckpt` | 364.1 | 5965 |
| E4 | 43 | `epoch=17-step=2412-val_accuracy=83.1456-val_NED=90.6730.ckpt` | 364.1 | 5979 |
| E4 | 44 | `epoch=17-step=2412-val_accuracy=83.2986-val_NED=90.7456.ckpt` | 364.1 | 5991 |
| E7_E0_pretrained | 42 | `epoch=16-step=2210-val_accuracy=81.9218-val_NED=90.2969.ckpt` | 365.5 | 5889 |
| E7_E0_pretrained | 43 | `epoch=16-step=2210-val_accuracy=81.5186-val_NED=90.1179.ckpt` | 365.5 | 5860 |
| E7_E0_pretrained | 44 | `epoch=13-step=1820-val_accuracy=81.4629-val_NED=90.1946.ckpt` | 365.5 | 5860 |
| E7_E2 | 42 | `epoch=15-step=2080-val_accuracy=82.1304-val_NED=90.3266.ckpt` | 364.8 | 5905 |
| E7_E2 | 43 | `epoch=14-step=1950-val_accuracy=82.5198-val_NED=90.5875.ckpt` | 364.8 | 5934 |
| E7_E2 | 44 | `epoch=17-step=2340-val_accuracy=81.9914-val_NED=90.2224.ckpt` | 364.8 | 5896 |

SHA-256 đầy đủ nằm trong `docs/C-test-checkpoints.sha256`, đường dẫn tính từ gốc repo. Nếu đặt
checkpoint đúng bố cục dưới đây thì kiểm một lần bằng:

```bash
sha256sum -c docs/C-test-checkpoints.sha256
```

**Bố cục thư mục mà script cần.** Với mỗi thư mục truyền cho `--run-dir`, ở độ sâu bất kỳ:

```
<run-dir>/outputs/<thí nghiệm>_seed<seed>/checkpoints/<tên file>.ckpt
<run-dir>/results/run_info.json
```

`run_info.json` cho script biết checkpoint nào là `best`. Bản sao của các file này cũng có ở
`results/metrics/<thí nghiệm>_run_info.json`.

**Nơi lấy.** Checkpoint là output của các notebook Kaggle trên tài khoản của C; chúng không
nằm trong repo (`outputs/` bị git bỏ qua). Output của mỗi notebook còn chứa các checkpoint
khác (`last`, `final`, hai file top-3 còn lại) không dùng cho test. Lệnh tải riêng các file
cần, thay `<owner>` bằng tên tài khoản:

```bash
kaggle kernels output <owner>/e0-pretrained-kaggle -p outputs/E0/run --file-pattern "(epoch=16-step=2278-val_accuracy=83\.7158-val_NED=90\.8564\.ckpt|epoch=15-step=2144-val_accuracy=83\.7853-val_NED=90\.9792\.ckpt|epoch=19-step=2680-val_accuracy=83\.8687-val_NED=90\.9606\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e0b-pretrained-kaggle -p outputs/E0b/run --file-pattern "(epoch=13-step=1876-val_accuracy=83\.5072-val_NED=91\.8282\.ckpt|epoch=17-step=2412-val_accuracy=83\.4654-val_NED=91\.7439\.ckpt|epoch=12-step=1742-val_accuracy=83\.1595-val_NED=91\.5399\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e1-pretrained-kaggle -p outputs/E1/run --file-pattern "(epoch=16-step=2278-val_accuracy=83\.7019-val_NED=90\.8437\.ckpt|epoch=16-step=2278-val_accuracy=83\.8548-val_NED=90\.8478\.ckpt|epoch=16-step=2278-val_accuracy=84\.2303-val_NED=91\.1293\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e2-three-head-kaggle -p outputs/E2/run --file-pattern "(epoch=17-step=2412-val_accuracy=82\.9231-val_NED=90\.6116\.ckpt|epoch=15-step=2144-val_accuracy=83\.2986-val_NED=90\.8198\.ckpt|epoch=19-step=2680-val_accuracy=83\.2290-val_NED=90\.6756\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e3-three-head-kaggle -p outputs/E3/run --file-pattern "(epoch=19-step=2680-val_accuracy=83\.0483-val_NED=90\.5670\.ckpt|epoch=18-step=2546-val_accuracy=83\.5350-val_NED=90\.8435\.ckpt|epoch=14-step=2010-val_accuracy=83\.3820-val_NED=90\.7108\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e4-factorized-context-kaggle -p outputs/E4/run --file-pattern "(epoch=17-step=2412-val_accuracy=82\.9648-val_NED=90\.5174\.ckpt|epoch=17-step=2412-val_accuracy=83\.1456-val_NED=90\.6730\.ckpt|epoch=17-step=2412-val_accuracy=83\.2986-val_NED=90\.7456\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e7-holdout-e0-pretrained-kaggle -p outputs/E7/run_E0_pretrained --file-pattern "(epoch=16-step=2210-val_accuracy=81\.9218-val_NED=90\.2969\.ckpt|epoch=16-step=2210-val_accuracy=81\.5186-val_NED=90\.1179\.ckpt|epoch=13-step=1820-val_accuracy=81\.4629-val_NED=90\.1946\.ckpt|run_info\.json$)"
kaggle kernels output <owner>/e7-holdout-e2-kaggle -p outputs/E7/run_E2 --file-pattern "(epoch=15-step=2080-val_accuracy=82\.1304-val_NED=90\.3266\.ckpt|epoch=14-step=1950-val_accuracy=82\.5198-val_NED=90\.5875\.ckpt|epoch=17-step=2340-val_accuracy=81\.9914-val_NED=90\.2224\.ckpt|run_info\.json$)"
```

Các notebook đang để riêng tư thì A không tải được bằng lệnh trên. Việc chia sẻ chưa làm.
Hai cách, chọn một:

1. **Thêm A làm người xem của tám notebook** (không phải tải lên gì). Trên trang từng
   notebook: Share → thêm tài khoản Kaggle của A với quyền xem. Tám notebook là
   `e0-pretrained-kaggle`, `e0b-pretrained-kaggle`, `e1-pretrained-kaggle`,
   `e2-three-head-kaggle`, `e3-three-head-kaggle`, `e4-factorized-context-kaggle`,
   `e7-holdout-e0-pretrained-kaggle`, `e7-holdout-e2-kaggle`. Sau đó A chạy tám lệnh trên.
   Chưa thử việc tải output bằng một tài khoản chỉ có quyền xem.
2. **Gom 24 file vào một dataset Kaggle riêng tư** rồi chia sẻ dataset đó cho A. Chỉ phải
   chia sẻ một lần, nhưng phải tải 8,57 GiB lên từ máy đang giữ checkpoint.

Không dùng `kaggle kernels push` để đổi chế độ chia sẻ: lệnh đó chạy lại notebook và thay
output hiện có. Dù theo cách nào, sau khi tải về A kiểm bằng `sha256sum -c` ở trên.

## 4. Chạy thử trên validation (bắt buộc trước khi chạy test)

Mục đích: xác nhận checkpoint, mã trong `src/` và LMDB trên máy chạy test khớp với lượt chạy
Kaggle. Kết quả ghi vào `outputs/_rehearsal/`, không đụng tới `results/`.

Cần có: môi trường `uv sync`; PARSeq đúng commit ghim, qua `git submodule update --init` hoặc
`--parseq-dir <thư mục>`; `data/lmdb/validation` và `data/lmdb/train`. Đánh giá không cần
imgaug. Có GPU thì nhanh hơn, không có vẫn chạy được trên CPU. Trên Windows nên thêm
`--set num_workers=0`; giá trị này không đổi kết quả.

Thí nghiệm có huấn luyện, ví dụ E2:

```bash
uv run python scripts/evaluate.py --config configs/experiment/E2.yaml --run-dir outputs/E2/run --work-dir outputs/_rehearsal
```

Thí nghiệm chỉ giải mã, ví dụ E5:

```bash
uv run python scripts/evaluate.py --config configs/experiment/E5.yaml --run-dir outputs/E2/run --penalty 4 --work-dir outputs/_rehearsal
```

Bảng tham số cho cả 11 thí nghiệm:

| Thí nghiệm | `--run-dir` | Thêm |
|---|---|---|
| E0_pretrained | `outputs/E0/run` | |
| E0b_pretrained | `outputs/E0b/run` | |
| E1_pretrained | `outputs/E1/run` | |
| E2 | `outputs/E2/run` | |
| E3 | `outputs/E3/run` | |
| E4 | `outputs/E4/run` | |
| E5 | `outputs/E2/run` | `--penalty 4` |
| E6 | `outputs/E2/run` | `--penalty 4` |
| E6_E0_pretrained | `outputs/E0/run` | `--penalty 2` |
| E7_E0_pretrained | `outputs/E7/run_E0_pretrained` | |
| E7_E2 | `outputs/E7/run_E2` | |

**Điều kiện đạt.**

- Thí nghiệm có huấn luyện: với mỗi seed, script in
  `equal to the metrics the run stored: yes`. Nếu in `NO` thì dừng, không chạy test.
- Thí nghiệm chỉ giải mã: script in dòng xác nhận phần giải mã không mặt nạ khớp với số của
  lượt chạy nguồn, và số tổng hợp cuối phải bằng file `results/metrics/<thí nghiệm>_aggregate_validation.json`.
- Số mẫu validation in ra là 7.191 trên 7.193.

## 5. Lệnh chạy test (một lần, sau khi khoá)

Giống mục 4, bỏ `--work-dir` và thêm `--split test --frozen-test-run`. Kết quả ghi vào
`results/metrics/<thí nghiệm>_*_test.json` và `results/predictions/<thí nghiệm>_seed<seed>_test.csv`.
Script từ chối ghi đè file đã có, nên chạy lại lần hai sẽ báo lỗi thay vì âm thầm thay số.

```bash
uv run python scripts/evaluate.py --config configs/experiment/E0_pretrained.yaml    --run-dir outputs/E0/run  --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E0b_pretrained.yaml   --run-dir outputs/E0b/run --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E1_pretrained.yaml    --run-dir outputs/E1/run  --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E2.yaml               --run-dir outputs/E2/run  --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E3.yaml               --run-dir outputs/E3/run  --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E4.yaml               --run-dir outputs/E4/run  --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E5.yaml               --run-dir outputs/E2/run  --split test --frozen-test-run --penalty 4
uv run python scripts/evaluate.py --config configs/experiment/E6.yaml               --run-dir outputs/E2/run  --split test --frozen-test-run --penalty 4
uv run python scripts/evaluate.py --config configs/experiment/E6_E0_pretrained.yaml --run-dir outputs/E0/run  --split test --frozen-test-run --penalty 2
uv run python scripts/evaluate.py --config configs/experiment/E7_E0_pretrained.yaml --run-dir outputs/E7/run_E0_pretrained --split test --frozen-test-run
uv run python scripts/evaluate.py --config configs/experiment/E7_E2.yaml            --run-dir outputs/E7/run_E2            --split test --frozen-test-run
```

Thiếu `--frozen-test-run` thì script dừng trước khi mở LMDB test. Thí nghiệm chỉ giải mã mà
thiếu `--penalty` cũng dừng: không tham số nào được chọn trên test.

## 6. Sau lượt test

So sánh từng từ trên test, cùng bảy cặp đã làm trên validation (`docs/C-three-head-analysis.md`):

```bash
uv run python scripts/analyze_predictions.py --baseline E0_pretrained --model E2 --split test --frozen-test-run
```

File ví dụ sinh ra chứa nhãn test và nằm ở `data/interim/analysis/`, không commit.

## 7. Việc nhóm cần chốt trước khi chạy

- Xác nhận khoá cấu hình ở mục 2 bằng văn bản, gồm cả phần của B và D.
- Đề cương yêu cầu chốt trước ba thứ: ngưỡng cho phép của word accuracy, mức cải thiện tối
  thiểu của DER, và danh sách so sánh chính. Chưa thấy văn bản nào trong repo.
- Tên thí nghiệm trong repo (`E0_pretrained`, `E6_E0_pretrained`, `E7_E2`…) chưa có trong ma
  trận của README.
- Ngưỡng giữ lại 100 của E7 chưa được D xác nhận.
- Baseline của báo cáo là `E0_pretrained`, `E0b_pretrained` và `E1_pretrained` (quyết định của
  C ngày 11/12/2026). Ba lượt E0, E0b, E1 huấn luyện từ đầu trên nhánh `feat/e0-pipeline`
  không nằm trong lượt test và không dùng để so sánh. B chưa xác nhận.

## 8. Chưa có, ngoài phạm vi của C

- Bootstrap ghép cặp theo ảnh.
- Bảng ánh xạ chỉ số LMDB sang `crop_id`: file dự đoán hiện đánh số theo chỉ số LMDB.
- Thời gian chạy test chưa đo. Trong lúc huấn luyện trên GPU của Kaggle, mỗi lượt validation
  7.191 từ mất khoảng 8 giây với E2 và 27 giây với E3 (theo `run_info.json`); trên CPU sẽ lâu
  hơn nhiều.
