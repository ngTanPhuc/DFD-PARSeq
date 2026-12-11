# Việc còn lại của từng thành viên

Lập ngày 11/12/2026 bởi thành viên C. Hạn nộp: 13/12/2026.

Phần của A, B và D được suy ra từ bảng phân công trong đề cương v2 và từ hiện trạng repo; đây
là cách hiểu của C, chưa được ba thành viên đó xác nhận. Ai thấy sai phần của mình thì sửa
thẳng vào file này. Đánh dấu `[x]` khi xong.

Tài liệu liên quan:

- `docs/C-freeze-proposal.md`: biên bản khoá cấu hình (so sánh chính, ngưỡng, bảng xác nhận).
- `docs/C-test-handover.md`: checkpoint, bước chạy thử và lệnh chạy test.
- `docs/C-three-head-analysis.md`: phân tích kết quả validation và ví dụ thất bại.

## 1. Thứ tự phụ thuộc

Lượt test chỉ chạy được khi ba việc đầu xong; mọi bảng số của báo cáo chờ lượt test.

1. C commit và đẩy mã, tài liệu lên GitHub; chia sẻ checkpoint cho A.
2. Cả nhóm chốt ngưỡng và ký biên bản khoá cấu hình.
3. A chạy thử trên validation và nhận dòng `equal to the metrics the run stored: yes`.
4. A chạy test một lần.
5. A tính bootstrap; C chạy lại phân tích trên test; D dựng bảng, hình và hoàn thiện báo cáo.

## 2. Cả nhóm

- [ ] Chốt hai ngưỡng ở mục 4 của biên bản khoá. C đề xuất: word accuracy được giảm tối đa
      0,5 điểm, DER phải giảm ít nhất 0,3 điểm. Cột "Nhóm chốt" còn trống.
- [ ] Chốt bốn so sánh chính ở mục 3 của biên bản khoá.
- [ ] Quyết định về nhóm đánh giá theo chiều cao vùng chữ: bỏ và ghi vào giới hạn, hoặc chốt
      hai mốc chiều cao trước khi chạy test. Nhóm này chưa có mã.
- [ ] Sửa ma trận thí nghiệm trong README cho khớp tên đang dùng (`E0_pretrained`,
      `E0b_pretrained`, `E1_pretrained`, `E6_E0_pretrained`, `E7_E0_pretrained`, `E7_E2`).
- [ ] Quyết định báo cáo có in ảnh crop và nhãn VinText hay không, theo điều kiện sử dụng dữ
      liệu (chỉ cho nghiên cứu và giáo dục, không phân phối lại).
- [ ] Ghi rõ trong báo cáo ai chạy thí nghiệm nào. Cả 11 lượt chạy hiện nằm trên tài khoản
      Kaggle của C.

## 3. A: dữ liệu và đánh giá

Trước lượt test:

- [ ] Điền dòng A trong bảng xác nhận của biên bản khoá (giao thức đánh giá, lệnh test).
- [ ] Tải 24 checkpoint về và kiểm bằng `sha256sum -c docs/C-test-checkpoints.sha256`.
- [ ] Chạy thử `scripts/evaluate.py` trên validation theo mục 4 của bản bàn giao. Script này
      chưa từng chấm một checkpoint thật; nếu kết quả in `NO` thì báo C trước khi làm tiếp.
      Nên chạy trên máy có GPU.
- [ ] Dựng bảng ánh xạ chỉ số LMDB sang `crop_id`. File dự đoán hiện đánh số theo chỉ số LMDB.

Lượt test:

- [ ] Chạy 11 lệnh ở mục 5 của bản bàn giao, đúng một lần, sau khi đủ bốn dòng xác nhận.

Sau lượt test:

- [ ] Viết và chạy bootstrap ghép cặp theo ảnh cho bốn so sánh chính. Mã chưa có; điều kiện
      thống kê ở mục 4 của biên bản khoá phụ thuộc vào nó.
- [ ] Gửi file metrics và file dự đoán của test cho C và D.

## 4. B: baseline và hạ tầng huấn luyện

- [ ] Điền dòng B trong bảng xác nhận: đồng ý dùng `E0_pretrained`, `E0b_pretrained` và
      `E1_pretrained` làm baseline của báo cáo. Ba lượt E0, E0b, E1 trên nhánh
      `feat/e0-pipeline` huấn luyện từ đầu, trong khi đề cương ghi dùng encoder pretrained.
- [ ] Đọc lại cấu hình của ba lượt pretrained và của hai lượt E6 (`configs/experiment/`), vì
      theo phân công đây là phần của B.
- [ ] Xử lý nhánh `feat/e0-pipeline` trước khi gộp vào `main`:
  - ghi chú hoặc đổi tên kết quả E0, E0b, E1 huấn luyện từ đầu để không lẫn với lượt
    pretrained;
  - giải quyết xung đột ở `docs/dependency-conflicts.md` (C cũng đã sửa file này);
  - nhánh thêm `imgaug` và ghim `numpy>=1.26,<2` trong `pyproject.toml`; sau khi gộp cả nhóm
    cần chạy lại `uv sync`.
- [ ] Bảng GPU-giờ của các lượt huấn luyện (sản phẩm bàn giao của B theo đề cương). Thời gian
      từng lượt có trong `results/metrics/<thí nghiệm>_run_info.json`.
- [ ] Đọc chéo mã đánh giá của A (theo đề cương).

## 5. C: mô hình đề xuất

- [ ] Commit và đẩy toàn bộ phần chưa commit lên GitHub.
- [ ] Thêm A làm người xem của tám notebook Kaggle (danh sách ở mục 3 của bản bàn giao).
- [ ] Gửi nhóm biên bản khoá cấu hình và điền dòng C.
- [ ] Báo B về quyết định baseline ở mục 4.
- [ ] Sửa `scripts/evaluate.py` nếu bước chạy thử của A in `NO`.
- [ ] Sau lượt test: chạy lại `scripts/analyze_predictions.py` cho bảy cặp với
      `--split test --frozen-test-run` (mục 6 của bản bàn giao) và cập nhật số cho D.
- [ ] Đọc chéo mã baseline của B (theo đề cương). Baseline của báo cáo nay là mã của C, nên
      nhóm cần thống nhất ai đọc mã nào.

Đã xong, chờ D dùng: `reports/paper/proposed_method.tex`, `reports/figures/architecture.pdf`,
`reports/paper/references.bib`, và danh sách 11 ví dụ thất bại
(`results/analysis/failure_examples_validation.json`).

## 6. D: khái quát hoá, phân tích và báo cáo

- [ ] Điền dòng D trong bảng xác nhận: ngưỡng giữ lại 100 của E7, bốn so sánh chính và nhóm
      đánh giá.
- [ ] Dựng báo cáo tiếng Anh theo khung LNCS trong `reports/paper/`. Bản nháp Proposed Method
      mới được biên dịch với lớp `article`, chưa thử với `llncs`.
- [ ] Trong bản nháp Proposed Method:
  - ghi giá trị α = 4 của mặt nạ âm tiết ở mục này hoặc ở mục Experimental setup, sau khi
    cấu hình được khoá (chỗ đánh dấu TODO);
  - thêm số tập LNCS cho bài PARSeq trong `references.bib` nếu kiểu trích dẫn cần; trường này
    đang để trống.
- [ ] Viết Related work và thêm các mục trích dẫn còn lại. Mỗi mục phải chép từ nguồn, không
      điền theo trí nhớ.
- [ ] Bảng và hình kết quả, sau lượt test. Chưa có script dựng bảng từ `results/metrics/`.
- [ ] Chọn ví dụ thất bại để đưa vào báo cáo từ 11 từ đã chọn (mục 4.2 của bản phân tích), sau
      khi nhóm quyết định về việc in ảnh VinText. Hai điểm cần nêu: không có ví dụ sai chữ gốc
      dùng được, và một lượt "sửa được" của mặt nạ âm tiết là do nhãn thiếu dấu.
- [ ] Nêu các điểm lệch so với đề cương trong báo cáo (mục 6 của biên bản khoá).
- [ ] Đối chiếu số trong báo cáo với file dự đoán (theo đề cương).
- [ ] Cập nhật README và đóng gói. README còn trỏ tới các file đã bị xoá ở commit `6d5e7a9`.

## 7. Chưa có người nhận

- Script Slurm: chưa có. Mọi lượt huấn luyện đã chạy trên Kaggle.
- Thời gian suy luận và bộ nhớ: chưa đo.
