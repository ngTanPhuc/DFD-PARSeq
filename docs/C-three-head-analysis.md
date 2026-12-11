# Phân tích mô hình ba nhánh trên validation

Người viết: thành viên C. Ngày 11/12/2026.

Tài liệu này so sánh từng từ giữa các cặp thí nghiệm để trả lời: mô hình ba nhánh mất và được
những từ nào so với baseline, và mất ở thành phần nào. Mọi số liệu đo trên tập validation
(7.191 từ), mỗi thí nghiệm ba seed 42, 43, 44, checkpoint `best`. Tập test chưa được đọc.

## 1. Tóm tắt

- **Ba nhánh không vượt một softmax.** Gộp ba seed, E2 đọc sai 678 lượt từ mà E0_pretrained
  đọc đúng, và đọc đúng 535 lượt từ mà E0_pretrained đọc sai: thiệt 143 lượt trên 21.573.
  Kết quả cùng chiều ở cả ba seed.
- **Phần thiệt nằm chủ yếu ở dấu, không phải ở chữ gốc.** Trong 143 lượt thiệt, 105 lượt là
  lỗi dấu (thêm thanh 34, sai biến thể 32, sai thanh 19, kết hợp 15, thiếu thanh 9) và 38 lượt
  là lỗi chữ gốc.
- **Ba nhánh nhỉnh hơn ở nhóm từ chứa tổ hợp hiếm**, kém hơn ở nhóm tổ hợp trung bình. Hướng
  này lặp lại ở cặp E3 so với E1_pretrained. Baseline chuỗi tách (E0b) cũng đạt mức tương
  đương ở nhóm hiếm, nên lợi ích này chưa thể quy riêng cho cấu trúc ba nhánh song song.
- **E7 là kết quả rõ nhất.** Với 20 tổ hợp bị loại khỏi train, mô hình một softmax không viết
  ra ký tự nào trong số đó; mô hình ba nhánh đọc đúng 32,6 % số ký tự này. Thanh ngã và các tổ
  hợp trên chữ `e` là chỗ yếu nhất.
- **Độ phân giải và ngữ cảnh phân rã không tạo khác biệt đo được.** Mặt nạ âm tiết sửa được
  ít nhưng gần như không làm hỏng: được 44 lượt, mất 16 lượt.

Chưa có kiểm định thống kê nào trong tài liệu này. Bootstrap ghép cặp theo ảnh là phần của
vai trò A và chưa có trong repo. Độ lệch chuẩn nêu dưới đây tính trên ba seed.

## 2. Dữ liệu và cách làm

**Nguồn.** File dự đoán và file metrics của các lượt chạy Kaggle, đã tải về `outputs/` ngày
10–11/12/2026. Không nạp mô hình, không giải mã lại ảnh.

**Kiểm tra trước khi so sánh.** Mỗi file dự đoán được chấm lại bằng `dfstr.evaluation` và
phải cho đúng số từ, số từ đúng, số từ đúng chữ gốc và số lỗi dấu đã lưu trong file metrics
tương ứng. Cả 42 lượt đối chiếu (7 cặp, 2 thí nghiệm, 3 seed) đều khớp. Danh sách chỉ số LMDB
trong file dự đoán cũng trùng với danh sách do quy tắc chọn mẫu sinh ra (7.191 trên 7.193 mẫu).

**Ghép cặp.** Hai thí nghiệm được ghép theo seed (42 với 42). Seed của hai thí nghiệm khác
nhau không có liên hệ gì ngoài con số, nên bảng còn kèm hai cách nhìn khác:

- *Gộp*: cộng số đếm của ba seed, mẫu số là 21.573 lượt từ.
- *Ổn định*: số từ mà cả ba seed của mô hình này đọc đúng và không seed nào của mô hình kia
  đọc đúng.

**Kết cục của một dự đoán.** Mỗi dự đoán nhận đúng một nhãn: đúng hoàn toàn; chỉ khác vị trí
đặt thanh (`hòa`/`hoà`); một trong sáu loại lỗi dấu của giao thức; hoặc sai chữ gốc.

**Nhóm từ.** Hai cách chia dưới đây mang tính thăm dò, xem trên validation. Nhóm đánh giá
chính thức của báo cáo do vai trò D chốt.

- *Loại từ*: có dấu (có ký tự mang biến thể, thanh hoặc `đ`); chỉ gồm chữ cái không dấu; còn
  lại (có chữ số hoặc ký hiệu).
- *Độ hiếm*: với từ có dấu, lấy tổ hợp hiếm nhất trong từ và số lần tổ hợp đó xuất hiện trong
  nhãn train (25.722 từ). Ba dải: dưới 100, từ 100 đến 999, từ 1.000 trở lên. Ngưỡng 100 trùng
  với ngưỡng của E7, nên dải dưới 100 chính là 227 từ chứa tổ hợp bị giữ lại của E7.

## 3. Kết quả

### 3.1. Tổng quan bảy cặp

Số đếm gộp ba seed. "Chênh" là số lượt từ mô hình được trừ số lượt mất. DER tập giao tính
trên các từ mà cả hai mô hình của cặp đều đúng chữ gốc, nên DER của cùng một thí nghiệm thay
đổi theo cặp.

| Mô hình so với baseline | Chỉ baseline đúng | Chỉ mô hình đúng | Chênh | DER tập giao: baseline → mô hình (%) | Ổn định: mất / được |
|---|---:|---:|---:|---|---:|
| E2 so với E0_pretrained | 678 | 535 | −143 | 5,51 ± 0,14 → 6,09 ± 0,18 | 17 / 15 |
| E2 so với E0b_pretrained | 624 | 576 | −48 | 5,77 ± 0,02 → 6,00 ± 0,11 | 13 / 16 |
| E3 so với E1_pretrained | 654 | 527 | −127 | 5,40 ± 0,14 → 5,98 ± 0,16 | 24 / 24 |
| E3 so với E2 | 530 | 568 | +38 | 6,05 ± 0,08 → 6,02 ± 0,19 | 14 / 14 |
| E4 so với E2 | 442 | 440 | −2 | 6,11 ± 0,16 → 6,15 ± 0,10 | 4 / 3 |
| E5 so với E2 | 16 | 44 | +28 | 6,29 ± 0,16 → 6,15 ± 0,16 | 1 / 3 |
| E7_E2 so với E7_E0_pretrained | 586 | 712 | +126 | 8,13 ± 0,12 → 7,37 ± 0,26 | 17 / 48 |

Ở sáu cặp so hai mô hình huấn luyện riêng, mỗi phía bất đồng từ 440 đến 712 lượt, lớn hơn
nhiều so với phần chênh. Cặp E4 so với E2 không có chênh lệch nào mà vẫn bất đồng 440 lượt mỗi
phía. Số từ bất đồng ổn định qua cả ba seed chỉ từ 3 đến 48 trên 7.191. Phần lớn bất đồng vì
vậy có vẻ là dao động giữa các lượt huấn luyện, không phải khác biệt có hệ thống giữa hai kiến
trúc.

### 3.2. Ba nhánh so với một softmax (E2 so với E0_pretrained)

| Gộp ba seed | Lượt từ | Tỷ lệ |
|---|---:|---:|
| Cả hai đúng | 17.402 | 80,67 % |
| Chỉ E0_pretrained đúng | 678 | 3,14 % |
| Chỉ E2 đúng | 535 | 2,48 % |
| Cả hai sai | 2.958 | 13,71 % |

Trong 2.958 lượt cả hai sai, 1.424 lượt (48 %) hai mô hình viết ra cùng một chuỗi sai.

Theo từng seed, số lượt chỉ E0_pretrained đúng / chỉ E2 đúng là 225 / 168, 232 / 195 và
221 / 172.

Bảng dưới cho biết bên thua đã viết gì. Cột "Mất" là kết cục của E2 trên 678 lượt chỉ
E0_pretrained đúng; cột "Được" là kết cục của E0_pretrained trên 535 lượt chỉ E2 đúng.

| Kết cục của bên thua | Mất | Được | Thiệt ròng của E2 |
|---|---:|---:|---:|
| Sai chữ gốc | 270 | 232 | 38 |
| Thêm thanh (`tone_added`) | 76 | 42 | 34 |
| Sai biến thể (`modifier_wrong`) | 96 | 64 | 32 |
| Sai thanh (`tone_wrong`) | 115 | 96 | 19 |
| Kết hợp (`combined`) | 40 | 25 | 15 |
| Thiếu thanh (`tone_missing`) | 64 | 55 | 9 |
| Nhầm `đ`/`d` (`d_stroke`) | 15 | 18 | −3 |
| Chỉ khác vị trí đặt thanh | 2 | 3 | −1 |
| Tổng | 678 | 535 | 143 |

Lỗi dấu chiếm 105 trên 143 lượt thiệt ròng (73 %). Hai loại nặng nhất là thêm thanh và sai
biến thể.

Theo loại từ (word accuracy / DER, %, trung bình ± độ lệch chuẩn qua seed):

| Loại từ | Số từ | E0_pretrained | E2 |
|---|---:|---|---|
| Có dấu | 4.349 | 84,01 ± 0,15 / 7,88 ± 0,21 | 83,36 ± 0,31 / 8,71 ± 0,15 |
| Chữ cái không dấu | 1.949 | 82,33 ± 0,03 / 2,73 ± 0,10 | 81,72 ± 0,11 / 3,22 ± 0,36 |
| Có chữ số hoặc ký hiệu | 893 | 86,04 ± 0,28 / 0,09 ± 0,08 | 85,22 ± 0,19 / 0,22 ± 0,15 |

E2 thấp hơn ở cả ba loại. DER trên từ không dấu tăng từ 2,73 % lên 3,22 %: mô hình ba nhánh
thêm dấu vào từ vốn không có dấu nhiều hơn.

### 3.3. Theo độ hiếm của tổ hợp

Word accuracy / DER (%), trung bình ± độ lệch chuẩn qua seed.

| Thí nghiệm | Dưới 100 (227 từ) | 100 đến 999 (3.260 từ) | Từ 1.000 (862 từ) |
|---|---|---|---|
| E0_pretrained | 66,37 ± 2,69 / 19,10 ± 3,41 | 84,47 ± 0,15 / 7,81 ± 0,09 | 86,93 ± 0,35 / 5,35 ± 0,49 |
| E0b_pretrained | 70,04 ± 1,53 / 15,48 ± 0,74 | 83,80 ± 0,08 / 8,45 ± 0,06 | 86,31 ± 0,42 / 5,66 ± 0,40 |
| E2 | 69,31 ± 0,92 / 16,41 ± 1,83 | 83,49 ± 0,29 / 9,06 ± 0,14 | 86,58 ± 0,55 / 5,49 ± 0,33 |
| E1_pretrained | 67,25 ± 1,99 / 18,63 ± 1,83 | 84,59 ± 0,30 / 7,64 ± 0,14 | 86,47 ± 0,47 / 5,46 ± 0,32 |
| E3 | 70,19 ± 0,92 / 14,71 ± 0,38 | 83,32 ± 0,17 / 9,27 ± 0,16 | 86,35 ± 0,75 / 5,90 ± 0,67 |

- Ở dải dưới 100, hai mô hình ba nhánh (E2, E3) cao hơn baseline một softmax cùng độ phân
  giải khoảng 3 điểm word accuracy và thấp hơn 2,7 đến 3,9 điểm DER. Dải này chỉ có 227 từ và
  độ lệch chuẩn của baseline lên tới 2,69 điểm, nên đây mới là xu hướng.
- E0b (chuỗi tách) đạt 70,04 % ở dải này, ngang E2. Lợi ích ở tổ hợp hiếm có vẻ đến từ việc
  tách dấu nói chung, không riêng từ ba nhánh song song.
- Ở dải 100 đến 999, nơi có 3.260 từ, ba nhánh kém hơn 1,0 đến 1,3 điểm word accuracy và 1,3
  đến 1,6 điểm DER. Phần lớn phần thiệt chung của E2 nằm ở dải này: khoảng 32 trên 48 từ mỗi
  seed, ước tính từ chênh lệch word accuracy.

### 3.4. Độ phân giải (E3) và ngữ cảnh phân rã (E4)

- **E3 so với E2.** Tăng ảnh lên 64×256 được 38 lượt từ ròng trên 21.573; DER tập giao gần
  như không đổi (6,05 % → 6,02 %). Phần được nằm ở từ không dấu (81,72 % → 82,08 %) và từ có
  chữ số hoặc ký hiệu (85,22 % → 86,45 %), không nằm ở từ có dấu (83,36 % → 83,24 %).
- **E3 so với E1_pretrained.** Khoảng cách giữa ba nhánh và một softmax giữ nguyên ở độ phân
  giải cao: thiệt 127 lượt, DER tập giao 5,40 % → 5,98 %.
- **E4 so với E2.** Mất 442, được 440. Số từ bất đồng ổn định qua ba seed là 4 và 3. Ngữ cảnh
  phân rã không tạo khác biệt đo được.

### 3.5. Mặt nạ âm tiết (E5 so với E2)

E5 giải mã lại ba checkpoint của E2 với mặt nạ âm tiết mềm, α = 4.

- Mặt nạ đổi kết quả ở 60 lượt từ trên 21.573: được 44, mất 16.
- 44 lượt được vốn là lỗi thêm thanh (19), sai biến thể (13), thiếu thanh (10), nhầm `đ`/`d` (2).
- 16 lượt mất thành lỗi thiếu thanh (10), sai biến thể (4), thêm thanh (2).
- Phần được tập trung ở từ không dấu: DER nhóm này giảm từ 3,22 % xuống 2,71 %.
- Ở dải tổ hợp hiếm (dưới 100), mặt nạ làm kém đi: word accuracy 69,31 % → 68,28 %.

### 3.6. Tổ hợp bị giữ lại (E7)

Thiết lập: 20 tổ hợp xuất hiện dưới 100 lần trong train bị loại, kéo theo 786 trên 25.722 từ
train. Validation giữ nguyên; 227 từ validation chứa ít nhất một tổ hợp bị giữ lại.

| Trên 227 từ chứa tổ hợp bị giữ lại (%) | E7_E0_pretrained | E7_E2 |
|---|---|---|
| Word accuracy | 2,20 ± 1,59 | 32,16 ± 0,76 |
| Đúng chữ gốc | 87,37 ± 1,55 | 88,99 ± 0,76 |
| Ký tự bị giữ lại đọc đúng, trên mọi vị trí | 2,35 ± 1,35 | 32,60 ± 1,17 |
| Ký tự bị giữ lại đọc đúng, khi từ đúng chữ gốc | 2,67 ± 1,50 | 36,63 ± 1,00 |
| Word accuracy trên 6.964 từ còn lại | 84,21 ± 0,21 | 83,84 ± 0,29 |

**Con số 2,20 % của baseline không phải là khả năng ghép tổ hợp.** Gộp ba seed, baseline đọc
đúng 16 trên 681 vị trí, cả 16 đều là `ỷ`. Ở cả 16 vị trí, nhãn validation viết theo kiểu đặt
thanh cũ và dự đoán thô của baseline không chứa ký tự bị giữ lại nào: baseline viết `ủy`, và
bước chuẩn hoá vị trí đặt thanh của metric tính nó là `uỷ`. Mô hình một softmax vì vậy không
viết ra tổ hợp bị giữ lại nào. Chi tiết này nên được nêu trong báo cáo khi trình bày E7.

Ở seed 42 của E7_E2, 68 trên 77 vị trí đọc đúng có chuỗi dự đoán thô thật sự chứa ký tự bị
giữ lại.

Theo thanh của tổ hợp bị giữ lại, gộp ba seed của E7_E2:

| Thanh | Tổ hợp | Vị trí | Đọc đúng | Tỷ lệ | Số ký tự mang thanh này còn lại trong train |
|---|---|---:|---:|---:|---:|
| Huyền | `ỳ` `è` `ằ` `ù` | 177 | 81 | 45,8 % | 3.050 |
| Nặng | `ỵ` `ẹ` `ặ` | 135 | 47 | 34,8 % | 3.080 |
| Hỏi | `ẳ` `ỏ` `ỷ` `ẻ` | 147 | 50 | 34,0 % | 1.464 |
| Sắc | `é` | 63 | 15 | 23,8 % | 3.684 |
| Ngã | `ẽ` `ẵ` `ỡ` `ẫ` `õ` `ũ` `ỗ` `ỹ` | 159 | 29 | 18,2 % | 524 |
| Tổng | 20 tổ hợp | 681 | 222 | 32,6 % | |

- Thanh ngã yếu nhất và cũng là thanh ít mẫu nhất còn lại trong train. `ẽ` (0 trên 12) và `ẵ`
  (0 trên 9) không được đọc đúng lần nào; `ỹ` đúng 3 trên 42.
- Số mẫu của thanh không giải thích hết: thanh sắc nhiều mẫu nhất nhưng `é` chỉ đúng 15 trên
  63. Năm tổ hợp trên chữ `e` (`ẽ`, `è`, `ẹ`, `é`, `ẻ`) cộng lại đúng 43 trên 207 (20,8 %),
  trong khi `ù` đúng 53 trên 81 (65,4 %). Nguyên nhân chưa được kiểm tra.
- Trên các từ không chứa tổ hợp bị giữ lại, ba nhánh vẫn thấp hơn một softmax (83,84 % so với
  84,21 %), cùng chiều với mục 3.2.

### 3.7. Độ chính xác của từng nhánh

Đo theo từng vị trí ký tự, một lượt teacher-forced theo thứ tự trái sang phải, 33.935 vị trí.
Giá trị là %, trung bình ± độ lệch chuẩn qua seed.

| Thí nghiệm | Chữ gốc | Biến thể | Thanh | Cả ba đúng | Argmax độc lập cho tổ hợp không hợp lệ |
|---|---|---|---|---|---|
| E2 | 95,44 ± 0,05 | 99,09 ± 0,02 | 98,25 ± 0,04 | 93,67 ± 0,06 | 0,04 ± 0,02 |
| E3 | 95,60 ± 0,10 | 99,10 ± 0,04 | 98,29 ± 0,03 | 93,86 ± 0,13 | 0,03 ± 0,01 |
| E4 | 95,41 ± 0,15 | 99,10 ± 0,04 | 98,21 ± 0,03 | 93,57 ± 0,17 | 0,03 ± 0,00 |
| E7_E2 | 95,41 ± 0,07 | 98,91 ± 0,02 | 98,15 ± 0,02 | 93,43 ± 0,11 | 0,04 ± 0,00 |

- Nhánh chữ gốc là nhánh yếu nhất; nhánh thanh sai nhiều gần gấp đôi nhánh biến thể.
- Ba nhánh lấy argmax riêng rẽ chỉ cho ra tổ hợp không có trong bộ 228 ký tự ở 0,03 đến
  0,04 % số vị trí. Bước ghép trên 228 ký tự hợp lệ gần như không phải sửa gì, và mặt nạ âm
  tiết có rất ít chỗ để cải thiện, khớp với mục 3.5.
- Các số này đo với ngữ cảnh đúng (teacher forcing), nên không so trực tiếp được với DER, vốn
  đo trên chuỗi giải mã tự hồi quy.

## 4. Ví dụ thất bại

Mỗi cặp có một file CSV liệt kê các từ bất đồng ổn định qua cả ba seed, kèm nhãn thật, dự
đoán của từng seed và kết cục. Số từ trong từng file:

| Cặp | Số từ |
|---|---:|
| E2 so với E0_pretrained | 32 |
| E2 so với E0b_pretrained | 29 |
| E3 so với E1_pretrained | 48 |
| E3 so với E2 | 28 |
| E4 so với E2 | 7 |
| E5 so với E2 | 4 |
| E7_E2 so với E7_E0_pretrained | 65 |

- Các file nằm ở `data/interim/analysis/`, thư mục không được commit. Chúng chứa nhãn thật
  của VinText nên không được chép ra ngoài `data/`.
- Tài liệu này chỉ ghi chỉ số LMDB của các ví dụ đã chọn (mục 4.2), không ghi nhãn hay ảnh.
- Cách trình bày ví dụ trong báo cáo (ảnh và nhãn của VinText) cần nhóm thống nhất cho đúng
  điều kiện sử dụng dữ liệu.

### 4.1. Trang xem để chọn ví dụ

Mỗi cặp có thêm một trang HTML đặt ảnh cắt cạnh nhãn và bản đọc của từng seed, dựng ngày
11/12/2026:

```bash
uv run python scripts/make_example_gallery.py --baseline E0_pretrained --model E2
```

- Trang nằm ở `data/interim/analysis/<mô hình>_vs_<baseline>_validation_gallery.html`, mở bằng
  trình duyệt. Trang chứa ảnh và nhãn của VinText nên cũng không được commit hay chép ra ngoài
  `data/`.
- Các từ chia theo hai nhóm (baseline đúng còn mô hình sai, và ngược lại), rồi theo loại lỗi
  của bên sai.
- Dòng tô vàng là gợi ý. Quy tắc gợi ý không đọc nội dung chữ: bên sai mắc cùng một loại lỗi ở
  cả ba seed, mỗi loại lỗi lấy tối đa ba từ, ưu tiên ảnh cao hơn vì dễ đọc khi in. Gợi ý chỉ
  là điểm bắt đầu; việc chọn vẫn cần người xem ảnh.

| Cặp | Số từ | Số dòng gợi ý |
|---|---:|---:|
| E2 so với E0_pretrained | 32 | 18 |
| E2 so với E0b_pretrained | 29 | 18 |
| E3 so với E1_pretrained | 48 | 23 |
| E3 so với E2 | 28 | 16 |
| E4 so với E2 | 7 | 6 |
| E5 so với E2 | 4 | 3 |
| E7_E2 so với E7_E0_pretrained | 65 | 20 |

Khi chọn, nên ưu tiên theo thứ tự:

1. Cặp E2 so với E0_pretrained: lấy ví dụ ở cả hai chiều, mỗi chiều phủ các loại lỗi chiếm
   phần lớn mức chênh ở mục 3.2 (thêm thanh, sai biến thể, sai thanh).
2. Cặp E7: lấy vài từ ở nhóm ba nhánh đúng còn baseline sai (48 từ). Trang không đánh dấu
   từ nào chứa tổ hợp bị giữ lại, nên cần nhìn nhãn để nhận ra.
3. Cặp E5 so với E2: cả bốn từ đều đáng xem vì chúng cho thấy mặt nạ sửa gì và làm hỏng gì.

Ví dụ đã chọn nên được ghi lại bằng tên cặp và cột `LMDB` của trang. Chỉ số LMDB không phải
nhãn thật nên ghi được vào tài liệu trong repo.

### 4.2. Ví dụ đã chọn

11 từ dưới đây do `scripts/select_failure_examples.py` chọn theo quy tắc, sau đó được xem ảnh
ngày 11/12/2026. Thành viên C xác nhận danh sách cùng ngày
(`checked_by_a_person` là `true` trong file review).

Quy tắc, theo thứ tự ưu tiên:

1. Bên sai mắc đúng loại lỗi đó ở cả ba seed.
2. Bên sai viết cùng một bản đọc sai ở cả ba seed.
3. Ảnh rộng ít nhất bằng cao (chữ viết dọc khó trình bày).
4. Ảnh cao hơn được lấy trước; nếu bằng nhau thì theo chỉ số LMDB.

Số lượng định trước: cặp chính lấy bốn từ ba nhánh làm kém đi và ba từ ba nhánh sửa được;
cặp E7 lấy ba từ chứa tổ hợp bị giữ lại (trong 39 từ như vậy); cặp E5 lấy cả bốn từ. Lượt
chọn đầu cho 14 từ; sáu từ bị loại khi xem ảnh và quy tắc lấy từ kế tiếp nếu còn.

| Cặp | Chiều | Loại lỗi của bên sai | LMDB | Ảnh (rộng × cao) | Nhận xét khi xem ảnh |
|---|---|---|---:|---|---|
| E2 so với E0_pretrained | baseline đúng, mô hình sai | `tone_added` | 2880 | 37 × 144 | Rõ. Từ tiếng Anh viết dọc, ảnh xoay 90°; ba nhánh thêm thanh vào một chữ không dấu |
| E2 so với E0_pretrained | baseline đúng, mô hình sai | `modifier_wrong` | 6064 | 53 × 25 | Rõ |
| E2 so với E0_pretrained | baseline đúng, mô hình sai | `tone_wrong` | 6840 | 34 × 22 | Rõ |
| E2 so với E0_pretrained | mô hình đúng, baseline sai | `modifier_wrong` | 5306 | 33 × 23 | Rất rõ |
| E2 so với E0_pretrained | mô hình đúng, baseline sai | `tone_wrong` | 1332 | 44 × 22 | Đọc được, hơi nhoè |
| E2 so với E0_pretrained | mô hình đúng, baseline sai | `tone_missing` | 2463 | 88 × 24 | Rõ |
| E7_E2 so với E7_E0_pretrained | mô hình đúng, baseline sai | `modifier_wrong` | 2903 | 73 × 68 | Rõ |
| E7_E2 so với E7_E0_pretrained | mô hình đúng, baseline sai | `tone_wrong` | 6087 | 336 × 138 | Rất rõ |
| E7_E2 so với E7_E0_pretrained | mô hình đúng, baseline sai | `tone_missing` | 1455 | 199 × 94 | Rõ |
| E5 so với E2 | mô hình đúng, baseline sai | `tone_missing` | 2475 | 67 × 49 | Rõ; dấu nặng sát mép dưới ảnh, gần như không thấy |
| E5 so với E2 | mô hình đúng, baseline sai | `tone_missing` | 6844 | 56 × 23 | Rõ; dấu nặng sát mép dưới ảnh, gần như không thấy |

Sáu từ bị loại, ghi trong `results/analysis/failure_examples_review_validation.json`:

| Cặp | LMDB | Lý do |
|---|---:|---|
| E2 so với E0_pretrained | 2638 | Ảnh không đọc được |
| E2 so với E0_pretrained | 4058 | Ảnh không đọc được |
| E2 so với E0_pretrained | 6624 | Trong ảnh không thấy rõ dấu mà nhãn ghi |
| E2 so với E0_pretrained | 1148 | Ảnh nhoè; từ kế tiếp cùng loại rõ hơn nhiều |
| E5 so với E2 | 2210 | Ảnh quá nhỏ (10 × 19), chỉ là một mảnh chữ |
| E5 so với E2 | 6187 | Nhãn không khớp ảnh: ảnh có dấu, nhãn không có |

Điều rút ra khi xem ảnh:

- **Không có ví dụ sai chữ gốc dùng được.** Hai từ mà ba nhánh sai chữ gốc ổn định ở cả ba
  seed đều là ảnh không đọc được. Ô này trong kế hoạch để trống.
- **Một trong ba lượt "sửa được" ổn định của mặt nạ âm tiết là do nhãn.** Ở LMDB 6187, E2 đọc
  đúng theo ảnh (có dấu), mặt nạ bỏ dấu vì âm tiết không hợp lệ theo chính tả tiếng Việt, và
  kết quả trùng với nhãn vốn thiếu dấu. Đây là một từ mượn. Không nên dùng nó làm bằng chứng
  rằng mặt nạ sửa lỗi.
- **Hai lượt sửa còn lại của mặt nạ cùng một kiểu:** dấu nặng nằm sát mép dưới ảnh cắt, E2 bỏ
  sót, mặt nạ khôi phục vì vần kết thúc bằng phụ âm tắc phải mang thanh sắc hoặc nặng.
- **Không có ví dụ mặt nạ làm hỏng dùng được.** Chỉ có một từ mà mặt nạ làm hỏng ở cả ba
  seed, và ảnh của nó quá nhỏ.
- Ví dụ thêm thanh của cặp chính (LMDB 2880) là một từ tiếng Anh. Thêm thanh cũng là
  loại lỗi đóng góp nhiều nhất vào mức chênh ở mục 3.2 (34 trên 105 lượt).

File và cách dùng:

- Danh sách máy đọc được: `results/analysis/failure_examples_validation.json`. File chỉ có tên
  cặp, chiều, loại lỗi, chỉ số LMDB và kích thước ảnh; không có nhãn hay dự đoán.
- Trang có ảnh và nhãn của 11 từ: `data/interim/analysis/failure_examples_validation.html`.
  Trang này không được commit hay chép ra ngoài `data/`.
- Muốn loại thêm một từ thì thêm một dòng vào file review rồi chạy lại script với
  `--overwrite`; quy tắc tự lấy từ kế tiếp.

## 5. Giới hạn và việc còn mở

- Chưa có kiểm định thống kê. Cần bootstrap ghép cặp theo ảnh (vai trò A) trước khi kết luận
  về bất kỳ chênh lệch nào ở trên.
- Mọi số liệu thuộc tập validation, cũng là tập dùng để chọn checkpoint và chọn α.
- Chưa chia nhóm theo chiều cao vùng chữ: cần bảng ánh xạ chỉ số LMDB sang `crop_id`, hiện
  chưa có.
- Mọi lượt chạy dùng `lambda_modifier = lambda_tone = 1.0`. Trọng số loss chưa được dò trên
  validation, nên chưa biết phần thiệt ở lỗi dấu có giảm được bằng cách này hay không.
- Nguyên nhân tổ hợp trên chữ `e` yếu trong E7 chưa được kiểm tra.
- Seed 42 của E3 trong lượt chạy ba seed (83,03 %) khác lượt chạy một seed trước đó (82,84 %)
  dù tham số ghi trong `run_info.json` giống nhau. Tài liệu này dùng lượt ba seed.

## 6. Tái lập

Số liệu trong tài liệu lấy từ `results/analysis/<mô hình>_vs_<baseline>_validation.json`.
File metrics và file dự đoán của 11 thí nghiệm đã được chép nguyên vẹn vào `results/metrics/`
và `results/predictions/` ngày 11/12/2026. Lệnh sinh một file phân tích từ đó:

```bash
uv run python scripts/analyze_predictions.py --baseline E0_pretrained --model E2
```

Chạy lại cả bảy cặp từ `results/` cho ra đúng từng byte các file trong `results/analysis/`.

Bảy cặp đã chạy: E0_pretrained → E2, E0b_pretrained → E2, E1_pretrained → E3, E2 → E3,
E2 → E4, E2 → E5, E7_E0_pretrained → E7_E2. Mã nằm ở `src/dfstr/experiments/analysis.py`,
kiểm thử ở `tests/test_analysis.py`. Trang xem ví dụ và việc chọn ví dụ:
`src/dfstr/experiments/gallery.py`, `scripts/make_example_gallery.py`,
`scripts/select_failure_examples.py`, kiểm thử ở `tests/test_gallery.py`.
