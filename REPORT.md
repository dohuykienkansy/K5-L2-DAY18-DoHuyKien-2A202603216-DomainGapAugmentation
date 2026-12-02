# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603216
Link fork GitHub: https://github.com/dohuykienkansy/K5-L2-DAY18-DoHuyKien-2A202603216-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Local GPU: NVIDIA GeForce RTX 4050 Laptop GPU 6GB)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Sau khi rà bằng mắt toàn bộ 24 ảnh tập `test_real` (`r011.jpg`–`r034.jpg`) và 30 ảnh tập `real_train` (`r045.jpg`–`r079.jpg`), thống kê từ `python scripts/lab.py labels` so với nhãn gán sẵn của YOLO26x như sau:
- **Tập `test` (24 ảnh):** tổng cộng **104 `car`** và **31 `person`** — so với gán sẵn: **giữ nguyên 135, chỉnh 0, thêm 0, xóa 8**.
- **Tập `train` (30 ảnh):** tổng cộng **137 `car`** và **14 `person`** — so với gán sẵn: **giữ nguyên 146, chỉnh 0, thêm 5, xóa 31**.

**Các lỗi phổ biến gặp phải trong nhãn gán sẵn (kèm ảnh minh họa):**
- **Gán nhầm mũi xe/táp-lô của chính xe gắn camera ở sát đáy ảnh (`y ≈ 266–300`) thành `car`:** xuất hiện nhiều ở cả hai tập (thậm chí vẽ trùng 2 box chồng nhau ở đáy), đã được xóa ở `r019.jpg`, `r030.jpg` (tập test) và 16 ảnh tập train như `r045.jpg`, `r047.jpg`, `r053.jpg`, `r058.jpg`, `r061.jpg`, `r067.jpg`.
- **Gán nhầm người đi xe đạp thành `person`:** ở `r025.jpg`, box `person` bên trái ảnh thực chất là người đang đi xe đạp nên đã xóa theo quy tắc.
- **Nhận nhầm vật thể nền (cây cối) thành `car`:** đã xóa box gán nhầm bụi cây ở `r067.jpg` và gốc cây ở `r077.jpg`.
- **Vẽ trùng nhiều box trên cùng một xe:** đã xóa các box chồng lấn dư thừa trên cùng xe ở `r028.jpg`, `r029.jpg`, `r032.jpg`.
- **Bỏ sót hoặc cắt thiếu người đi bộ (`person`) và xe (`car`):** ở `r053.jpg` bổ sung 1 `person` bị sót; ở `r058.jpg` bổ sung 2 `person` và 1 `car` bị sót, đồng thời mở rộng lại box `person` vốn chỉ ôm từ hông xuống chân lên đủ cả phần thân trên và đầu (do biên độ dịch chuyển lớn hơn ngưỡng IoU 0,5 nên công cụ thống kê ghi nhận thay đổi thành 1 xóa + 1 thêm).

**Trường hợp khó quyết định và cách xử lý nhất quán:**
1. *Phần phản chiếu và nắp capo của xe gắn camera ở sát mép dưới ảnh* (gặp ở `r019.jpg`, `r030.jpg`, `r047.jpg`, `r054.jpg`, `r061.jpg`...): rất dễ khiến model nhầm thành xe phía trước, nên thống nhất **xóa toàn bộ** ở cả hai tập để tránh làm sai lệch việc học và đánh giá.
2. *Các xe ở quá xa sát đường chân trời* (như ở `r029.jpg`, `r045.jpg`, `r046.jpg`, `r057.jpg`, `r060.jpg`): vật thể mờ, khó xác định biên chính xác và diện tích nhỏ hơn ngưỡng **12×12 pixel (`< 144 px²`)**, nên thống nhất bỏ qua theo đúng quy chuẩn của bài lab (`lab.py` cũng tự lọc bỏ các box nhỏ hơn `144 px²`).

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 57.7 | 62.5 | 52.9 | 89.8 |
| synth_only | 34.7 | 39.2 | 30.2 | 97.4 |

Trên hàng `synth_only`, mô hình đạt tới **97.4 AP50** trên tập kiểm tra mô phỏng `test_synth`, nhưng khi suy luận trên 24 ảnh đường thật `test_real`, **AP50 thật chỉ còn 34.7** (chênh lệch domain gap lên tới **62.7 điểm AP50**). Trong khi đó, `real_only` dù chỉ có 30 ảnh train thật nhưng đạt **57.7 AP50 thật** (vượt `synth_only` 23.0 điểm), tuy nhiên lớp `person` của `real_only` vẫn khá thấp (**52.9** so với `62.5` của `car`) do tập `real_train` chỉ có 14 nhãn `person` (và trong `results/real_only_misses.jpg`, `real_only` bỏ sót hoàn toàn hai người đi bộ kích thước lớn sang đường ở `r024.jpg` cũng như người đi bộ nhỏ trong bóng râm ở `r015.jpg`).

Quan sát ảnh `results/synth_only_misses.jpg` cho thấy mức độ bỏ sót rất nghiêm trọng khi chuyển từ mô phỏng sang ảnh thật:
- **Ở ảnh `r028.jpg`:** `synth_only` bỏ sót hầu như toàn bộ cả `car` lẫn `person` (khung đỏ phủ gần hết các xe đỗ dọc bãi xe, chiếc bán tải trắng lớn ở góc phải và 3 người đi bộ băng qua đường).
- **Ở ảnh `r011.jpg`:** mô hình chỉ phát hiện được 1 ô tô trắng phía trước, bỏ sót hoàn toàn xe tải Penske bên trái, toàn bộ 4 người đi bộ đứng trong vùng tối dưới tán cây bên phải và các xe ở xa.
- **Ở ảnh `r015.jpg` và `r020.jpg`:** hàng loạt xe đỗ sát nhau hoặc bị che khuất một phần dọc lề đường và người đi bộ ở rìa khung hình bị bỏ sót hoặc dự đoán lệch khung.

**Nguyên nhân cốt lõi từ sự khác biệt giữa ảnh thật và ảnh mô phỏng CARLA (`results/synth_only_batch.jpg`):**
1. **Phân bố thời tiết và ánh sáng lệch mạnh:** 3/4 số ảnh `synth` (336/448 ảnh) là cảnh ban đêm, mưa hoặc sương mù dày đặc với mặt đường ướt phản chiếu bóng đèn, trong khi 100% ảnh `test_real` là ban ngày khô ráo có bóng râm cây cối và tương phản nắng gắt thực tế.
2. **Chất liệu render và bối cảnh khác biệt:** ảnh CARLA có bề mặt đường nhựa, xe cộ và người đi bộ mịn, sạch, ít chi tiết nhiễu nền; gần như không có hàng xe đỗ san sát bị che khuất một phần như ở `r028.jpg`, `r015.jpg` hay xe cỡ lớn góc gần cắt mép ảnh. Ngoài ra, nhiều ảnh `synth` có `n_car = 0` xuất hiện xe buýt CARLA lớn chắn ngang đường (vốn không được gán nhãn `car`), dễ làm lệch biểu diễn đặc trưng khi train thuần bằng synthetic.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

### Lượt 1 (`thu1`): Trộn cơ bản 30 ảnh thật + 200 ảnh synthetic (`30+200+0`, `iterations=400`, `imgsz=480`, `freeze=10`)
- **Giả thuyết & Thay đổi:** So với baseline `real_only` (chỉ có 14 nhãn `person`), bổ sung 200 ảnh synthetic không lọc (lấy ngẫu nhiên theo seed 0 từ 448 ảnh CARLA) sẽ cung cấp thêm mẫu người đi bộ và xe cộ để cải thiện AP50 trên ảnh thật.
- **Kết quả & Soát ảnh:** **AP50 thật = 59.5** (`car` **68.9**, `person` **50.1**, Recall `54.1`, Precision `75.3`, `AP50 synth` `99.8`). So với `real_only`, `car` tăng `+6.4`, kéo tổng AP50 tăng `+1.8`. Tuy nhiên soi `results/thu1_batch.jpg` cho thấy phần lớn ảnh trong batch vẫn là ảnh đêm/mưa/sương và ảnh có xe buýt CARLA (`n_car = 0`); trên `results/thu1_misses.jpg`, tuy bắt được thêm xe cận cảnh ở `r015.jpg` và xe tải ở `r011.jpg`, lớp `person` lại giảm nhẹ (`52.9` xuống `50.1`).
- **Quyết định:** Tỉ lệ ảnh mô phỏng `200` so với `30` ảnh thật vẫn quá áp đảo (gần 87% tập train), cần giảm `synth.count` xuống `100` ở `thu2`.

### Lượt 2 (`thu2`): Giảm số lượng ảnh synthetic từ 200 xuống 100 (`30+100+0`, `iterations=400`, `imgsz=480`, `freeze=10`)
- **Giả thuyết & Thay đổi:** Giữ nguyên mọi tham số của `thu1`, chỉ giảm `synth.count` từ `200` xuống `100` nhằm giảm sự lấn át của phân bố mô phỏng lên 30 ảnh thật.
- **Kết quả & Soát ảnh:** **AP50 thật = 61.6** (`car` **70.7**, `person` **52.5**, Recall `55.6`, Precision `84.3`, `AP50 synth` `99.8`). Cả hai lớp đều tăng so với `thu1` và Precision nhảy từ `75.3` lên `84.3`. Soi `results/thu2_misses.jpg` thấy model bắt được cả hai người đi bộ sang đường ở `r024.jpg` và người đi bộ gần ở `r026.jpg`, nhưng trong `results/thu2_batch.jpg` vẫn còn nhiều ảnh đêm/sương và khung xe buýt (`train-s-03-0009.jpg`, `val-s-02-0004.jpg`).
- **Quyết định:** Giữ `synth.count = 100`, thử tăng trọng số ảnh thật (`real = 3`) ở `thu3` để cân bằng tỉ lệ hai miền.

### Lượt 3 (`thu3`): Tăng trọng số ảnh thật (`real = 3`, `90+100+0`, `iterations=400`, `imgsz=480`, `freeze=10`)
- **Giả thuyết & Thay đổi:** Từ `thu2`, tăng `real` từ `1` lên `3` (90 lượt ảnh thật + 100 ảnh synthetic không lọc) để tỉ lệ ảnh thật đạt gần 1:1.
- **Kết quả & Soát ảnh:** **AP50 thật = 59.4** (`car` **64.2**, `person` **54.5**, Recall `56.3`, Precision `73.8`, `AP50 synth` `100.0`). Dù `person` tăng lên `54.5`, lớp `car` tụt `6.5` điểm và Precision giảm mạnh. Quan sát `results/thu3_batch.jpg` cho thấy 4 ảnh synthetic trong batch đều là ảnh đêm/mưa/sương không có ô tô (`n_car = 0`, chỉ có xe buýt CARLA), khiến việc lặp lại 30 ảnh thật khi chưa có augmentation dễ làm model học thuộc khung hình thật (overfitting) đồng thời bị nhiễu bởi xe buýt chưa gán nhãn.
- **Quyết định:** Không lặp `real = 3` khi chưa có lọc dữ liệu và augmentation; quay lại nền `thu2` (`61.6`) và tiến hành lọc miền synthetic ở `thu4`.

### Lượt 4 (`thu4`): Lọc synthetic ban ngày, không sương và có ô tô (`30+100+0`, `night=0, fog=0, min_car=1`)
- **Giả thuyết & Thay đổi:** Dựa trên `thu2`, chỉ giữ lại ảnh synthetic ban ngày, không sương mù và có ít nhất 1 `car` (`night=0`, `fog=0`, `min_car=1` — chọn 100 từ 116 ảnh thỏa mãn) để loại bỏ toàn bộ ảnh đêm, sương mù và các cảnh chỉ có xe buýt CARLA (`n_car = 0`).
- **Kết quả & Soát ảnh:** **AP50 thật = 60.3** (`car` **69.8**, `person` **50.9**, Recall `54.1`, Precision đạt mức cao nhất **85.9**, `AP50 synth` `97.4`). Độ chính xác (`Precision`) tăng lên `85.9`, nhưng Recall vẫn thấp (`54.1`) và AP50 chưa vượt `thu2` vì chưa có augmentation (mất khả năng đa dạng góc nhìn/ánh sáng). Ngoài ra `results/thu4_batch.jpg` vẫn lọt một số ảnh `min_car=1` có xe bị xe buýt CARLA che gần hết (`train-s-04-0004.jpg`, `train-s-03-0027.jpg`).
- **Quyết định:** Giữ bộ lọc ban ngày của `thu4` và bổ sung augmentation đơn giản riêng ở `thu5` để giải quyết điểm nghẽn Recall và ánh sáng.

### Lượt 5 (`thu5`): Chỉ dùng augmentation ĐƠN GIẢN (`30+100+0`, `night=0, fog=0, min_car=1`, `iterations=400`)
- **Giả thuyết & Thay đổi:** Trên nền dữ liệu `thu4`, chỉ bật các phép augmentation đơn giản bảo toàn ngữ nghĩa đường phố (`fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.3`, `translate=0.1`, `scale=0.3`, không bật phép nâng cao nào) để tăng đa dạng kích thước, hướng xe và ánh sáng nắng–bóng râm.
- **Kết quả & Soát ảnh:** **AP50 thật = 66.5** (`car` **72.0**, `person` **61.0**, Recall `56.3`, Precision `77.6`, `AP50 synth` `99.7`). Điểm AP50 nhảy vọt `+6.2` so với `thu4` (`+8.8` so với `real_only`), riêng `person` tăng mạnh `+10.1` điểm. Soát `results/thu5_batch.jpg` cho thấy ảnh sau lật ngang, đổi màu HSV và thu phóng giữ box rất khít; trong `results/thu5_misses.jpg`, `r011.jpg` bắt thêm được 2 người đi bộ dưới tán cây và `r024.jpg` hết sót người lớn, chủ yếu còn sót vật nhỏ ở xa (`r028.jpg`, `r026.jpg`, `r032.jpg`).
- **Quyết định:** Augmentation đơn giản phát huy hiệu quả rõ rệt; tiếp theo thử bật augmentation nâng cao (`mosaic`, `mixup`) kèm tăng `iterations` lên `800` để hội tụ sâu hơn (`thu6`).

### Lượt 6 (`thu6`): Augmentation nâng cao online (`mosaic=0.8`, `mixup=0.1`, `iterations=800`, `30+100+0`)
- **Giả thuyết & Thay đổi:** Từ `thu5`, bật `mosaic=0.8` và `mixup=0.1` cùng tăng `iterations` từ `400` lên `800` (48 epoch) để tạo thêm nhiều bối cảnh ghép nhỏ và đủ epoch chạy mosaic trước `close_mosaic`.
- **Kết quả & Soát ảnh:** **AP50 thật = 64.2** (`car` **68.7**, `person` **59.7**, Recall tăng vọt lên **65.2**, Precision `76.5`, `AP50 synth` `100.0`). Recall tăng `+8.9` (bắt thêm nhiều xe và người ở `r011.jpg`, `r032.jpg` trên `results/thu6_misses.jpg`), nhưng AP50 chung giảm nhẹ vì `mixup` làm mờ biên vật thể nhỏ trên ảnh thật, trong khi `30` ảnh thật vs `100` ảnh synthetic lặp tới `800` bước làm model hơi quá khớp về miền mô phỏng (`AP50 synth = 100.0`).
- **Quyết định:** Bỏ `mixup`, giảm `mosaic` xuống `0.6`, tăng `real = 3` để cân bằng trọng số thật, dùng `experiments/synth_exclude.txt` loại 19 ảnh synthetic có xe buýt/box lỗi, và thử bộ `offline` nâng cao ở `thu7`.

### Lượt 7 (`thu7`): Lọc `synth_exclude.txt` + `offline` FDA & Copy-Paste (`90+80+80`, `iterations=800`, `imgsz=480`)
- **Giả thuyết & Thay đổi:** Lọc 19 khung synthetic bị xe buýt CARLA chắn hoặc box dẹt/nắp capo vào `experiments/synth_exclude.txt` (còn 97 ảnh ban ngày sạch, lấy `count=80`), tăng `real=3` (90 lượt ảnh thật), giữ `mosaic=0.6` (bỏ `mixup`) và thêm `offline` (`copies=1`, `apply_to="synth"`, `style="fda"`, `paste_car=3`, `paste_person=2`) để vừa chuyển phổ màu từ `real_train`, vừa tăng mật độ vật nhỏ quanh đường chân trời.
- **Kết quả & Soát ảnh:** **AP50 thật = 63.2** (`car` **69.4**, `person` **57.0**, Recall `60.0`, Precision `74.3`, `AP50 synth` `99.8`). Soát kỹ `results/thu7_augmented.jpg` và `results/thu7_batch.jpg` phát hiện ngay nguyên nhân khiến Precision giảm: `fda(beta=0.01)` gây ra các **quầng loang màu cầu vồng** xanh/vàng rất gắt khi chuyển tần số thấp từ ảnh nắng gắt sang ảnh synthetic xám (`m072_c1.jpg`, `train-s-04-0024_c1.jpg`), làm nhiễu đặc trưng màu của mặt đường và xe. Ngược lại, các vật thể dán từ `paste_car`/`paste_person` có tỉ lệ và box chính xác.
- **Quyết định:** Giữ `synth_exclude.txt` và `paste_car`/`paste_person`, thay `style="fda"` bằng `style="hist"` (histogram matching) ở `thu8` để loại bỏ hiện tượng loang màu FFT.

### Lượt 8 (`thu8`): Đổi phong cách sang Histogram Matching (`style="hist"`, `90+80+80`, `imgsz=480`, `freeze=10`)
- **Giả thuyết & Thay đổi:** Giữ nguyên mọi thành phần của `thu7`, chỉ thay `offline.style` từ `"fda"` sang `"hist"`.
- **Kết quả & Soát ảnh:** **AP50 thật = 65.2** (`car` **70.8**, `person` **59.6**, Recall `63.0`, Precision `75.9`, `AP50 synth` `99.9`), tăng `+2.0` điểm so với `thu7`. Soát `results/thu8_augmented.jpg` và `results/thu8_batch.jpg` xác nhận quầng cầu vồng đã biến mất hoàn toàn; ảnh ban ngày khô đạt độ tương phản nắng–bóng râm rất gần ảnh đường thật (`real_train`). Tuy nhiên, trên `results/thu8_misses.jpg`, phần lớn vật bị bỏ sót ở `r028.jpg`, `r020.jpg`, `r015.jpg`, `r026.jpg` vẫn là xe và người kích thước nhỏ ở xa (do độ phân giải train/suy luận `imgsz=480` kết hợp thu nhỏ trong `mosaic`).
- **Quyết định:** Giữ toàn bộ pipeline dữ liệu và augmentation của `thu8`, tăng `imgsz` từ `480` lên `640` ở `thu9`.

### Lượt 9 (`thu9`): Tăng kích thước ảnh lên `imgsz = 640` (`90+80+80`, `iterations=800`, `imgsz=640`, `freeze=10`)
- **Giả thuyết & Thay đổi:** Giữ nguyên cấu hình `thu8`, chỉ tăng `imgsz` từ `480` lên `640` để tăng mật độ điểm ảnh cho các xe/người ở xa và các ô ghép trong `mosaic`.
- **Kết quả & Soát ảnh:** **AP50 thật = 76.0** (`car` **78.3**, `person` **73.7**, Recall **71.9**, Precision **81.5**, `AP50 synth` `99.8`). Kết quả nhảy vọt **`+10.8` điểm** so với `thu8` và vượt **`+18.3` điểm** so với `real_only`. Trong `results/thu9_misses.jpg`, `r011.jpg` đã thoát khỏi danh sách 6 ảnh sót nhiều nhất và số lượng box đúng màu xanh lá ở `r020.jpg`, `r019.jpg`, `r032.jpg` tăng rõ rệt; `results/thu9_batch.jpg` và `results/thu9_augmented.jpg` đều có box khớp chuẩn.
- **Quyết định:** Kiểm tra tiếp xem mở khóa một phần backbone (`freeze` nhỏ hơn) hoặc lọc chặt bỏ cả ảnh mưa nhẹ (`rain=0`) có cải thiện thêm được nữa không (`thu10`, `thu11`), đồng thời kiểm chứng độ ổn định theo seed (`thu9_s1`).

### Lượt 10–11 (`thu10`, `thu11`) và kiểm chứng seed (`thu9_s1`)
- **`thu10` (mở khóa nửa sau backbone: `freeze=5` trên nền `thu9`):** Ban đầu thử `freeze=0` gặp lỗi CUDA `illegal memory access` ở epoch 17 nên hạ về `freeze=5` (giữ 5 tầng đầu, train tầng 5–10 và head). Kết quả đạt **AP50 thật = 72.7** (`car` `75.2`, `person` `70.2`, Recall `67.4`, Precision `82.0`) — giảm `3.3` điểm so với `thu9` (`76.0`) vì với chỉ 30 ảnh thật gốc, việc fine-tune sâu vào backbone dễ làm suy giảm đặc trưng tổng quát đã học từ COCO. Do đó giữ `freeze=10`.
- **`thu11` (lọc thêm `rain=0` còn 47 ảnh synthetic khô ráo: `90+47+47`, `imgsz=640`, `freeze=10`):** Dù ảnh `results/thu11_augmented.jpg` rất đồng nhất về màu nắng, AP50 thật lại giảm xuống **70.8** (`car` `75.6`, `person` giảm còn `65.9`). Nguyên nhân là các ảnh `rain=1` ban ngày (`train-s-04-*`) dù có nền xám nhưng lại cung cấp 33 khung cảnh ánh sáng râm/nhiều mây đa dạng cho lớp `person`, giúp tổng quát hóa sang các ảnh trời râm trong `test_real` (`r024.jpg`, `r025.jpg`, `r026.jpg`, `r028.jpg`).
- **`thu9_s1` (chạy lại cấu hình `thu9` với `--seed 1`):** Đạt **AP50 thật = 72.0** (`car` `77.1`, `person` `66.9`, Recall `66.7`, Precision `80.4`, `AP50 synth` `99.9`). Kiểm tra `results/thu9_s1_misses.jpg` cho thấy mô hình vẫn phát hiện tốt các vật nhỏ và vừa ổn định, cải thiện `+14.3` điểm so với `real_only` ngay cả khi đổi toàn bộ tập lấy mẫu synthetic và thứ tự augmentation.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.7 | 62.5 | 52.9 | 57.8 | 72.9 | 89.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.7 | 39.2 | 30.2 | 31.1 | 82.4 | 97.4 |
| thu9 | 90+80+80 | 800 | 640 | 10 | 76.0 | 78.3 | 73.7 | 71.9 | 81.5 | 99.8 |
| thu10 | 90+80+80 | 800 | 640 | 5 | 72.7 | 75.2 | 70.2 | 67.4 | 82.0 | 99.7 |
| thu9_s1 | 90+80+80 | 800 | 640 | 10 | 72.0 | 77.1 | 66.9 | 66.7 | 80.4 | 99.9 |
| thu11 | 90+47+47 | 800 | 640 | 10 | 70.8 | 75.6 | 65.9 | 68.9 | 78.2 | 99.7 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 66.5 | 72.0 | 61.0 | 56.3 | 77.6 | 99.7 |
| thu8 | 90+80+80 | 800 | 480 | 10 | 65.2 | 70.8 | 59.6 | 63.0 | 75.9 | 99.9 |
| thu6 | 30+100+0 | 800 | 480 | 10 | 64.2 | 68.7 | 59.7 | 65.2 | 76.5 | 100.0 |
| thu7 | 90+80+80 | 800 | 480 | 10 | 63.2 | 69.4 | 57.0 | 60.0 | 74.3 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 61.6 | 70.7 | 52.5 | 55.6 | 84.3 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 60.3 | 69.8 | 50.9 | 54.1 | 85.9 | 97.4 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 59.5 | 68.9 | 50.1 | 54.1 | 75.3 | 99.8 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 59.4 | 64.2 | 54.5 | 56.3 | 73.8 | 100.0 |

- **Cấu hình đã chọn:** **`thu9`** ([experiments/thu9.json](experiments/thu9.json)) — kết hợp lặp ảnh thật `real=3` (`90` ảnh), `80` ảnh synthetic ban ngày sạch không sương (`night=0`, `fog=0`, `min_car=1`, loại 19 ảnh xe buýt qua `experiments/synth_exclude.txt`), `80` bản sao offline dùng `style="hist"` + `paste_car=3` + `paste_person=2`, augmentation online (`fliplr=0.5`, `hsv_*`, `translate=0.1`, `scale=0.3`, `mosaic=0.6`), `iterations=800`, `imgsz=640`, `freeze=10`.
- **Chênh lệch AP50 so với baseline `real_only` (`57.7`):**
  - **AP50 tổng trên ảnh thật:** tăng **`+18.3` điểm** (từ `57.7` lên **`76.0`**; ngay cả khi đổi sang `seed=1` ở `thu9_s1` vẫn đạt `72.0`, tăng `+14.3` điểm, trung bình hai seed đạt `74.0` = `+16.3` điểm).
  - **AP50 `car`:** tăng **`+15.8` điểm** (từ `62.5` lên **`78.3`**).
  - **AP50 `person`:** tăng **`+20.8` điểm** (từ `52.9` lên **`73.7`**).
  - **Recall / Precision:** tăng từ `57.8 / 72.9` lên **`71.9 / 81.5`**.

**Giới hạn của bằng chứng và rủi ro khi chọn cấu hình trên cùng 24 ảnh thật:**
1. Tập kiểm tra `test_real` chỉ gồm **24 ảnh** (104 `car`, 31 `person`), kích thước mẫu nhỏ nên kết quả AP50 chịu dao động đáng kể theo cách lấy mẫu synthetic và ngẫu nhiên huấn luyện (như chính mức chênh `4.0` điểm giữa `thu9` `76.0` và `thu9_s1` `72.0` dù dùng chung cấu hình).
2. Việc thử nghiệm tuần tự 12 lượt và chọn cấu hình tốt nhất dựa trên cùng một tập `test_real` duy nhất tiềm ẩn **rò rỉ thông tin chọn mẫu / thiên lệch thử nghiệm nhiều lần (multiple-testing & test-set selection bias)**: cấu hình thắng trên 24 ảnh này có thể hưởng lợi một phần từ phân bố riêng của `test_real`, nên điểm số thực tế trên tập chấm riêng của Coach hoặc trong điều kiện thực tế (ví dụ trời tối, mưa dày hoặc mật độ người rất cao) có thể thay đổi so với con số `76.0` ghi nhận ở đây.
