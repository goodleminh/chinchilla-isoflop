# Giai đoạn 02: Hiệu chuẩn tham số và khảo sát đường cong IsoFLOP (Hyperparameter Calibration & Valley Verification)

Tài liệu này trình bày mục tiêu, cấu trúc tệp và kết quả thực nghiệm của giai đoạn khảo sát thứ hai (`02_verify`), tiếp nối trực tiếp từ các phát hiện ở `01_pilot`. Giai đoạn này tập trung kiểm tra độ nhạy của các tham số huấn luyện và khảo sát sự xuất hiện của vùng cực tiểu trên đường cong **IsoFLOP** ở hai mức ngân sách tính toán khác nhau trên tập dữ liệu `WikiText-103`.

---

## 1. Mục đích của giai đoạn 02

Ở giai đoạn `01_pilot`, phép thử sơ bộ tại mức ngân sách thấp ($C_{\text{proxy}} = 8.82 \times 10^{13}$) với mô hình nhỏ nhất `0.62M` tham số mới quan sát thấy nhánh tăng của hàm mất mát khi mô hình lớn dần, chưa ghi nhận được nhánh bên trái nơi mô hình bị giới hạn dung lượng biểu diễn. Do đó, giai đoạn `02_verify` được thiết kế để giải quyết bốn mục tiêu:

1. Tái sử dụng bộ tách từ Byte-Level BPE (`vocabulary size: 8,192`) đã chọn ở giai đoạn 01 để đóng băng bộ dữ liệu nhị phân dùng chung (`135,029,481` tokens tập `Train`, `281,968` tokens tập `Validation`, `322,394` tokens tập `Test`).
2. Mở rộng họ mô hình lên 11 quy mô kiến trúc (`M01_0.20M` đến `M11_23.0M`), trong đó bổ sung ba cấu hình dưới `0.6M` tham số (`0.20M`, `0.27M`, `0.45M`) nhằm kiểm tra giới hạn dung lượng ở phía mô hình rất nhỏ.
3. Đánh giá ảnh hưởng của hệ số tốc độ học đỉnh (*Peak Learning Rate Multiplier*) và kích thước mẻ (*Batch Size*) lên kết quả hội tụ để lựa chọn thiết lập đồng nhất cho giai đoạn thực nghiệm chính.
4. Thực hiện khảo sát trên hai mức ngân sách tính toán ($C_{v1} = 1.60 \times 10^{14}$ và $C_{v2} = 3.60 \times 10^{14}$) để kiểm tra xem đường cong `Validation Loss` theo quy mô tham số có tạo vùng cực tiểu bên trong dải khảo sát hay không, đồng thời quan sát xu hướng dịch chuyển của cấu hình đạt mất mát thấp nhất khi tăng ngân sách.

---

## 2. Cấu trúc thư mục và giải thích tệp

```text
02_verify/
├── README_02.md                        # Tài liệu thuyết minh kết quả giai đoạn 02
├── 02_valley_verification.ipynb        # Notebook mã nguồn và nhật ký thực thi trên Google Colab T4
└── results/
    ├── 02_verification_charts.png      # Biểu đồ 4 khung tổng hợp kết quả hiệu chuẩn và đường cong IsoFLOP
    ├── 02_verification_report.json     # Báo cáo JSON lưu chi tiết cấu hình, quỹ đạo học và phân tích Parabol
    ├── 02_verification_table.csv       # Bảng dữ liệu phẳng tổng hợp toàn bộ 25 lượt huấn luyện
    ├── checkpoint_runs.json            # Tệp lưu trạng thái tiến độ từng lượt chạy phục vụ khôi phục tự động
    └── dataset_meta_v8192.json         # Thông tin kiểm tra mã băm SHA-256 và số lượng token của bộ dữ liệu
```

*Ghi chú về dữ liệu nhị phân*: Các tệp mã hóa nhị phân dung lượng lớn (`train.bin` khoảng `270 MB`) được lưu tách biệt trên Google Drive và thư mục dữ liệu cục bộ ngoài kho mã nguồn nhằm tuân thủ giới hạn dung lượng tệp của GitHub; quá trình tạo lại dữ liệu được thực hiện tự động thông qua `02_valley_verification.ipynb` và được đối chiếu bằng mã băm trong `dataset_meta_v8192.json` (`a6c55cdd7c8b5cb9`).

---

## 3. Kết quả thực nghiệm giai đoạn 02

### 3.1. Khảo sát độ nhạy tốc độ học và kích thước mẻ (tại $C_{\text{proxy}} = 1.60 \times 10^{14}$)

- **Hệ số tốc độ học đỉnh (`lr_sensitivity`, cố định `batch = 8,192 tokens/step`)**:
  Thử nghiệm ba mức nhân `0.6x`, `1.0x` và `1.5x` so với hàm tốc độ học cơ sở trên hai đại diện quy mô khác nhau (`M04_0.62M` và `M08_2.90M`). Kết quả cho thấy mức `1.5x` cho `Validation Loss` thấp nhất trên cả hai quy mô: giảm từ `5.0635` xuống **`4.8807` nats** ở `M04_0.62M` và giảm từ `5.5053` xuống **`5.1656` nats** ở `M08_2.90M`.

- **Kích thước mẻ (`batch_sensitivity`, cố định hệ số tốc độ học `1.5x`)**:
  Đối chiếu ba mức `4,096`, `8,192` và `16,384 tokens/step` tại cùng tổng lượng token huấn luyện:

| Mô hình | Lượng token ($D$) | `Batch = 4,096` (Loss / Steps) | `Batch = 8,192` (Loss / Steps) | `Batch = 16,384` (Loss / Steps) |
| :--- | ---: | ---: | ---: | ---: |
| `M06_1.44M` | `~18.48M` | `4.8625` (`4,511` bước) | `4.8792` (`2,256` bước) | `4.9997` (`1,128` bước) |
| `M09_5.25M` | `~5.08M` | `5.5599` (`1,241` bước) | `5.6350` (`620` bước) | `5.9079` (`310` bước) |

**Nhận xét kỹ thuật**: Khi tăng kích thước mẻ lên `16,384 tokens/step` dưới cùng lượng token cố định, số bước cập nhật trọng số giảm đi một nửa làm `Validation Loss` tăng đáng kể (tăng `+0.1205` nats ở `M06` và `+0.2729` nats ở `M09` so với mẻ `8,192`). Ngược lại, `Batch = 8,192` duy trì kết quả khá sát với `4,096` nhưng có tốc độ xử lý trên GPU T4 cao hơn rõ rệt. Đây là cơ sở thực nghiệm để khóa cố định một mức `batch_tokens = 8,192` thống nhất cho toàn bộ các cấu hình ở giai đoạn sau.

### 3.2. Kết quả khảo sát hai đường cong IsoFLOP ($C_{v1}$ và $C_{v2}$)

Toàn bộ các lượt chạy đều nằm trong chế độ dưới một vòng lặp dữ liệu (`epoch_fraction` từ `0.0376` đến `0.9896`):

#### a) Mức ngân sách $C_{v1} = 1.60 \times 10^{14}$ (7 cấu hình)

| Cấu hình | Tổng tham số ($N_{\text{total}}$) | Tham số ngoài nhúng ($N_{\text{non-embed}}$) | Tỷ trọng Embedding | Lượng token ($D$) | Tỷ lệ $D / N_{\text{total}}$ | `Val Loss` (`nats`) | `Val PPL` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M01_0.20M` | `203,664` | `7,056` | `96.54%` | `130,940,928` | `642.93` | `5.3438` | `209.30` |
| `M02_0.27M` | `274,624` | `12,480` | `95.46%` | `97,107,968` | `353.60` | `5.2061` | `182.38` |
| `M03_0.45M` | `448,992` | `55,776` | `87.58%` | `59,392,000` | `132.28` | `4.9620` | `142.89` |
| **`M04_0.62M`** | **`623,232`** | **`98,944`** | **`84.12%`** | **`42,795,008`** | **`68.67`** | **`4.9108`** | **`135.74`** |
| `M05_1.01M` | `1,008,576` | `222,144` | `77.97%` | `26,443,776` | `26.22` | `4.9351` | `139.09` |
| `M07_2.23M` | `2,234,560` | `923,840` | `58.66%` | `11,927,552` | `5.34` | `5.2455` | `189.71` |
| `M09_5.25M` | `5,247,488` | `3,150,336` | `39.96%` | `5,079,040` | `0.97` | `5.6350` | `280.06` |

#### b) Mức ngân sách $C_{v2} = 3.60 \times 10^{14}$ (6 cấu hình — gấp $2.25\times$ so với $C_{v1}$)

| Cấu hình | Tổng tham số ($N_{\text{total}}$) | Tham số ngoài nhúng ($N_{\text{non-embed}}$) | Tỷ trọng Embedding | Lượng token ($D$) | Tỷ lệ $D / N_{\text{total}}$ | `Val Loss` (`nats`) | `Val PPL` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M03_0.45M` | `448,992` | `55,776` | `87.58%` | `133,627,904` | `297.62` | `4.8295` | `125.15` |
| `M04_0.62M` | `623,232` | `98,944` | `84.12%` | `96,272,384` | `154.47` | `4.7014` | `110.10` |
| `M05_1.01M` | `1,008,576` | `222,144` | `77.97%` | `59,490,304` | `58.98` | `4.6236` | `101.86` |
| **`M06_1.44M`** | **`1,443,072`** | **`394,496`** | **`72.66%`** | **`41,582,592`** | **`28.82`** | **`4.6159`** | **`101.08`** |
| `M08_2.90M` | `2,902,656` | `1,329,792` | `54.19%` | `20,676,608` | `7.12` | `4.8064` | `122.29` |
| `M10_10.0M` | `10,002,560` | `7,381,120` | `26.21%` | `5,996,544` | `0.60` | `5.5264` | `251.23` |

---

## 4. Phân tích biểu đồ chẩn đoán (`02_verification_charts.png`)

![Biểu đồ kết quả hiệu chuẩn siêu tham số và khảo sát đường cong IsoFLOP giai đoạn 02](./results/02_verification_charts.png)

Bốn khung biểu đồ trên phản ánh trực quan các kết quả thu được trong giai đoạn 02:

1. **Khung (1) — Độ nhạy tốc độ học (`Peak LR Multiplier`)**:
   - Cả hai đường biểu diễn của `M04_0.62M` và `M08_2.90M` đều có xu hướng giảm `Validation Loss` nhất quán khi tăng hệ số nhân từ `0.6` lên `1.5`, cho thấy mức nhân `1.5` cải thiện tốc độ hội tụ ở cả hai quy mô mà chưa gây mất ổn định số học.

2. **Khung (2) — Độ nhạy kích thước mẻ (`Batch Tokens / Step`)**:
   - Độ dốc giữa `4,096` và `8,192` tương đối thoải, nhưng dốc lên khá rõ khi chuyển sang `16,384` (đặc biệt trên mô hình `M09_5.25M` khi tổng số bước chỉ còn `310`). Do đó, trong thực nghiệm chính cần giữ đồng nhất một kích thước mẻ (`8,192 tokens/step`) cho mọi cấu hình thay vì thay đổi linh hoạt kích thước mẻ theo quy mô mô hình.

3. **Khung (3) — Hai đường cong IsoFLOP thực nghiệm ($C_{v1}$ và $C_{v2}$)**:
   - Khác với đường đơn điệu ở giai đoạn 01, cả hai đường cong tại $C_{v1} = 1.60 \times 10^{14}$ và $C_{v2} = 3.60 \times 10^{14}$ đều thể hiện dạng thung lũng chữ U với điểm thấp nhất nằm bên trong khoảng khảo sát:
     - Ở phía bên trái điểm cực tiểu, các mô hình quá nhỏ (`M01_0.20M`, `M02_0.27M` trên $C_{v1}$; `M03_0.45M` trên $C_{v2}$) dù được học lượng token lớn (tới `97M – 133M` tokens) vẫn chịu mức mất mát cao hơn vùng đáy từ `+0.21` đến `+0.43 nats` do hạn chế về số tầng và chiều ẩn (`d_model = 24..48`).
     - Ở phía bên phải điểm cực tiểu, các mô hình lớn (`M07..M09` trên $C_{v1}$; `M08..M10` trên $C_{v2}$) bị giảm mạnh số lượng token được học khiến mất mát tăng cao hơn vùng đáy từ `+0.72` đến `+0.91 nats`.
   - Khi ngân sách tăng gấp $2.25$ lần từ $C_{v1}$ lên $C_{v2}$, cấu hình đạt mất mát thực tế thấp nhất dịch chuyển từ `M04_0.62M` (`0.62M` tham số) sang `M06_1.44M` (`1.44M` tham số); tương ứng, đỉnh ước lượng cục bộ của đường Parabol bậc hai (ký hiệu ngôi sao đỏ) dịch chuyển từ khoảng `0.75M` tham số (`D ≈ 35.4M`) lên khoảng `1.15M` tham số (`D ≈ 52.4M`).
   - Đáng chú ý, tỷ lệ $D / N_{\text{total}}$ tại vùng lân cận cực tiểu trong phạm vi quy mô nhỏ này dao động quanh mức `~29 – 69` (ước lượng theo đỉnh Parabol khoảng `~46 – 47`), cao hơn tỷ lệ `~20 tokens/param` ở quy mô hàng chục tỷ tham số trong bài báo gốc — một hiện tượng phù hợp với thực tế là lớp nhúng từ vựng chiếm tỷ trọng lớn (`72.7% – 84.1%`) trong $N_{\text{total}}$ ở các mô hình quanh ngưỡng một triệu tham số.

4. **Khung (4) — Quỹ đạo hội tụ dọc chu kỳ giảm tốc độ học Cosine trên $C_{v2}$**:
   - Mất mát kiểm định tại các mốc `25%`, `50%`, `75%` và `100%` tiến độ huấn luyện giảm đều đặn tới cuối chu kỳ trên tất cả 6 cấu hình. Đường biểu diễn của `M03_0.45M` (màu xanh dương) hạ thấp ở giai đoạn đầu nhưng sớm chững lại và bị `M05_1.01M` cùng `M06_1.44M` vượt qua ở nửa sau quá trình học, minh họa trực quan sự khác biệt giữa giới hạn dung lượng mô hình và giới hạn lượng dữ liệu.

---

## 5. Kết luận điều chỉnh cho thực nghiệm chính (Giai đoạn 03)

Từ các kết quả kiểm chứng ở giai đoạn 02, thiết kế cho giai đoạn huấn luyện chính thức (`03_isoflop`) được chốt với các điều chỉnh kỹ thuật sau:
1. Cố định đồng nhất `batch_tokens = 8,192` và hệ số tốc độ học `1.5x` xuyên suốt mọi lượt chạy để loại bỏ sai lệch do khác biệt kích thước mẻ giữa mô hình nhỏ và mô hình lớn.
2. Sử dụng ba mức ngân sách tính toán phân tách rõ (ví dụ $C_1 = 1.60 \times 10^{14}$, $C_2 = 3.60 \times 10^{14}$ và mức ngân sách thứ ba cao hơn $C_3 \approx 8.00 \times 10^{14}$) kết hợp cửa sổ quy mô mô hình trượt hợp lý để giữ toàn bộ cấu hình trong giới hạn dưới một vòng lặp (`135.03M` tokens), đồng thời xuất đầy đủ tệp trọng số suy luận `.pt` và đánh giá độc lập trên phân vùng `Held-out Test`.

---

## 6. Hướng dẫn chạy lại (Reproduction)

1. Mở tệp `02_valley_verification.ipynb` trên Google Colab với cấu hình phần cứng `T4 GPU`.
2. Đảm bảo thư mục Google Drive `/content/drive/MyDrive/BAIBAO2_CHINCHILLA/` có sẵn bộ tách từ `bpe_wikitext103_v8192.json` từ giai đoạn 01 (nếu chưa có, notebook sẽ tự động huấn luyện lại trên tập `Train`).
3. Chạy tuần tự toàn bộ các ô lệnh (`Runtime` -> `Run all`). Kết quả JSON, CSV và biểu đồ PNG sẽ được xuất trực tiếp vào thư mục `02_verify/`.
