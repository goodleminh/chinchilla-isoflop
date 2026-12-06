# Giai đoạn 01: Khảo sát sơ bộ và đánh giá hiệu năng (Pilot Study & Benchmark)

Tài liệu này mô tả mục đích, cấu trúc tệp và kết quả thực nghiệm của giai đoạn khảo sát đầu tiên (`01_pilot`) thuộc đề tài tái lập thực nghiệm phương pháp **IsoFLOP Profiles** dựa trên bài báo *Training Compute-Optimal Large Language Models* (Hoffmann et al., 2022) ở quy mô tài nguyên giới hạn (1 GPU NVIDIA Tesla T4).

---

## 1. Mục đích của giai đoạn 01

Trước khi huấn luyện hàng loạt mô hình ngôn ngữ để khảo sát mối quan hệ đánh đổi giữa số lượng tham số mô hình ($N$) và số lượng token huấn luyện ($D$) dưới cùng ngân sách tính toán ($C$), giai đoạn `01_pilot` được thực hiện nhằm thu thập thông số thực tế trên hệ thống đích:

1. Xác định số lượng token thực tế của tập dữ liệu tiếng Anh `WikiText-103` sau khi huấn luyện bộ tách từ Byte-Level BPE, làm cơ sở giới hạn trần dữ liệu cho chế độ huấn luyện một vòng lặp (*Single-Epoch*).
2. Đếm tổng tham số thực tế $N_{\text{total}}$ (bao gồm ma trận nhúng từ vựng với cơ chế chia sẻ trọng số đầu vào/đầu ra — *Weight Tying*) và tỷ trọng tham số nhúng (`% Embedding`) ở quy mô mô hình nhỏ.
3. Kiểm chứng cơ chế lưu và khôi phục đầy đủ trạng thái huấn luyện nhằm hỗ trợ tiếp tục quá trình chạy khi môi trường Google Colab ngắt kết nối.
4. Đo thông lượng xử lý ổn định (`tokens/sec`), mức tiêu thụ bộ nhớ (`VRAM`) và thời gian đánh giá tập `Validation` thực tế trên GPU Tesla T4.
5. Chạy thử một đường cong IsoFLOP quy mô nhỏ (*Micro-IsoFLOP Scout*) để quan sát sơ bộ xu hướng hàm mất mát trước khi thiết kế lưới thực nghiệm chính.

---

## 2. Cấu trúc thư mục và giải thích tệp

```text
01_pilot/
├── README_01.md                        # Tài liệu thuyết minh giai đoạn khảo sát 01
├── 01_pilot_benchmark.ipynb            # Notebook mã nguồn và nhật ký kết quả chạy thực tế trên Colab T4
└── pilot_probe/
    ├── bpe_wikitext103_v8192.json      # Bộ tách từ BPE (vocabulary size: 8,192) huấn luyện trên tập Train
    ├── bpe_wikitext103_v16384.json     # Bộ tách từ BPE (vocabulary size: 16,384) dùng để đối chứng
    ├── pilot_probe_report.json         # Tệp JSON lưu toàn bộ số liệu đo đạc thực nghiệm
    └── pilot_probe_charts.png          # Biểu đồ chẩn đoán tổng hợp kết quả giai đoạn 01
```

- **`01_pilot_benchmark.ipynb`**: Chứa toàn bộ quy trình từ tải dữ liệu `Salesforce/wikitext` (`wikitext-103-raw-v1`), huấn luyện BPE, định nghĩa kiến trúc Decoder-only Transformer (Pre-LayerNorm, RoPE, GELU, `FP16` Mixed Precision và `SDPA`), kiểm thử phục hồi checkpoint đến đo tốc độ và chạy khảo sát sơ bộ.
- **`pilot_probe_report.json`**: Ghi nhận tự động mọi thông số phần cứng, thống kê tập dữ liệu, bảng kiểm toán tham số của 8 quy mô mô hình, kết quả kiểm thử khôi phục trạng thái và số liệu từng lượt chạy khảo sát.
- **`bpe_wikitext103_v8192.json` & `bpe_wikitext103_v16384.json`**: Hai bộ từ điển Byte-Level BPE được huấn luyện độc lập chỉ trên phân vùng `Train` (không tiếp xúc với `Validation` và `Test` để tránh rò rỉ dữ liệu).

---

## 3. Kết quả khảo sát dữ liệu, kiến trúc và phần cứng

### 3.1. Môi trường thực thi và kiểm thử phục hồi trạng thái
- **Phần cứng**: GPU NVIDIA Tesla T4 (`14.56 GB VRAM`, Compute Capability `7.5`), PyTorch `2.14.1+cu130`, chế độ tính toán hỗn hợp `float16` kết hợp `GradScaler`.
- **Kiểm thử khôi phục 6 trạng thái (`Full-State Resume Test`)**: Đóng gói trọng số mô hình, trạng thái `AdamW`, `GradScaler`, lịch `CosineAnnealing`, bước hiện tại kèm vị trí con trỏ dữ liệu và trạng thái ngẫu nhiên (`RNG`). Đối chiếu giữa lượt chạy liền mạch 16 bước và lượt chạy ngắt ở bước 8 rồi tải lại từ Google Drive ghi nhận độ lệch mất mát tuyệt đối bằng **`0.0`** trên kịch bản thử nghiệm (thời gian lưu tệp `60.11 MB` đạt `0.20 giây`).

### 3.2. Đối chiếu bộ tách từ BPE trên `WikiText-103`
Tập dữ liệu gốc gồm `29,444` bài viết huấn luyện (`101,425,671` từ), `60` bài kiểm định (`213,886` từ) và `62` bài kiểm tra (`241,211` từ). Sau khi mã hóa bằng BPE và chèn ký hiệu kết thúc bài `<|eos|>`:

| Kích thước từ điển (`Vocab`) | Số token tập `Train` (Trần 1-Epoch) | Số token tập `Validation` | Số token tập `Test` | Tỷ lệ `Tokens / Word` |
| :--- | ---: | ---: | ---: | ---: |
| **`8,192` (Lựa chọn chính)** | **`135,029,481`** | **`281,968`** | **`322,394`** | `1.3313` |
| `16,384` (Đối chứng) | `122,402,286` | `255,900` | `292,732` | `1.2068` |

**Nhận xét lựa chọn**: Bộ từ điển `Vocab = 8,192` được chọn cho các giai đoạn tiếp theo vì cung cấp trần dữ liệu một vòng lặp lớn hơn (`135.03M` tokens) đồng thời giảm một nửa kích thước bảng nhúng từ vựng, hạn chế hiện tượng phình tham số nhúng ở các mô hình nhỏ.

### 3.3. Kiểm toán tham số và tốc độ huấn luyện ổn định trên Tesla T4 (`Vocab = 8,192`)
Đo ở chiều dài ngữ cảnh `seq_len = 256`, kích thước mẻ `16,384 tokens/step` (sau 20 bước làm nóng GPU):

| Mã cấu hình | Số tầng ($L$) | Chiều ẩn ($d_{\text{model}}$) | Tổng tham số ($N_{\text{total}}$) | Tỷ trọng Embedding | Tỷ số $\text{FLOPs}_{\text{layer}} / 6N$ | Tốc độ ổn định (`tokens/s`) | Đỉnh VRAM (`MB`) | Thời gian chấm Val (`s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_0.6M` | 2 | 64 | `623,232` | `84.12%` | `1.109x` | `590,997` | `1,648` | `0.193` |
| `S2_1.0M` | 2 | 96 | `1,008,576` | `77.97%` | `1.100x` | `547,245` | `1,697` | `0.204` |
| `S3_1.4M` | 2 | 128 | `1,443,072` | `72.66%` | `1.092x` | `514,984` | `1,745` | `0.221` |
| `S4_2.9M` | 3 | 192 | `2,902,656` | `54.19%` | `1.103x` | `332,115` | `1,971` | `0.324` |
| `S5_5.2M` | 4 | 256 | `5,247,488` | `39.96%` | `1.101x` | `230,644` | `2,290` | `0.459` |
| `S6_10.0M` | 6 | 320 | `10,002,560` | `26.21%` | `1.099x` | `130,169` | `2,923` | `0.762` |
| `S7_19.8M` | 8 | 448 | `22,952,832` | `15.99%` | `1.080x` | `69,783` | `4,155` | `1.424` |
| `S8_38.1M` | 9 | 576 | `40,572,288` | `11.63%` | `1.066x` | `41,849` | `3,167` | `2.415` |

*Ghi chú*: Đại lượng $C_{\text{proxy}} = 6 \cdot N_{\text{total}} \cdot D$ được dùng làm thước đo ước lượng chi phí tính toán thống nhất (*Compute Proxy*); cột $\text{FLOPs}_{\text{layer}} / 6N$ cho thấy công thức phép tính từng tầng (gồm cả Attention theo chiều dài chuỗi) cao hơn xấp xỉ $6.6\% - 10.9\%$ một cách ổn định trên toàn dải mô hình.

---

## 4. Phân tích biểu đồ chẩn đoán (`pilot_probe_charts.png`)

![Biểu đồ chẩn đoán giai đoạn 01 trên Google Colab Tesla T4](./pilot_probe/pilot_probe_charts.png)

Hình ảnh trên tổng hợp ba kết quả khảo sát cốt lõi của giai đoạn 01:

1. **Khung (1) — Benchmark Tesla T4 & tỷ trọng Embedding**:
   - Đường liền nét màu xanh thể hiện tốc độ xử lý thực tế giảm dần từ `~591K tokens/giây` ở mô hình nhỏ nhất xuống `~42K tokens/giây` khi quy mô tham số tăng lên hơn `40M`.
   - Đường đứt nét màu cam chỉ ra đặc thù đáng lưu ý của mô hình ngôn ngữ quy mô nhỏ: ở dưới `1.5M` tham số, riêng bảng nhúng từ vựng đã chiếm từ **`72.7%` đến `84.1%` tổng tham số**, khiến phần lõi xử lý ngữ cảnh của các tầng Transformer thực tế khá nhỏ.

2. **Khung (2) — Khảo sát đường cong `Micro-IsoFLOP Scout` tại $C_{\text{proxy}} = 8.82 \times 10^{13}$**:
   - Sáu mô hình từ `S1_0.6M` đến `S7_19.8M` được huấn luyện với cùng ngân sách xấp xỉ $8.82 \times 10^{13}$ (`batch = 4,096 tokens/step`, lịch giảm tốc độ học Cosine khớp theo tổng số bước của từng mô hình).
   - Các kết quả quan sát được cho thấy `Validation Cross-Entropy Loss` tăng dần theo quy mô mô hình trong phạm vi khảo sát: từ **`5.1462` nats** (`PPL = 171.78` tại `S1_0.6M`, học `23.58M` tokens, tương đương `37.8 tokens/param`) lên **`6.7493` nats** (`PPL = 853.47` tại `S7_19.8M`, chỉ học `0.64M` tokens, tương đương `0.028 tokens/param`). Điều này phù hợp với khả năng các mô hình lớn hơn đang thiếu dữ liệu huấn luyện dưới ngân sách tính toán cố định.
   - Đường Parabol bậc hai khớp sơ bộ gợi ý đỉnh cực tiểu ở quanh mức `~0.28M` tham số; tuy nhiên, cần lưu ý đây chỉ là **ước lượng ngoại suy nằm ngoài phạm vi mô hình đã thử, chưa được kiểm chứng bằng thực nghiệm trực tiếp**.
   - **Định hướng cho giai đoạn tiếp theo**: Để có cơ sở quan sát rõ hơn vùng cực tiểu của đường cong IsoFLOP, giai đoạn kế tiếp cần kết hợp **(a) nâng mức ngân sách khảo sát lên cao hơn** và **(b) bổ sung các cấu hình nhỏ hơn `0.6M` tham số ở đầu trái**, đồng thời dịch chuyển dải mô hình theo từng mức ngân sách để không vượt quá trần một vòng lặp `135.03M` tokens.

3. **Khung (3) — Mức chiếm dụng VRAM thực tế**:
   - Cả 8 cấu hình tiêu thụ đỉnh từ **`1.65 GB – 4.16 GB` VRAM**, cho thấy các cấu hình đã benchmark sử dụng VRAM thấp hơn đáng kể so với ngưỡng an toàn đặt ra (`13.1 GB`) trên GPU Tesla T4.

---

## 5. Hướng dẫn chạy lại (Reproduction)

1. Tải tệp `01_pilot_benchmark.ipynb` lên môi trường Google Colab.
2. Chọn `Runtime` -> `Change runtime type` -> `T4 GPU`.
3. Chạy tuần tự toàn bộ các ô lệnh (`Runtime` -> `Run all`). Notebook sẽ tự động tải `WikiText-103`, huấn luyện bộ tách từ, kiểm thử lưu/phục hồi trạng thái và xuất lại tệp báo cáo cùng biểu đồ vào thư mục làm việc.
