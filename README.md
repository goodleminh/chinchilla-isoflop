# Khảo sát thực nghiệm quy luật mở rộng tối ưu tính toán theo đường cong IsoFLOP cho mô hình ngôn ngữ tự hồi quy quy mô nhỏ trên một GPU

## Thông tin học phần

| Thông tin | Nội dung |
|---|---|
| Tên học phần | Hệ Thống Thông Minh |
| Lớp học phần | 22N15 |

## Thành viên

| STT | Họ và tên | MSSV | GitHub |
|---:|---|---|---|
| 1 | Lê Minh | 102220285 | [goodleminh](https://github.com/goodleminh) |
| 2 | Nguyễn Bá Nam | 102220286 | [Shiro-148](https://github.com/Shiro-148) |

---

Nhóm triển khai thực nghiệm quy mô nhỏ dựa trên phương pháp *IsoFLOP profiles* trong bài báo *Training Compute-Optimal Large Language Models* (Hoffmann và cộng sự, 2022), sau đó xây dựng web app để xem kết quả và thử suy luận trên các mô hình đã huấn luyện.

> **Phạm vi:** Đây là thực nghiệm tái lập một phần phương pháp trên WikiText-103 và các mô hình nhỏ (khoảng 0,20M–23,0M tham số), không phải bản huấn luyện lại mô hình Chinchilla 70B. Kết quả của nhóm và kết quả trong bài báo gốc được trình bày riêng, không thể so sánh trực tiếp như cùng một thiết lập.

## Mục lục

- [Tổng quan](#tổng-quan)
- [Kết quả chính của nhóm](#kết-quả-chính-của-nhóm)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Chạy web app demo](#chạy-web-app-demo)
- [Chạy lại thực nghiệm](#chạy-lại-thực-nghiệm)
- [Dữ liệu và checkpoint](#dữ-liệu-và-checkpoint)
- [Tài liệu tham khảo](#tài-liệu-tham-khảo)

## Tổng quan

IsoFLOP khảo sát cách phân bổ một ngân sách tính toán cố định giữa kích thước mô hình \(N\) và số token huấn luyện \(D\). Với mỗi ngân sách, nhóm huấn luyện nhiều cấu hình mô hình và tìm vùng có validation loss thấp nhất. Chi phí huấn luyện được ước lượng chủ yếu bằng \(C \approx 6ND\); các notebook cũng ghi nhận phép đếm FLOPs chi tiết để đối chiếu.

Thực nghiệm chính sử dụng:

- **Dữ liệu:** WikiText-103, tách Train / Validation / Test; tokenizer Byte-Level BPE với vocab 8.192.
- **Mô hình:** Decoder-only Transformer, Pre-LayerNorm, causal self-attention, GELU, RoPE và weight tying.
- **Ngân sách:** \(C_1 = 1,60 \times 10^{14}\), \(C_2 = 3,60 \times 10^{14}\), \(C_3 = 8,00 \times 10^{14}\) FLOPs xấp xỉ.
- **Lưới thực nghiệm:** 18 lượt chạy chính, 6 cấu hình mỗi ngân sách; batch 8.192 token/bước, độ dài chuỗi 256 token, huấn luyện mixed precision FP16.
- **Quy trình dự án:** `01_pilot` khảo sát dữ liệu/phần cứng; `02_verify` hiệu chuẩn và kiểm tra vùng cực tiểu; `03_isoflop` chạy thực nghiệm chính; `04_app` trình bày kết quả và minh họa suy luận.

## Kết quả chính của nhóm

Các số liệu dưới đây được tổng hợp từ `03_isoflop/results/isoflop_runs.csv` và `isoflop_curves_summary.csv`. “Mô hình thắng” là cấu hình có validation loss thấp nhất thực đo trong lưới đã chạy; \(N_\mathrm{opt}\) và \(D_\mathrm{opt}\) là ước lượng từ khớp parabol, không phải một lượt huấn luyện bổ sung.

| Ngân sách | Mô hình thắng theo Validation | Test PPL của mô hình thắng | \(N_\mathrm{opt}\) từ parabol | \(D_\mathrm{opt}\) từ parabol |
|---|---|---:|---:|---:|
| \(C_1\) | M05 (1,01M tham số) | 94,802 | 1,19M | 22,41M token |
| \(C_2\) | M07 (2,23M tham số) | 72,062 | 1,82M | 32,96M token |
| \(C_3\) | M08 (2,90M tham số) | 51,065 | 2,96M | 45,00M token |

Ba đường cong validation có dạng thung lũng trong phạm vi mô hình khảo sát. Xếp hạng theo Validation và Test tương quan cao (Pearson \(r=0,99966\)); mô hình thắng trên Validation cũng là mô hình thắng trên Test ở cả ba ngân sách. Đây là bằng chứng kiểm tra nội bộ của thực nghiệm, không thay thế đánh giá độc lập ở quy mô lớn.

**So với bài báo gốc:** Hoffmann và cộng sự kết luận rằng dưới ngân sách huấn luyện lớn, quy mô tham số và lượng token tối ưu tăng gần cân bằng (ước lượng IsoFLOP \(a=0,49,\ b=0,51\)). Bài báo huấn luyện Chinchilla 70B trên 1,4 nghìn tỷ token. Thực nghiệm của nhóm dùng một tập dữ liệu và dải mô hình nhỏ hơn rất nhiều; do đó các kết quả trên minh họa xu hướng/phương pháp, không xác nhận định lượng trực tiếp quy luật ở quy mô Chinchilla.

### Biểu đồ thực nghiệm

![Tổng quan dữ liệu và kiến trúc](./03_isoflop/plots/01_dataset_and_architecture_overview.png)

![Quỹ đạo huấn luyện của các cấu hình](./03_isoflop/plots/02_training_dynamics_all_curves.png)

![Đường cong IsoFLOP và quy luật mở rộng](./03_isoflop/plots/03_isoflop_profiles_and_scaling_laws.png)

![Tóm tắt trực quan và kiểm tra trên tập Test](./03_isoflop/plots/04_newcomer_intuitive_summary_and_test_check.png)

## Cấu trúc dự án

```text
ACuoiKy/
├── README.md
├── .gitignore
├── 01_pilot/
│   ├── 01_pilot_benchmark.ipynb
│   ├── README_01.md
│   └── pilot_probe/                 # tokenizer, báo cáo và biểu đồ khảo sát
├── 02_verify/
│   ├── 02_valley_verification.ipynb
│   ├── README_02.md
│   └── results/                     # bảng, báo cáo và biểu đồ hiệu chuẩn
├── 03_isoflop/
│   ├── 03_isoflop_training.ipynb
│   ├── README_03.md
│   ├── checkpoints/                 # 18 tệp .pt; bị Git bỏ qua
│   ├── plots/                       # biểu đồ thực nghiệm
│   ├── results/                     # CSV/JSON kết quả
│   └── tokenizer/                   # tokenizer và đoạn văn mẫu
└── 04_app/
    ├── app.py                       # Flask web app
    ├── model_engine.py              # tải checkpoint và chạy suy luận
    ├── translator.py                # dịch Việt–Anh; cần kết nối mạng khi dịch trực tuyến
    ├── templates/
    └── static/
```

## Chạy web app demo

### Yêu cầu

- Python 3.10 trở lên (khuyến nghị; dự án hiện chưa có tệp khóa phiên bản dependency).
- PyTorch, `tokenizers`, Flask và Requests.
- Đủ 18 checkpoint trong `03_isoflop/checkpoints/` (xem [Dữ liệu và checkpoint](#dữ-liệu-và-checkpoint)).
- GPU NVIDIA được PyTorch hỗ trợ để suy luận nhanh hơn. Mã có thể chọn CPU nếu không có CUDA, nhưng nạp và chạy 18 mô hình sẽ chậm hơn đáng kể.

### Cài đặt và khởi động

Từ thư mục gốc của dự án, tạo môi trường ảo rồi cài các thư viện dùng bởi app:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch tokenizers Flask requests
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch tokenizers Flask requests
```

Nếu dùng GPU NVIDIA, hãy cài bản PyTorch tương thích với phiên bản CUDA/driver trên máy theo hướng dẫn chính thức của PyTorch; lệnh cài ở trên có thể không chọn đúng cấu hình CUDA cho mọi hệ thống. App dùng cổng `5050` mặc định:

```bash
cd 04_app
python app.py
```

Mở [http://127.0.0.1:5050](http://127.0.0.1:5050). Để không tự mở trình duyệt:

```bash
python app.py --no-browser
```

Có thể đổi cổng bằng biến môi trường `PORT` (ví dụ PowerShell: `$env:PORT=5051; python app.py`). Để dừng máy chủ, nhấn `Ctrl+C` trong terminal.

### Các chức năng trong app

- Xem tóm tắt kết quả, bảng số liệu và bốn biểu đồ thực nghiệm.
- Dự đoán token kế tiếp với mô hình được chọn.
- So sánh sinh văn bản giữa các mô hình trong một ngân sách hoặc toàn bộ mô hình.
- Chấm điểm văn bản bằng loss theo token.
- Dịch văn bản Việt–Anh; dịch trực tuyến phụ thuộc kết nối mạng. Khi không có dịch vụ, chức năng suy luận mô hình vẫn độc lập.

## Chạy lại thực nghiệm

Các notebook được thiết kế để chạy tuần tự trên **Google Colab**; README của từng giai đoạn ghi cấu hình và chi tiết thao tác:

1. Mở `01_pilot/01_pilot_benchmark.ipynb` trên Colab để khảo sát dữ liệu, tokenizer và hiệu năng.
2. Chạy `02_verify/02_valley_verification.ipynb` để hiệu chuẩn tham số và khảo sát các đường cong ban đầu.
3. Chạy `03_isoflop/03_isoflop_training.ipynb` để thực hiện ma trận IsoFLOP chính và xuất bảng, báo cáo, biểu đồ cùng checkpoint.
4. Đưa đủ checkpoint đầu ra về `03_isoflop/checkpoints/` trên máy chạy app, sau đó làm theo hướng dẫn phía trên.

Notebook huấn luyện có thể tải WikiText-103 và cần môi trường có GPU phù hợp; thời gian, phiên bản thư viện và kết quả có thể khác theo phần cứng/môi trường. Hãy lưu bản sao dữ liệu đầu ra quan trọng trước khi chạy lại vì notebook có thể tạo hoặc cập nhật các tệp kết quả.

## Dữ liệu và checkpoint

- Các tệp dữ liệu nhị phân Train/Validation/Test không nằm trong kho này. Notebook tái tạo dữ liệu từ WikiText-103; ứng dụng demo không cần các tệp nhị phân huấn luyện.
- Tokenizer 8.192 mục, kết quả CSV/JSON, đoạn văn mẫu và biểu đồ của giai đoạn chính được lưu trong kho.
- **Checkpoint không được đưa lên Git:** `.gitignore` bỏ qua `03_isoflop/checkpoints/`. Tại bản làm việc hiện tại có 18 tệp `.pt`, tổng khoảng **120 MB**, nhưng Git không theo dõi các tệp này. Vì vậy, clone mới chỉ chạy được app sau khi bạn tự tạo checkpoint bằng notebook giai đoạn 03 hoặc chép checkpoint đã có vào đúng thư mục. App hiện nạp tất cả checkpoint ngay lúc khởi động và sẽ không khởi động đầy đủ nếu thiếu tệp.
- Không nên bỏ quy tắc ignore rồi đẩy checkpoint trực tiếp nếu chưa cân nhắc giới hạn tệp của GitHub. Nếu muốn chia sẻ demo sẵn chạy, hãy phân phối checkpoint qua Git LFS hoặc một nơi lưu trữ phù hợp và bổ sung đường dẫn/từng bước tải xuống tại đây.

## Tài liệu tham khảo

Hoffmann, J. et al. (2022). *Training Compute-Optimal Large Language Models*. arXiv:2203.15556. [https://arxiv.org/abs/2203.15556](https://arxiv.org/abs/2203.15556)

Nguồn dữ liệu: [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext), cấu hình `wikitext-103-raw-v1`.
