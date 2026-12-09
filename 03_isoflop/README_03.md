# Giai đoạn 03: Thực nghiệm đường cong IsoFLOP và quy luật phân bổ tính toán tối ưu (IsoFLOP Profiles & Scaling Laws)

Tài liệu này trình bày mục tiêu, ý nghĩa các công thức toán học, cấu trúc thư mục, kết quả định lượng và phân tích trực quan các biểu đồ của giai đoạn thực nghiệm chính thức (`03_isoflop`). Toàn bộ quy trình được xây dựng dựa trên **Phương pháp 2: Đường cong đồng ngân sách tính toán (Approach 2: IsoFLOP profiles)** trong bài báo *Training Compute-Optimal Large Language Models* (Jordan Hoffmann và cộng sự, DeepMind — NeurIPS 2022, `arXiv:2203.15556v1`), triển khai trên một GPU NVIDIA Tesla T4 với kho văn bản tiếng Anh `WikiText-103`.

---

## 1. Giới thiệu dễ hiểu cho người mới bắt đầu

### 1.1. Bài toán thực tế đặt ra là gì?

Khi huấn luyện một mô hình ngôn ngữ lớn (mô hình học cách dự đoán từ tiếp theo trong câu), người nghiên cứu luôn bị giới hạn bởi **ngân sách tính toán** (tức thời gian thuê máy chủ GPU và tổng số phép tính mà phần cứng thực hiện được). Với một quỹ phép tính cố định đó, ta đứng trước sự đánh đổi giữa hai yếu tố:

1. **Kích thước mô hình ($N$ — số lượng tham số):** Có thể hình dung như "độ lớn bộ nhớ cấu trúc" của mô hình. Mô hình càng nhiều tham số thì khả năng nắm bắt ngữ pháp và ngữ cảnh phức tạp càng cao, nhưng mỗi từ đi qua mô hình lại tiêu tốn nhiều phép tính hơn.
2. **Lượng dữ liệu huấn luyện ($D$ — số lượng token văn bản):** Có thể hình dung như "số trang sách" mà mô hình được đọc trong lúc học (trung bình mỗi `token` trong thực nghiệm này dài khoảng `4 ký tự` tiếng Anh).

Nếu giữ nguyên tổng số phép tính không đổi:
- Chọn **mô hình quá nhỏ** để đọc thật nhiều dữ liệu: mô hình đọc rất nhiều nhưng cấu trúc mạng quá bé, sớm chạm ngưỡng khả năng biểu diễn nên kết quả dự đoán không giảm sâu được nữa.
- Chọn **mô hình quá lớn** nhưng đọc quá ít dữ liệu: riêng việc chạy mỗi từ qua mạng đã ngốn phần lớn ngân sách, khiến mô hình hết sạch quỹ phép tính khi mới đọc được một phần rất nhỏ dữ liệu nên chưa kịp học quy luật ngôn ngữ.

Phương pháp **IsoFLOP** (*Iso* nghĩa là "ngang bằng", *FLOP* là "phép tính số thực dấu phẩy động") giải quyết câu hỏi này một cách trực quan: tại mỗi mức ngân sách tính toán cố định, ta huấn luyện nhiều mô hình từ nhỏ đến lớn rồi vẽ sai số lên biểu đồ. Nếu sự đánh đổi trên diễn ra đúng quy luật, các điểm sai số sẽ tạo thành một **đường cong hình chữ U**, trong đó đáy thấp nhất của chữ U gợi ý vùng cân bằng hợp lý giữa kích thước mô hình và lượng dữ liệu. Khi lặp lại phép đo này ở nhiều mức ngân sách cao dần, ta quan sát được điểm đáy dịch chuyển ra sao khi có thêm tài nguyên tính toán.

### 1.2. Giai đoạn 03 kế thừa gì từ Giai đoạn 01 và 02?

- **Từ `01_pilot`:** Đã chọn và cố định bộ tách từ Byte-Level BPE kích thước từ vựng `8,192` trên tập `WikiText-103` (xác định trần một vòng dữ liệu `Train` là `135,029,481` token), đo tốc độ thực tế trên GPU Tesla T4 và nhận thấy ngân sách thử sơ bộ ban đầu còn thấp nên mới thấy sườn bên phải của chữ U.
- **Từ `02_verify`:** Đã bổ sung các mô hình rất nhỏ xuống tới `0.20M` tham số để mở ra sườn bên trái của chữ U, đồng thời thử nghiệm độ nhạy siêu tham số để chốt cố định kích thước mẻ **`batch_tokens = 8,192` token/bước** và hệ số nhân tốc độ học **`1.5x`** dùng chung cho mọi mô hình.
- **Ở `03_isoflop` (giai đoạn hiện tại):** Thực hiện ma trận huấn luyện chính thức gồm **3 mức ngân sách tính toán ($C_1, C_2, C_3$) $\times$ 6 quy mô mô hình = 18 lượt chạy chính** (kèm **3 lượt chạy kiểm tra độ ổn định với hạt giống ngẫu nhiên thứ hai**), áp dụng xáo trộn dữ liệu hai tầng không lặp lại, lưu trọn bộ **18 tệp trọng số `.pt`** và đánh giá kiểm chứng độc lập trên tập **`Held-out Test`**.

---

## 2. Cấu trúc thư mục và ý nghĩa từng tệp

```text
03_isoflop/
├── README_03.md                                              # Tài liệu giải thích công thức, số liệu và biểu đồ giai đoạn 03
├── 03_isoflop_training.ipynb                                 # Notebook mã nguồn và toàn bộ nhật ký chạy trên Google Colab T4
├── checkpoints/                                              # 18 tệp trọng số mô hình đã huấn luyện (lưu dạng FP16, ~120 MB)
│   ├── iso_C1_M01_0.20M_fp16.pt ... iso_C1_M09_5.25M_fp16.pt #   6 mô hình thuộc ngân sách C1 = 1.60e14 FLOPs
│   ├── iso_C2_M03_0.45M_fp16.pt ... iso_C2_M10_10.0M_fp16.pt #   6 mô hình thuộc ngân sách C2 = 3.60e14 FLOPs
│   └── iso_C3_M05_1.01M_fp16.pt ... iso_C3_M11_23.0M_fp16.pt #   6 mô hình thuộc ngân sách C3 = 8.00e14 FLOPs
├── plots/                                                    # 4 biểu đồ phân tích trực quan xuất từ dữ liệu thực nghiệm
│   ├── 01_dataset_and_architecture_overview.png              #   Tổng quan dữ liệu WikiText-103, cơ cấu tham số và lưới IsoFLOP
│   ├── 02_training_dynamics_all_curves.png                   #   Quỹ đạo giảm sai số xuyên suốt quá trình học của 18 cấu hình
│   ├── 03_isoflop_profiles_and_scaling_laws.png              #   Ba đường cong IsoFLOP hình chữ U và hồi quy hệ số mở rộng a, b
│   └── 04_newcomer_intuitive_summary_and_test_check.png      #   Đối chiếu tập Test độc lập, so sánh Perplexity ở C3 và tỷ lệ D/N
├── results/                                                  # Các bảng số liệu phẳng (CSV) và hồ sơ tổng hợp (JSON)
│   ├── isoflop_runs.csv                                      #   Bảng thông số và kết quả chi tiết của từng lượt trong 18 lượt chạy
│   ├── isoflop_curves_summary.csv                            #   Bảng tóm tắt điểm thắng thực tế và đỉnh Parabol của 3 ngân sách
│   ├── isoflop_trajectories.csv                              #   Nhật ký 90 mốc đánh giá trung gian (20%, 40%, 60%, 80%, 100%)
│   ├── isoflop_summary.json                                  #   Tệp JSON lưu đầy đủ cấu hình, kiểm định thống kê và văn bản sinh thử
│   └── checkpoint_completed_runs.json                        #   Sổ trạng thái kiểm tra mã băm cấu hình phục vụ khôi phục tự động
└── tokenizer/                                                # Bộ tách từ và dữ liệu văn bản mẫu phục vụ kiểm thử suy luận
    ├── bpe_wikitext103_v8192.json                            #   Bộ tách từ Byte-Level BPE 8,192 token (SHA-256: a6c55cdd7c8b5cb9)
    └── sample_test_passages.json                             #   10 đoạn văn trích từ tập Test dùng cho công cụ minh họa suy luận sau này
```

*Ghi chú về tệp nhị phân dữ liệu huấn luyện:* Ba tệp mã hóa nhị phân (`train.bin` khoảng `270 MB`, `validation.bin`, `test.bin`) được lưu tại thư mục dùng chung ngoài kho Git để tránh vượt giới hạn dung lượng tệp trên GitHub. Khi chạy lại `03_isoflop_training.ipynb`, hệ thống tự động tạo lại hoặc kiểm tra khớp mã băm `a6c55cdd7c8b5cb9` của bộ tách từ để bảo đảm dữ liệu đồng nhất giữa các giai đoạn.

---

## 3. Các công thức sử dụng trong thực nghiệm (kèm chú thích ký hiệu và tác dụng)

Phần này liệt kê toàn bộ các công thức xuất hiện trong notebook `03_isoflop_training.ipynb`, giải thích từng chữ cái/ký hiệu và nêu rõ công thức đó dùng để làm gì trong thực tế.

### 3.1. Bài toán tối ưu hóa dưới ngân sách tính toán cố định (Phương trình 1, Hoffmann et al., 2022)

$$
N_{\text{opt}}(C),\; D_{\text{opt}}(C) = \underset{N,\, D \;\text{ sao cho }\; \text{FLOPs}(N, D) = C}{\arg\min}\; L(N, D)
$$

- **Giải thích từng ký hiệu:**
  - $C$: Ngân sách tính toán cho trước (đơn vị: `FLOPs` — tổng số phép tính số thực dấu phẩy động được phép dùng).
  - $N$: Tổng số tham số có huấn luyện của mô hình (trong thực nghiệm này $N \equiv N_{\text{total}}$, đã bao gồm bảng nhúng từ vựng dùng chung đầu vào/đầu ra).
  - $D$: Tổng số token văn bản mà mô hình đọc qua trong quá trình huấn luyện.
  - $\text{FLOPs}(N, D) = C$: Điều kiện ràng buộc tổng chi phí tính toán khi huấn luyện mô hình kích cỡ $N$ trên lượng dữ liệu $D$ phải bằng ngân sách $C$.
  - $L(N, D)$: Giá trị hàm mất mát (sai số dự đoán từ tiếp theo) của mô hình ở cuối quá trình học; $L$ càng nhỏ nghĩa là mô hình dự đoán càng sát văn bản thật.
  - $\arg\min$: Ký hiệu toán học mang nghĩa *"tìm cặp giá trị $(N, D)$ nào làm cho hàm $L(N, D)$ đạt mức nhỏ nhất"*.
  - $N_{\text{opt}}(C)$ và $D_{\text{opt}}(C)$: Kích thước mô hình tối ưu và lượng dữ liệu tối ưu tương ứng với mức ngân sách $C$ (`opt` viết tắt của *optimal*).
- **Tác dụng của công thức:** Đây là câu hỏi mục tiêu định hướng toàn bộ thực nghiệm — thay vì hỏi mô hình lớn bao nhiêu là tốt nhất nói chung, công thức này đặt bài toán thực tế hơn: *"Nếu chỉ có đúng $C$ phép tính, nên chia cho độ lớn mô hình $N$ bao nhiêu và lượng dữ liệu $D$ bao nhiêu để sai số cuối cùng thấp nhất?"*

---

### 3.2. Công thức xấp xỉ ngân sách $C \approx 6ND$ và quy đổi số bước huấn luyện

$$
C \approx 6 N D \quad \Longrightarrow \quad D = \frac{C}{6 N}, \qquad S = \left\lfloor \frac{D}{B} \right\rfloor
$$

- **Giải thích từng ký hiệu:**
  - $C$: Ngân sách tính toán mục tiêu của một đường cong IsoFLOP (ví dụ $C_1 = 1.60 \times 10^{14}$, $C_2 = 3.60 \times 10^{14}$, $C_3 = 8.00 \times 10^{14}$).
  - $N$: Tổng số tham số của mô hình đang xét.
  - $D$: Tổng số token huấn luyện được phân bổ cho mô hình đó.
  - Hệ số $6$: Xuất phát từ chi phí nhân–cộng ma trận trên mỗi tham số khi xử lý 1 token — lượt tính xuôi (*forward pass*) tốn xấp xỉ $2$ phép tính (1 phép nhân + 1 phép cộng), còn lượt tính ngược tính đạo hàm (*backward pass*) tốn xấp xỉ gấp đôi tức $4$ phép tính; cộng lại là $2 + 4 = 6$ phép tính trên mỗi tham số cho 1 token.
  - $B$: Số lượng token xử lý trong mỗi bước cập nhật trọng số (`batch_tokens`), được khóa cố định ở mức $B = 8,192$ token/bước (`32` chuỗi $\times$ `256` token/chuỗi) cho tất cả 18 mô hình.
  - $S$: Tổng số bước cập nhật trọng số (*gradient steps*) mà mô hình sẽ chạy.
  - $\lfloor \cdot \rfloor$: Phép lấy phần nguyên dưới (làm tròn xuống số bước nguyên gần nhất; sau đó lượng token thực chạy được tính lại chính xác bằng $S \times B$).
- **Tác dụng của công thức:** Giúp chương trình tự động tính ra lượng dữ liệu $D$ và số bước chạy $S$ cho từng mô hình. Nhờ công thức này, trong cùng một nhóm ngân sách, mô hình nào có số tham số $N$ lớn gấp đôi thì tự động chỉ được học một nửa lượng token $D$, đảm bảo mọi mô hình trên cùng một đường IsoFLOP tiêu thụ lượng tính toán tương đương nhau.

---

### 3.3. Công thức đếm chi tiết FLOPs từng thành phần theo Phụ lục F (Hoffmann et al., 2022)

$$
\text{FLOPs} _ {\text{train}}(T) = 3 \times \Big[ \text{FLOPs} _ {\text{emb}} + L_{\text{layers}} \big( \text{FLOPs} _ {\text{attn}} + \text{FLOPs} _ {\text{dense}} \big) + \text{FLOPs} _ {\text{logits}} \Big]
$$

Trong đó từng thành phần tính trên một chuỗi văn bản độ dài $T$ gồm:

$$
\text{FLOPs} _ {\text{emb}} = 2 T V d_{\text{model}}, \qquad \text{FLOPs} _ {\text{logits}} = 2 T d_{\text{model}} V, \qquad \text{FLOPs} _ {\text{dense}} = 4 T d_{\text{model}} d_{\text{ff}}
$$

$$
\text{FLOPs} _ {\text{attn}} = 6 T d_{\text{model}} (h d_k) + 4 T^2 (h d_k) + 3 h T^2 + 2 T (h d_k) d_{\text{model}}
$$

- **Giải thích từng ký hiệu:**
  - $T$: Độ dài một chuỗi ngữ cảnh đưa vào mô hình mỗi lần ($T = 256$ token).
  - Hệ số $3$: Tổng chi phí huấn luyện bằng $1$ lần truyền xuôi cộng $2$ lần truyền ngược ($1 + 2 = 3$ lần truyền xuôi).
  - $V$: Kích thước bộ từ vựng BPE ($V = 8,192$ token).
  - $d_{\text{model}}$: Số chiều vector ẩn của mô hình (độ rộng của mạng, tăng dần từ `24` ở `M01` lên `448` ở `M11`).
  - $L_{\text{layers}}$: Số tầng khối Transformer xếp chồng lên nhau (từ `1` tầng ở `M01` lên `8` tầng ở `M11`).
  - $h$: Số đầu chú ý song song (*attention heads*) trong mỗi tầng; $d_k = d_{\text{model}} / h$ là số chiều của mỗi đầu chú ý.
  - $d_{\text{ff}}$: Số chiều ẩn của mạng tiến thẳng (*Feed-Forward Network*) bên trong mỗi tầng, thiết kế theo tỷ lệ chuẩn $d_{\text{ff}} = 4 d_{\text{model}}$.
  - $\text{FLOPs} _ {\text{emb}}$ và $\text{FLOPs} _ {\text{logits}}$: Phép tính ở bước nhúng token đầu vào và bước nhân ma trận tính điểm xác suất cho `8,192` từ ở đầu ra.
  - $\text{FLOPs} _ {\text{attn}}$: Tổng phép tính trong cơ chế tự chú ý (*Self-Attention*), gồm phép chiếu tạo truy vấn/khóa/giá trị ($Q, K, V$), nhân ma trận điểm chú ý theo bình phương độ dài chuỗi ($T^2$), hàm chuẩn hóa Softmax và phép chiếu đầu ra.
  - $\text{FLOPs} _ {\text{dense}}$: Phép tính của hai lớp tuyến tính mở rộng và thu hẹp trong khối tiến thẳng.
- **Tác dụng của công thức:** Dùng để kiểm toán song song với công thức rút gọn $6ND$. Ở các mô hình nhỏ dùng chung ma trận từ vựng đầu vào và đầu ra (*Weight Tying*), bảng từ vựng chỉ được đếm tham số một lần trong $N$, nhưng khi chạy thực tế vẫn phát sinh phép tính ở cả đầu vào lẫn đầu ra (khiến tổng FLOPs theo Phụ lục F cao hơn $6ND$ khoảng `1.24x – 2.03x` tùy kích cỡ mô hình). Việc lưu và hồi quy trên cả hai cách tính FLOPs giúp kiểm tra xem xu hướng mở rộng mô hình có bị phụ thuộc vào quy ước đếm phép tính hay không.

---

### 3.4. Hàm mất mát Cross-Entropy ($L$) và độ bối rối Perplexity ($\text{PPL}$)

$$
L(\theta) = -\frac{1}{M} \sum_{t=1}^{M} \ln P_{\theta}(x_t \mid x_{<t}), \qquad \text{PPL} = e^{L(\theta)}
$$

- **Giải thích từng ký hiệu:**
  - $\theta$: Tập hợp toàn bộ các trọng số hiện tại của mô hình.
  - $M$: Tổng số token cần dự đoán trong tập dữ liệu đánh giá (`Validation` hoặc `Held-out Test`).
  - $t$: Chỉ số vị trí token đang xét, chạy lần lượt từ $1$ đến $M$.
  - $x_t$: Token đúng thực tế xuất hiện tại vị trí $t$ trong văn bản gốc; $x_{<t}$ là chuỗi các token đứng trước đó dùng làm ngữ cảnh gợi ý.
  - $P_{\theta}(x_t \mid x_{<t})$: Xác suất (từ $0$ đến $1$) mà mô hình gán cho đúng token mục tiêu $x_t$ sau khi đọc ngữ cảnh $x_{<t}$. Nếu mô hình đoán rất tự tin và đúng ($P_{\theta}$ gần $1$), $-\ln P_{\theta}$ sẽ gần $0$; ngược lại nếu mô hình gán xác suất rất thấp cho từ đúng ($P_{\theta}$ gần $0$), $-\ln P_{\theta}$ sẽ phạt bằng một số dương lớn.
  - $\ln$: Logarit tự nhiên (cơ số $e \approx 2.71828$), do đó đơn vị của hàm mất mát $L(\theta)$ được gọi là `nats/token`.
  - $\text{PPL}$ (*Perplexity* — độ bối rối): Được tính bằng hàm mũ cơ số $e$ của mất mát trung bình $L(\theta)$.
- **Tác dụng của công thức:** Đo lường chất lượng dự đoán ngôn ngữ của mô hình (**cả $L$ và $\text{PPL}$ càng thấp thì mô hình dự đoán càng tốt**). Trong khi $L(\theta)$ là đại lượng toán học dùng trực tiếp để cập nhật đạo hàm và vẽ đường cong chữ U, chỉ số $\text{PPL}$ giúp người mới hình dung trực quan hơn: một mô hình đạt $\text{PPL} \approx 51$ có mức độ "bối rối" trung bình tương đương việc phải chọn ngẫu nhiên giữa khoảng `51` khả năng từ kế tiếp (thấp hơn rất nhiều so với mức đoán mò giữa `8,192` từ trong từ điển lúc chưa học).

---

### 3.5. Lịch giảm tốc độ học hình Cosine khớp đúng tổng số bước $S$

$$
\eta(s) = \begin{cases}
\eta_{\max} \dfrac{s}{S_w}, & \text{khi } 1 \le s \le S_w \\[8pt]
\eta_{\min} + \dfrac{1}{2}(\eta_{\max} - \eta_{\min}) \left[ 1 + \cos\!\left(\pi \dfrac{s - S_w}{S - S_w}\right) \right], & \text{khi } S_w < s \le S
\end{cases}
$$

- **Giải thích từng ký hiệu:**
  - $s$: Thứ tự bước cập nhật hiện tại trong lúc huấn luyện (chạy từ bước $1$ đến bước cuối $S$).
  - $S$: Tổng số bước huấn luyện của cấu hình đang chạy ($S = \lfloor D / B \rfloor$).
  - $S_w$: Số bước khởi động làm nóng (*warmup steps*) ở đầu quá trình học, được đặt bằng $\min(250,\; \max(20,\; \lfloor 0.05 S \rfloor))$.
  - $\eta(s)$: Tốc độ học (*learning rate*) tại bước thứ $s$ — quyết định mỗi bước mô hình chỉnh sửa trọng số mạnh hay nhẹ.
  - $\eta_{\max}$: Tốc độ học cao nhất đạt được ngay cuối giai đoạn khởi động. Trong thực nghiệm này, $\eta_{\max}$ được tính theo hàm hiệu chuẩn từ Giai đoạn 02 (giảm nhẹ khi mô hình lớn dần, từ `0.00240` ở `M01` xuống `0.000778` ở `M11`, với hệ số nhân đồng nhất `1.5x`).
  - $\eta_{\min}$: Tốc độ học ở bước cuối cùng $S$, được ấn định bằng $\eta_{\min} = 0.1\,\eta_{\max}$ (tức giảm đúng $10$ lần so với đỉnh, bám sát thiết kế trong Phụ lục B của Hoffmann et al., 2022).
  - $\cos$ và $\pi \approx 3.14159$: Hàm lượng giác cô-sin giúp đường giảm tốc độ học hạ xuống mượt mà hình chữ S thoải dần về cuối thay vì gãy khúc đột ngột.
- **Tác dụng của công thức:** Giữ cho quá trình tối ưu hóa vừa ổn định ở đầu chu kỳ (nhờ giai đoạn tăng dần $S_w$ bước đầu), vừa hội tụ kỹ ở cuối chu kỳ (nhờ hạ tốc độ học về $\eta_{\min}$ đúng tại bước kết thúc $S$). Trong bài báo Chinchilla, các tác giả chỉ ra rằng nếu đặt chu kỳ Cosine dài hơn số bước thực chạy $S$, kết quả đo điểm đáy IsoFLOP sẽ bị lệch; vì vậy việc khóa chặt điểm kết thúc Cosine vào đúng bước $S$ của từng lượt chạy là điều kiện kỹ thuật thiết yếu để so sánh công bằng các mô hình.

---

### 3.6. Phương trình khớp đường cong Parabol bậc hai tìm đáy tối ưu $N_{\text{opt}}(C)$ và $D_{\text{opt}}(C)$

$$
\hat{L}_C(x) = p_2 x^2 + p_1 x + p_0 \qquad (\text{với } x = \log_{10} N,\; p_2 > 0)
$$

$$
x^* = -\frac{p_1}{2 p_2} \quad \Longrightarrow \quad N_{\text{opt}}(C) = 10^{-\frac{p_1}{2 p_2}}, \qquad D_{\text{opt}}(C) = \frac{C}{6\,N_{\text{opt}}(C)}
$$

- **Giải thích từng ký hiệu:**
  - $x = \log_{10} N$: Logarit cơ số 10 của tổng tham số mô hình (ví dụ mô hình `1,000,000` tham số có $x = 6.0$). Việc đổi sang thang $\log_{10}$ giúp khoảng cách giữa các quy mô mô hình trải đều nhau khi khớp đường cong.
  - $\hat{L}_C(x)$: Giá trị `Validation Loss` ước lượng bởi đường cong Parabol tại mức ngân sách $C$.
  - $p_2, p_1, p_0$: Ba hệ số của hàm bậc hai tìm được bằng phép khớp bình phương tối thiểu trên các điểm thực nghiệm của tập `Validation`. Điều kiện $p_2 > 0$ cho biết đường Parabol mở bề lõm hướng lên trên (hình chữ U có điểm đáy cực tiểu).
  - $x^*$: Hoành độ tại đúng điểm thấp nhất của đáy Parabol (nơi đạo hàm bậc nhất $2 p_2 x + p_1 = 0$).
  - $N_{\text{opt}}(C)$: Số tham số tối ưu ước lượng được bằng cách đổi $x^*$ ngược lại thang số thường ($10^{x^*}$).
  - $D_{\text{opt}}(C)$: Số lượng token huấn luyện tối ưu suy ra tương ứng tại ngân sách $C$.
- **Tác dụng của công thức:** Trên thực tế, ở mỗi mức ngân sách ta chỉ chạy thử được 6 kích cỡ mô hình rời rạc (chẳng hạn `1.44M` rồi nhảy sang `2.23M`), trong khi điểm cân bằng thật sự có thể nằm ở khoảng giữa hai mô hình đó (ví dụ quanh `1.82M`). Phép khớp Parabol giúp nối mượt các điểm thực đo để nội suy vị trí đáy liên tục, giảm ảnh hưởng của khoảng nhảy thưa giữa các cấu hình kiến trúc.

---

### 3.7. Công thức quy luật lũy thừa (Power Law) ước lượng hệ số mở rộng $a$ và $b$

$$
N_{\text{opt}}(C) \propto C^{a}, \qquad D_{\text{opt}}(C) \propto C^{b}
$$

Khi lấy logarit cơ số 10 hai vế để đưa về dạng đường thẳng hồi quy tuyến tính:

$$
\log_{10} N_{\text{opt}}(C) = a \log_{10} C + c_N, \qquad \log_{10} D_{\text{opt}}(C) = b \log_{10} C + c_D
$$

- **Giải thích từng ký hiệu:**
  - $\propto$: Ký hiệu "tỷ lệ thuận với".
  - $C$: Ngân sách tính toán của từng đường cong IsoFLOP.
  - $a$: Hệ số mũ mở rộng của mô hình — đo độ dốc cho biết khi ngân sách $C$ tăng lên thì kích thước mô hình tối ưu $N_{\text{opt}}$ nên tăng nhanh cỡ nào.
  - $b$: Hệ số mũ mở rộng của dữ liệu — đo độ dốc cho biết khi ngân sách $C$ tăng lên thì lượng token tối ưu $D_{\text{opt}}$ nên tăng nhanh cỡ nào. (Khi dùng ràng buộc $C = 6ND$, tổng hai độ dốc thỏa mãn $a + b = 1$).
  - $c_N, c_D$: Hai hệ số chặn (giao điểm trục tung trên thang logarit) thu được cùng lúc khi khớp đường thẳng.
- **Tác dụng của công thức:** Đúc kết kết quả của nhiều đường cong IsoFLOP thành một quy tắc phân bổ tài nguyên dễ hiểu. Chẳng hạn, nếu $a \approx 0.5$ và $b \approx 0.5$ (như phát hiện của bài báo Chinchilla), điều đó gợi ý rằng khi ngân sách tính toán tăng gấp $10$ lần, người thiết kế nên tăng kích thước mô hình lên khoảng $10^{0.5} \approx 3.16$ lần và đồng thời tăng lượng dữ liệu học lên khoảng $3.16$ lần, thay vì dồn phần lớn tài nguyên vào việc phình to mô hình mà giữ nguyên lượng dữ liệu.

---

## 4. Thiết kế kiểm soát công bằng và kết quả định lượng

### 4.1. Thống kê bộ dữ liệu `WikiText-103` (mã hóa BPE `vocab_size = 8,192`)

| Phân tập | Tổng số token | Số bài/đoạn `<\|eos\|>` | Trung bình token/đoạn | Trung vị token/đoạn | Khoảng phân vị `P10 – P90` | Số chuỗi rời nhau (`T = 256`) | Ký tự / token |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Train` | `135,029,481` | `29,444` | `4,585.0` | `3,414.5` | `1,302 – 9,563` | `527,458` | `3.99` |
| `Validation` | `281,968` | `60` | `4,698.5` | `3,575.0` | `1,658 – 8,276` | `1,101` | `4.03` |
| `Held-out Test` | `322,394` | `62` | `5,198.9` | `3,410.0` | `1,330 – 12,805` | `1,259` | `3.97` |

Ba nguyên tắc kiểm soát được áp dụng xuyên suốt quá trình chạy trên GPU Tesla T4 (`40.74 phút` tổng thời gian cho 18 lượt chạy chính + 3 lượt kiểm tra hạt giống, mã định danh cấu hình `884f3a302ca1ee92`):
1. **Cách ly tập `Held-out Test`:** Mọi bước chọn cấu hình thắng cuộc, khớp Parabol và hồi quy hệ số $(a, b)$ chỉ sử dụng `Validation Loss`. Tập `Held-out Test` chỉ được chấm một lần duy nhất sau khi quá trình huấn luyện kết thúc để đối chiếu độc lập.
2. **Xáo trộn hai tầng không lặp lại dưới trần 1 Epoch:** Tập `Train` được hoán vị cố định thứ tự `29,444` bài viết (bảo toàn câu chữ bên trong từng bài và ranh giới `<|eos|>`), sau đó cắt thành `527,458` chuỗi `256` token rời nhau và lấy mẫu ngẫu nhiên không hoàn lại. Nhờ vậy, các mô hình chỉ học `4%` dữ liệu vẫn nhận được các đoạn văn đại diện trải đều toàn kho ngữ liệu và không mô hình nào học lặp lại dữ liệu quá 1 vòng (`epoch_fraction` cao nhất là `99.0%`).
3. **Đồng nhất cỡ mẻ và kiểm chứng 2 hạt giống ngẫu nhiên:** Giữ cố định `batch_tokens = 8,192` cho mọi cấu hình, đồng thời huấn luyện lại 3 cấu hình vùng đáy của $C_1$ với hạt giống độc lập thứ hai (`Seed = 123` so với `Seed = 42`) để lượng hóa biên độ dao động ngẫu nhiên.

---

### 4.2. Bảng kết quả chi tiết 18 lượt huấn luyện chính (`Seed = 42`)

#### a) Ngân sách $C_1 = 1.60 \times 10^{14}$ FLOPs (6 cấu hình)

| Mã lượt chạy | Quy mô ($N_{\text{total}}$) | `% Emb` | Token học ($D$) | `% Epoch` | Tỷ lệ $D / N$ | Số bước ($S$) | `Train Loss` | `Val Loss` | `Val PPL` | `Test Loss` | `Test PPL` | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iso_C1_M01_0.20M` | `203,664` | `96.5%` | `130.93M` | `97.0%` | `642.89` | `15,983` | `5.2653` | `5.2260` | `186.05` | `5.2206` | `185.04` | `205.7s` |
| `iso_C1_M03_0.45M` | `448,992` | `87.6%` | `59.39M` | `44.0%` | `132.28` | `7,250` | `4.7907` | `4.7623` | `117.02` | `4.7601` | `116.76` | `146.7s` |
| `iso_C1_M04_0.62M` | `623,232` | `84.1%` | `42.79M` | `31.7%` | `68.65` | `5,223` | `4.6830` | `4.6464` | `104.21` | `4.6614` | `105.78` | `73.6s` |
| **`iso_C1_M05_1.01M`** | **`1,008,576`** | **`78.0%`** | **`26.44M`** | **`19.6%`** | **`26.22`** | **`3,228`** | **`4.5883`** | **`4.5489`** | **`94.53`** | **`4.5518`** | **`94.80`** | **`51.7s`** |
| `iso_C1_M06_1.44M` | `1,443,072` | `72.7%` | `18.48M` | `13.7%` | `12.81` | `2,256` | `4.5879` | `4.5541` | `95.02` | `4.5564` | `95.24` | `39.7s` |
| `iso_C1_M09_5.25M` | `5,247,488` | `40.0%` | `5.08M` | `3.8%` | `0.97` | `620` | `5.1107` | `5.0542` | `156.67` | `5.0648` | `158.35` | `26.9s` |

#### b) Ngân sách $C_2 = 3.60 \times 10^{14}$ FLOPs (6 cấu hình — gấp $2.25\times$ so với $C_1$)

| Mã lượt chạy | Quy mô ($N_{\text{total}}$) | `% Emb` | Token học ($D$) | `% Epoch` | Tỷ lệ $D / N$ | Số bước ($S$) | `Train Loss` | `Val Loss` | `Val PPL` | `Test Loss` | `Test PPL` | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iso_C2_M03_0.45M` | `448,992` | `87.6%` | `133.64M` | `99.0%` | `297.64` | `16,313` | `4.7190` | `4.6864` | `108.46` | `4.6866` | `108.48` | `328.1s` |
| `iso_C2_M05_1.01M` | `1,008,576` | `78.0%` | `59.49M` | `44.1%` | `58.98` | `7,262` | `4.3474` | `4.3219` | `75.33` | `4.3134` | `74.70` | `114.7s` |
| `iso_C2_M06_1.44M` | `1,443,072` | `72.7%` | `41.57M` | `30.8%` | `28.81` | `5,075` | `4.3331` | `4.3021` | `73.85` | `4.3007` | `73.75` | `87.4s` |
| **`iso_C2_M07_2.23M`** | **`2,234,560`** | **`58.7%`** | **`26.85M`** | **`19.9%`** | **`12.02`** | **`3,278`** | **`4.3142`** | **`4.2623`** | **`70.97`** | **`4.2775`** | **`72.06`** | **`82.0s`** |
| `iso_C2_M08_2.90M` | `2,902,656` | `54.2%` | `20.67M` | `15.3%` | `7.12` | `2,523` | `4.3359` | `4.3018` | `73.83` | `4.3125` | `74.63` | `70.1s` |
| `iso_C2_M10_10.0M` | `10,002,560` | `26.2%` | `6.00M` | `4.4%` | `0.60` | `732` | `4.9201` | `4.8775` | `131.30` | `4.8818` | `131.87` | `54.4s` |

#### c) Ngân sách $C_3 = 8.00 \times 10^{14}$ FLOPs (6 cấu hình — gấp $5.0\times$ so với $C_1$)

| Mã lượt chạy | Quy mô ($N_{\text{total}}$) | `% Emb` | Token học ($D$) | `% Epoch` | Tỷ lệ $D / N$ | Số bước ($S$) | `Train Loss` | `Val Loss` | `Val PPL` | `Test Loss` | `Test PPL` | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `iso_C3_M05_1.01M` | `1,008,576` | `78.0%` | `132.20M` | `97.9%` | `131.08` | `16,138` | `4.2061` | `4.1914` | `66.11` | `4.1760` | `65.11` | `253.0s` |
| `iso_C3_M06_1.44M` | `1,443,072` | `72.7%` | `92.40M` | `68.4%` | `64.03` | `11,279` | `4.1250` | `4.0886` | `59.66` | `4.0640` | `58.21` | `192.5s` |
| `iso_C3_M07_2.23M` | `2,234,560` | `58.7%` | `59.67M` | `44.2%` | `26.70` | `7,284` | `4.0021` | `3.9673` | `52.84` | `3.9516` | `52.02` | `179.9s` |
| **`iso_C3_M08_2.90M`** | **`2,902,656`** | **`54.2%`** | **`45.93M`** | **`34.0%`** | **`15.82`** | **`5,607`** | **`3.9809`** | **`3.9443`** | **`51.64`** | **`3.9331`** | **`51.07`** | **`153.0s`** |
| `iso_C3_M09_5.25M` | `5,247,488` | `40.0%` | `25.41M` | `18.8%` | `4.84` | `3,102` | `4.0813` | `4.0578` | `57.85` | `4.0592` | `57.93` | `122.2s` |
| `iso_C3_M11_23.0M` | `22,952,832` | `16.0%` | `5.81M` | `4.3%` | `0.25` | `709` | `4.8688` | `4.8279` | `124.95` | `4.8395` | `126.41` | `97.7s` |

---

### 4.3. Tổng hợp kết quả khớp đáy Parabol, hệ số mở rộng $(a, b)$ và độ ổn định hạt giống

#### a) Vị trí đáy tối ưu trên 3 mặt cắt IsoFLOP (khớp Parabol 5 điểm vùng đáy trên tập `Validation`)

| Mức ngân sách | Mô hình thực đo tốt nhất (`Val`) | Khớp với cực tiểu `Test`? | Đỉnh Parabol $N_{\text{opt}}(C)$ | Lượng token $D_{\text{opt}}(C)$ | Tỷ lệ $D_{\text{opt}} / N_{\text{opt}}$ | Độ phù hợp Parabol ($R^2$) | Độ chênh sườn trái / phải (`nats`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| $C_1 = 1.60 \times 10^{14}$ | `M05_1.01M` (`Val = 4.5489`) | Có (`Test = 4.5518`) | `1,189,738` (`1.19M`) | `22,413,899` (`22.41M`) | `18.84` | `0.9998` | `+0.6771` / `+0.5052` |
| $C_2 = 3.60 \times 10^{14}$ | `M07_2.23M` (`Val = 4.2623`) | Có (`Test = 4.2775`) | `1,820,550` (`1.82M`) | `32,957,074` (`32.96M`) | `18.10` | `0.9958` | `+0.4241` / `+0.6152` |
| $C_3 = 8.00 \times 10^{14}$ | `M08_2.90M` (`Val = 3.9443`) | Có (`Test = 3.9331`) | `2,963,186` (`2.96M`) | `44,996,614` (`45.00M`) | `15.19` | `0.9971` | `+0.2470` / `+0.8835` |

#### b) Đối chiếu hệ số mũ quy luật mở rộng $(a, b)$ qua các cách ước lượng (trên $K = 3$ mức ngân sách, $\text{df} = 1$)

| Phương pháp ước lượng / Nguồn đối chiếu | Hệ số mũ tham số ($a$) | Sai số chuẩn $\text{SE}(a)$ | Hệ số mũ dữ liệu ($b$) | Sai số chuẩn $\text{SE}(b)$ | $R^2(N)$ / $R^2(D)$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Đỉnh Parabol 5 điểm vùng đáy (`Val`, $C = 6ND$ — Chính)** | **`0.5669`** | `±0.0247` | **`0.4331`** | `±0.0247` | `0.9981` / `0.9968` |
| Đỉnh Parabol toàn dải 6 điểm (`Val`, $C = 6ND$) | `0.5677` | `±0.0076` | `0.4323` | `±0.0076` | `0.9998` / `0.9997` |
| Cực tiểu thực nghiệm rời rạc (`Val`, $C = 6ND$) | `0.6576` | `±0.1886` | `0.3422` | `±0.1886` | `0.9240` / `0.7671` |
| Quy chiếu sang trục FLOPs chi tiết Phụ lục F (`Val`) | `0.6161` | `±0.0339` | `0.4713` | `±0.0214` | `0.9970` / `0.9979` |
| *Tham chiếu Hoffmann et al. (2022) — Bảng 2 (Approach 2)* | *`0.49`* | — | *`0.51`* | — | — |
| *Tham chiếu Kaplan et al. (2020) — Bảng 2* | *`0.73`* | — | *`0.27`* | — | — |

#### c) Kiểm tra độ nhạy hạt giống ngẫu nhiên tại vùng đáy $C_1$ (`Seed = 42` so với `Seed = 123`)

| Cấu hình mô hình | `Val Loss` (`Seed = 42`) | `Val Loss` (`Seed = 123`) | Độ lệch $|\Delta|$ | Trung bình hai hạt giống | Độ lệch chuẩn mẫu |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `M04_0.62M` (`D = 42.79M`) | `4.6464` | `4.6555` | `0.0091 nats` | `4.6510` | `0.0064` |
| `M05_1.01M` (`D = 26.44M`) | `4.5489` | `4.5589` | `0.0100 nats` | `4.5539` | `0.0071` |
| `M06_1.44M` (`D = 18.48M`) | `4.5541` | `4.5506` | `0.0035 nats` | `4.5524` | `0.0025` |

Chênh lệch trung bình giữa hai hạt giống ngẫu nhiên chỉ vào khoảng `0.0075 nats`, nhỏ hơn khoảng `70 – 90 lần` so với độ dốc hai sườn chữ U (`+0.51` đến `+0.68 nats` ở $C_1$). Đồng thời, tại phần đáy rất phẳng giữa `M05_1.01M` và `M06_1.44M` (chỉ cách nhau khoảng `0.005 nats`), thứ hạng rời rạc giữa hai mô hình sát đáy có thể đổi chỗ nhẹ khi đổi hạt giống, qua đó cho thấy việc dùng đỉnh nội suy của đường Parabol bậc hai (`~1.19M`, nằm ngay giữa `1.01M` và `1.44M`) hợp lý hơn so với việc chỉ dựa vào một điểm rời rạc đơn lẻ.

---

## 5. Phân tích trực quan chi tiết bốn biểu đồ thực nghiệm

Phần dưới đây giải thích cách đọc từng khung hình và phân tích ý nghĩa trực quan của các xu hướng quan sát được.

### 5.1. Biểu đồ 01 — Tổng quan dữ liệu, cơ cấu tham số và lưới thiết kế IsoFLOP

![Tổng quan dữ liệu WikiText-103, cơ cấu tham số và thiết kế 18 điểm IsoFLOP](./plots/01_dataset_and_architecture_overview.png)

- **Khung A (Trái) — Phân phối độ dài bài viết trên tập `Train` của `WikiText-103`:**
  - *Cách đọc:* Trục ngang biểu thị độ dài của mỗi bài viết tính bằng số BPE token (giới hạn hiển thị đến `15,000` token để dễ quan sát, các bài dài hơn được gom vào cột ngoài cùng bên phải); trục dọc là số lượng bài viết rơi vào từng khoảng độ dài.
  - *Nhận xét trực quan:* Phân phối có dạng lệch phải rõ rệt với trung vị `3,414` token (đường chấm cam) thấp hơn trung bình `4,585` token (đường nét đứt đỏ). Phần lớn bài viết Wikipedia dài từ hơn một nghìn đến gần chục nghìn token — tức dài gấp nhiều lần cửa sổ ngữ cảnh `256` token của mô hình. Đặc điểm này cho thấy dữ liệu huấn luyện là các văn bản bách khoa liền mạch thay vì từng câu ngắn rời rạc, đồng thời lý giải vì sao cần xáo trộn thứ tự bài viết trước khi cắt chuỗi để tránh việc những mô hình chạy ít bước chỉ đọc quanh quẩn một nhóm chủ đề đầu kho dữ liệu.

- **Khung B (Giữa) — Cơ cấu tham số theo quy mô mô hình:**
  - *Cách đọc:* Mỗi cột ứng với một trong 10 kiến trúc từ `M01 (0.20M)` đến `M11 (23.0M)`, quy về tổng `100%` tham số $N_{\text{total}}$. Phần màu xanh đậm bên dưới là tham số thuộc các khối Transformer (`Attention + FFN`), còn phần màu xanh nhạt phía trên là ma trận nhúng từ vựng dùng chung (`8,192 × d_model`).
  - *Nhận xét trực quan:* Có sự thay đổi rất lớn về tỷ trọng nội tại khi phóng to mô hình. Ở đầu nhỏ nhất (`M01_0.20M`), bảng tra từ vựng chiếm tới `96.5%` tổng tham số, khiến phần mạng xử lý ngữ cảnh thực chất chỉ chiếm `3.5%` (`7,056` tham số). Khi tăng kích thước mô hình sang phải, phần màu xanh đậm tăng dần lên `45.8%` ở `M08_2.90M` và đạt `84.0%` ở `M11_23.0M`. Hình ảnh này gợi ý hai điều quan trọng: thứ nhất, ở quy mô vài trăm nghìn tham số, năng lực suy luận ngữ cảnh của mô hình bị hạn chế mạnh bởi phần lõi Transformer quá mỏng; thứ hai, việc giữ nguyên cách tính gộp $N_{\text{total}}$ theo Phụ lục F của bài báo giúp phản ánh đầy đủ chi phí bộ nhớ và phép tính nhúng từ vựng ở quy mô nhỏ.

- **Khung C (Phải) — Thiết kế 18 điểm đồng ngân sách IsoFLOP trên hệ trục log–log:**
  - *Cách đọc:* Trục ngang là tổng số tham số $N_{\text{total}}$ (triệu tham số, thang log), trục dọc là số token huấn luyện $D$ (triệu token, thang log). Ba nhóm ký hiệu gồm chấm tròn xanh dương ($C_1$), ô vuông xanh cổ vịt ($C_2$) và hình thoi cam nâu ($C_3$).
  - *Nhận xét trực quan:* Sáu mô hình của mỗi mức ngân sách nằm thẳng hàng trên một đường chéo nét đứt dốc xuống từ trái qua phải, phản ánh trực quan phương trình $D = C / (6N)$: muốn tăng kích thước mô hình sang phải thì lượng dữ liệu học phải hạ xuống dưới theo tỷ lệ nghịch. Đường gạch chấm màu đỏ nằm ngang ở mức `135.0M` token biểu thị trần tối đa của một vòng dữ liệu (`1.0 Epoch`). Toàn bộ 18 điểm chạy đều nằm phía dưới đường trần này, trong đó ba điểm đầu trái của mỗi ngân sách chạm gần sát vạch đỏ (`97.0% – 99.0%` Epoch), cho thấy dải ngân sách từ $C_1$ đến $C_3$ đã khai thác gần tối đa dung lượng một vòng đọc của tập `WikiText-103`.

---

### 5.2. Biểu đồ 02 — Quỹ đạo hội tụ xuyên suốt quá trình huấn luyện

![Quỹ đạo hội tụ Validation Loss của toàn bộ 18 cấu hình trên 3 ngân sách](./plots/02_training_dynamics_all_curves.png)

- **Cách đọc chung cho cả ba khung ($C_1$ bên trái, $C_2$ ở giữa, $C_3$ bên phải):**
  - Trục ngang thể hiện phần trăm ngân sách tính toán đã tiêu thụ (`20% → 40% → 60% → 80% → 100%` tổng số bước của từng lượt chạy); trục dọc là sai số `Validation Cross-Entropy Loss` (`nats/token`). Đường màu cam tô đậm kèm ký hiệu ngôi sao (`★`) trong bảng chú giải là mô hình đạt sai số cuối chu kỳ thấp nhất ở mức ngân sách đó.

- **Nhận xét trực quan:**
  1. *Xu hướng hội tụ ổn định:* Cả 18 đường biểu diễn trong ba khung đều đi xuống liên tục qua từng mốc kiểm tra từ `20%` đến `100%`, không ghi nhận hiện tượng sai số bật tăng ngược ở cuối chu kỳ hay dao động thất thường. Điều này gợi ý rằng lịch giảm tốc độ học Cosine khớp đúng tổng số bước $S$ kết hợp cỡ mẻ `8,192` token hoạt động phù hợp trên toàn dải kiến trúc khảo sát.
  2. *Sự tách lớp của hai thái cực quá nhỏ và quá lớn:*
     - Các đường màu tím nằm cao hẳn ở phía trên (`M09_5.25M` tại $C_1$, `M10_10.0M` tại $C_2$, `M11_23.0M` tại $C_3$) đại diện cho các mô hình rất lớn nhưng chỉ có khoảng `620 – 732` bước cập nhật. Dù các đường này có độ dốc đi xuống khá nhanh, quỹ phép tính kết thúc quá sớm khiến chúng dừng lại ở mức sai số cao (`4.83 – 5.05 nats`).
     - Ngược lại, các đường màu xanh dương của mô hình nhỏ nhất mỗi nhóm (`M01_0.20M` ở $C_1$, `M03_0.45M` ở $C_2$, `M05_1.01M` ở $C_3$) khởi đầu ở mức vừa phải nhưng độ dốc thoải dần rất sớm — dù được học tới hơn `130 triệu` token, đường biểu diễn gần như đi ngang ở nửa cuối chu kỳ do hạn chế về dung lượng mạng.
  3. *Hiện tượng giao cắt giữa các đường học:* Ở khung $C_1$ và $C_2$, cấu hình thắng cuộc màu cam (`M05_1.01M` ở $C_1$, `M07_2.23M` ở $C_2$) tại thời điểm `20%` tiến độ đầu tiên vẫn có sai số cao hơn các mô hình nhỏ hơn (như `M04` hay `M05/M06`), nhưng từ mốc `40% – 60%` trở đi đã cắt xuống dưới và vươn lên dẫn đầu khi chạm mốc `100%`. Quan sát này minh họa rõ lý do không nên đánh giá sớm mô hình lớn khi chưa chạy hết lịch giảm tốc độ học, đồng thời cho thấy sự cân bằng chỉ bộc lộ đầy đủ ở cuối ngân sách.

---

### 5.3. Biểu đồ 03 — Mặt cắt IsoFLOP hình chữ U và ước lượng quy luật mở rộng

![Ba đường cong IsoFLOP hình chữ U và hồi quy tuyến tính tìm hệ số mở rộng a, b](./plots/03_isoflop_profiles_and_scaling_laws.png)

- **Khung A (Trái) — Các mặt cắt IsoFLOP hình chữ U:**
  - *Cách đọc:* Trục ngang là quy mô tham số $N_{\text{total}}$ (thang log), trục dọc là `Validation Loss` cuối cùng ở mốc `100%` ngân sách. Các điểm tròn/vuông/thoi nối bằng nét mảnh là kết quả thực đo của 18 mô hình; các đường cong nét đứt đậm là hàm Parabol bậc hai khớp qua vùng đáy; các ngôi sao (`★`) đánh dấu đỉnh cực tiểu $N_{\text{opt}}(C)$ của mỗi Parabol, được nối với nhau bởi đường chấm đen.
  - *Nhận xét trực quan:*
    - Cả ba mức ngân sách đều hình thành thung lũng chữ U rõ nét với điểm thấp nhất nằm hẳn bên trong khoảng khảo sát (hệ số xác định $R^2$ của ba đường Parabol đạt từ `0.9958` đến `0.9998`). Nhánh dốc lên bên trái phản ánh giới hạn dung lượng của mô hình nhỏ, còn nhánh dốc lên bên phải phản ánh tình trạng thiếu hụt dữ liệu ở mô hình lớn.
    - Khi ngân sách tính toán tăng từ $C_1 \to C_2 \to C_3$, toàn bộ thung lũng chữ U hạ thấp xuống dưới (sai số vùng đáy giảm từ `~4.55` xuống `~4.26` rồi `~3.97 nats`) và đồng thời dịch chuyển sang phải theo đường chấm đen: ước lượng $N_{\text{opt}}(C)$ tăng tuần tự từ **`1.19M` $\to$ `1.82M` $\to$ `2.96M` tham số**. Xu hướng dịch chuyển đều đặn này phù hợp với nhận định của bài báo gốc rằng khi có thêm ngân sách tính toán, kích thước mô hình tối ưu cần được nâng lên song hành cùng lượng dữ liệu.

- **Khung B (Giữa) và Khung C (Phải) — Xu hướng mở rộng $N_{\text{opt}}(C) \propto C^a$ và $D_{\text{opt}}(C) \propto C^b$:**
  - *Cách đọc:* Cả hai khung đều vẽ trên hệ trục log–log với trục ngang là ngân sách tính toán $C_{\text{proxy}} = 6ND$. Khung B biểu diễn tham số tối ưu $N_{\text{opt}}$ trên trục dọc; Khung C biểu diễn lượng token tối ưu $D_{\text{opt}}$ trên trục dọc. Các ngôi sao là ước lượng từ đỉnh Parabol, các chấm tròn nhạt là điểm cực tiểu rời rạc trực tiếp, đường liền đậm là đường thẳng hồi quy thực nghiệm, đặt cạnh hai đường tham chiếu gồm độ dốc Chinchilla (`a = 0.49, b = 0.51`, nét đứt xanh lá) và độ dốc Kaplan 2020 (`a = 0.73, b = 0.27`, đường chấm đỏ).
  - *Nhận xét trực quan:*
    - Ba ngôi sao từ đỉnh Parabol xếp khá thẳng hàng trên thang log–log (`R² = 0.9981` cho $N_{\text{opt}}$ và `R² = 0.9968` cho $D_{\text{opt}}$). Trong khi đó, nếu chỉ nhìn các chấm tròn rời rạc ở Khung C, lượng token tại $C_1$ và $C_2$ gần như đứng yên quanh mức `26.4M – 26.9M` do khoảng cách bậc thang giữa các kiến trúc mô hình có sẵn; phép nội suy Parabol đã giúp làm mượt hiệu ứng bậc thang này để cho thấy xu hướng tăng liên tục của $D_{\text{opt}}$ (`22.4M → 33.0M → 45.0M` token).
    - So sánh độ nghiêng của các đường thẳng, đường hồi quy thực nghiệm (`a = 0.567, b = 0.433`) nằm gần với đường tham chiếu cân bằng của Chinchilla hơn đáng kể so với đường dốc thiên về tham số của Kaplan 2020, gợi ý rằng việc tăng đồng thời cả mô hình lẫn dữ liệu mang lại hiệu quả tốt hơn trong phạm vi khảo sát.
    - Tuy vậy, có thể nhận thấy độ dốc thực nghiệm của tham số (`a ≈ 0.57`) vẫn nhỉnh hơn một chút so với độ dốc của dữ liệu (`b ≈ 0.43`). Sự chênh nhẹ này có thể bắt nguồn từ hai nguyên nhân thực tế: (1) ở quy mô vài triệu tham số, mỗi khi nâng kích thước mô hình, phần tham số tăng thêm chủ yếu bổ sung vào các tầng Transformer thực chất (như đã thấy ở Biểu đồ 01B) nên lợi ích giảm sai số trên mỗi tham số tăng thêm khá rõ, và (2) phép hồi quy tuyến tính hiện chỉ đi qua $K = 3$ mức ngân sách (tương ứng `1` bậc tự do thống kê), do đó cặp hệ số $(a, b)$ thu được nên được hiểu như một chỉ báo xu hướng thực nghiệm ở quy mô nhỏ hơn là hằng số ngoại suy sang quy mô lớn.

---

### 5.4. Biểu đồ 04 — Kiểm chứng độc lập trên tập `Held-out Test` và góc nhìn tỷ lệ $D / N$

![Kiểm chứng Validation vs Held-out Test, so sánh Perplexity tại C3 và tác động của tỷ lệ D/N](./plots/04_newcomer_intuitive_summary_and_test_check.png)

- **Khung A (Trái) — Đối chiếu độc lập giữa `Validation Loss` và `Held-out Test Loss`:**
  - *Cách đọc:* Mỗi điểm đại diện cho một trong 18 mô hình đã huấn luyện, với hoành độ là sai số trên tập `Validation` và tung độ là sai số đo độc lập một lần cuối trên tập `Held-out Test`. Đường nét đứt chéo là đường tương đương $y = x$.
  - *Nhận xét trực quan:* Cả 18 điểm thuộc ba mức ngân sách đều nằm bám dọc sát đường chéo $y = x$, với hệ số tương quan tuyến tính `Pearson r = 0.9997` và tương quan hạng `Spearman ρ = 0.9979`. Tại cả ba mức ngân sách $C_1, C_2, C_3$, mô hình được chọn từ tập `Validation` đều trùng khớp với mô hình có sai số thấp nhất trên tập `Test`. Điều này gợi ý rằng các đường cong hình chữ U thu được phản ánh năng lực tổng quát hóa thực tế trên văn bản mới chứ không phải kết quả ăn may cục bộ trên tập kiểm định.

- **Khung B (Giữa) — So sánh trực diện `Held-out Test Perplexity` của 6 mô hình tại cùng ngân sách $C_3 = 8.00 \times 10^{14}$:**
  - *Cách đọc:* Sáu cột biểu thị độ bối rối `Perplexity` trên tập `Test` (số càng nhỏ mô hình dự đoán càng tốt) của 6 mô hình tiêu tốn cùng một lượng tính toán $C_3$, sắp xếp theo quy mô mô hình tăng dần từ trái sang phải. Cột màu xanh lá là mô hình tối ưu được chọn trước từ tập `Validation` (`M08 2.90M`), cột màu đỏ là mô hình lớn nhất nhóm (`M11 23.0M`).
  - *Nhận xét trực quan:* Biểu đồ mang lại hình ảnh rất trực quan cho người mới về cái giá của việc phân bổ lệch ngân sách:
    - Ở đầu trái, mô hình `M05 1.01M` dù được đọc tới `132.2M` token vẫn dừng ở mức độ bối rối `65.1`.
    - Khi tăng dần kích thước mô hình để đổi lấy mức dữ liệu vừa phải hơn, độ bối rối hạ xuống `58.2` (`M06`), `52.0` (`M07`) và đạt mức thấp nhất **`51.1`** tại `M08 2.90M` (học `45.9M` token).
    - Nhưng khi tiếp tục đẩy kích thước mô hình lên `M09 5.25M` (`25.4M` token), độ bối rối tăng ngược lên `57.9`; đặc biệt tới mô hình lớn nhất `M11 23.0M` (chỉ còn đủ ngân sách đọc `5.8M` token), độ bối rối vọt lên tới **`126.4`** — cao hơn gấp đôi so với mô hình cân bằng `2.90M` dù tiêu tốn cùng một lượng phép tính GPU.

- **Khung C (Phải) — Mức phạt sai số theo tỷ lệ số token trên mỗi tham số ($D / N_{\text{total}}$):**
  - *Cách đọc:* Trục ngang là tỷ lệ $D / N_{\text{total}}$ (trung bình mỗi tham số được học bao nhiêu token, vẽ theo thang log từ dưới `1x` đến trên `600x`); trục dọc là độ chênh sai số $\Delta L_{\text{val}} = L_{\text{val}} - \min L_{\text{val}}$ so với mô hình tốt nhất của từng ngân sách (điểm chạm mức `0.0` là điểm tốt nhất thực đo của ngân sách đó). Dải nền màu xanh nhạt đánh dấu vùng tỷ lệ `15 – 50 token/tham số`.
  - *Nhận xét trực quan:* Ở Khung 03A trước đó, ba đường chữ U nằm lệch nhau vì vẽ theo tổng số tham số $N$; nhưng khi chuyển trục ngang sang tỷ lệ $D / N_{\text{total}}$ tại Khung 04C, cả ba đường cong của $C_1, C_2, C_3$ có xu hướng chụm lại chung một vùng đáy nằm quanh khoảng **`12 – 30 token/tham số`** (tỷ lệ ước lượng tại đỉnh Parabol của ba ngân sách lần lượt là `18.8`, `18.1` và `15.2 token/tham số`, khá gần với con số tham chiếu `~20 token/tham số` thường được nhắc tới từ bài báo Chinchilla). Khi tỷ lệ này tụt xuống dưới `5 token/tham số` (bên trái dải xanh) hoặc vượt quá `100 token/tham số` (bên phải dải xanh), sai số kiểm định trên cả ba ngân sách đều dốc lên rõ rệt thêm từ `+0.2` đến gần `+0.9 nats`. Góc nhìn này cung cấp một kinh nghiệm thực hành đơn giản: khi tự huấn luyện mô hình ngôn ngữ nhỏ dưới ngân sách giới hạn, việc giữ tỷ lệ token trên mỗi tham số ở mức vài chục thường an toàn hơn nhiều so với việc dùng mô hình quá lớn mà mỗi tham số chưa được học nổi `1 – 2` token.

---

## 6. Lưu ý về phạm vi và giới hạn thực nghiệm

Để việc diễn giải kết quả giữ đúng tinh thần khách quan khoa học, cần lưu ý rõ bốn giới hạn của thực nghiệm quy mô một GPU này:

1. **Quy mô tính toán nhỏ hơn nhiều bậc so với bài báo gốc:** Thực nghiệm khảo sát dải ngân sách $1.60 \times 10^{14} \to 8.00 \times 10^{14}$ FLOPs (mô hình từ `0.20M` đến `22.95M` tham số) để phù hợp với một GPU Tesla T4 và trần một vòng dữ liệu `WikiText-103` (`135.03M` token), nhỏ hơn khoảng $10^4 - 10^9$ lần so với quy mô siêu máy tính TPU trong Hoffmann et al. (2022).
2. **Ảnh hưởng của ma trận nhúng từ vựng ở quy mô nhỏ:** Với từ điển `8,192` token, lớp nhúng chiếm tỷ trọng lớn trong $N_{\text{total}}$ ở các mô hình quanh ngưỡng `0.2M – 1.5M` tham số, làm thay đổi nhẹ tương quan giữa $N_{\text{total}}$ và chi phí tính toán từng lớp so với các mô hình hàng tỷ tham số (nơi tỷ trọng lớp nhúng không đáng kể).
3. **Số lượng mức ngân sách hồi quy ($K = 3$):** Đường thẳng ước lượng hệ số mũ $(a, b)$ được khớp qua 3 điểm đáy ngân sách (`1` bậc tự do thống kê), phù hợp để kiểm tra xu hướng định tính (so sánh hướng cân bằng với hướng dồn hết vào tham số) nhưng khoảng tin cậy thống kê còn rộng nếu xét tiêu chuẩn ngoại suy xa.
4. **Phạm vi miền văn bản:** Dữ liệu `WikiText-103` chỉ bao gồm các bài viết bách khoa tiếng Anh chọn lọc; tỷ lệ tối ưu $D/N$ có thể xê dịch khi chuyển sang dữ liệu mã nguồn lập trình, đa ngôn ngữ hoặc dữ liệu web nhiễu hơn.

---

## 7. Hướng dẫn chạy lại thực nghiệm (Reproduction)

1. Tải tệp `03_isoflop_training.ipynb` lên **Google Colab** và chọn phần cứng `Runtime` -> `Change runtime type` -> **`T4 GPU`**.
2. Kết nối Google Drive khi được hỏi. Nếu thư mục `/content/drive/MyDrive/BAIBAO2_CHINCHILLA/shared_data_v8192/` đã có sẵn dữ liệu nhị phân và bộ tách từ `bpe_wikitext103_v8192.json` từ Giai đoạn 01–02, notebook sẽ nạp trực tiếp lên VRAM trong khoảng `11 giây`; nếu chạy độc lập từ đầu, notebook sẽ tự động tải `Salesforce/wikitext` (`wikitext-103-raw-v1`), huấn luyện bộ tách từ và đóng gói tệp nhị phân.
3. Chọn `Runtime` -> `Run all`. Hệ thống có cơ chế tự động lưu tiến độ sau mỗi lượt chạy (và lưu tạm mỗi `4,000` bước cho các lượt dài) kèm kiểm tra mã định danh `CONFIG_FINGERPRINT`; toàn bộ 18 tệp `.pt`, 4 biểu đồ `.png` và các bảng `.csv`/`.json` sẽ được xuất đầy đủ vào thư mục `03_isoflop/`.
