# Giai đoạn 04: Giao diện Trình chiếu Kết quả và Thực nghiệm Suy luận (`04_app`)

Ứng dụng trình chiếu kết quả thực nghiệm **IsoFLOP Profiles** (Hoffmann et al., 2022), hiển thị trực tiếp ảnh tĩnh `.png` gốc từ Google Colab và nạp sẵn **18 tệp trọng số PyTorch (`.pt`)** lên bộ nhớ kèm hỗ trợ dịch song ngữ **Việt – Anh** thời gian thực.

---

## 1. Cấu trúc thư mục

```text
04_app/
├── README_04.md             # Hướng dẫn cài đặt và sử dụng ứng dụng trình chiếu
├── app.py                   # Máy chủ Flask phục vụ giao diện, ảnh gốc và API suy luận / dịch thuật
├── model_engine.py          # Bộ nạp sẵn 18 mô hình .pt kèm KV-Cache suy luận thời gian thực
├── translator.py            # Bộ dịch song ngữ Việt <-> Anh kèm chuẩn hóa ký hiệu WikiText-103
├── translation_cache.json   # Bộ nhớ đệm lưu tự động các câu đã dịch
├── templates/
│   └── index.html           # Bố cục 4 trang chính & 3 chế độ thực nghiệm suy luận
└── static/
    ├── styles.css           # Tông nâu trầm trung tính, cỡ chữ lớn 20px+, không hiệu ứng động
    └── app.js               # Điều khiển tương tác real-time và dịch tự động Việt - Anh
```

---

## 2. Chức năng chi tiết

1. **`Tổng quan kết quả`:** Hiển thị 4 chỉ số thực nghiệm chính và bảng tóm tắt 3 mặt cắt đồng ngân sách ($C_1, C_2, C_3$; ký hiệu `★` đánh dấu 3 mô hình tối ưu thực đo).
2. **`Biểu đồ thực nghiệm`:** Hiển thị nguyên bản 4 tệp ảnh `.png` xuất từ Google Colab; bấm trực tiếp vào ảnh để mở toàn màn hình ở tab riêng.
3. **`Bảng số liệu 18 cấu hình`:** Xem riêng từng nhóm 6 mô hình theo ngân sách ($C_3, C_2, C_1$), kiểm tra `Seed 42 vs Seed 123` hoặc toàn bộ 18 cấu hình xếp theo `Validation Loss` tốt nhất.
4. **`Thực nghiệm suy luận` (chia 3 phần độc lập, có ô dịch tự động Việt $\leftrightarrow$ Anh):**
   - **`1. Dự đoán token tiếp theo` (*Next Token Prediction*):** Chọn bất kỳ mô hình nào, nhập từ 1 từ trở lên để xem `Top-5` token xác suất cao nhất theo thời gian thực (`~20 ms`), nhấn chọn token để nối vào câu và quan sát xác suất thay đổi ngay sau mỗi bước.
   - **`2. Đấu trường mô hình` (*Model Arena*):** Chạy đồng thời đầy đủ **6 mô hình** của một ngân sách (hoặc **cả 18 mô hình**), tự động sắp xếp từ `Loss` / `Perplexity` tốt nhất xuống thấp nhất, đo thời gian phản hồi và dịch đáp án sinh tiếp sang Tiếng Việt.
   - **`3. Đánh giá văn bản` (*Text Evaluator*):** Chấm điểm một đoạn văn có sẵn, tô màu các token có `Loss` thấp / trung bình / cao và nhấn vào từng token để xem xác suất cùng thứ hạng mô hình đã gán.

---

## 3. Khởi chạy

```bash
cd 04_app
python app.py
```

Trình duyệt sẽ mở tự động tại `http://127.0.0.1:5050`.
