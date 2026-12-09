# Phân Tích Cảm Xúc Đánh Giá Trang Phục Nữ (Sentiment Analysis)

**Tiểu luận cuối kỳ môn Nhập môn Học máy**  
* **Sinh viên thực hiện:** Lê Thị Kim Oanh  
* **Lớp:** SPTinK46  

---

## 1. Giới thiệu đề tài
Dự án xây dựng quy trình học máy (Machine Learning) phân loại cảm xúc đánh giá của khách hàng trên sàn thương mại điện tử thành hai nhóm **Tích cực (Positive)** và **Tiêu cực (Negative)**, đồng thời triển khai thành ứng dụng web **SentiLens** cho phép nhập nhận xét thực tế và đối chiếu kết quả dự đoán giữa các mô hình.

* **Bộ dữ liệu:** *Women's E-Commerce Clothing Reviews* (loại bỏ đánh giá trung tính 3 sao; gán nhãn nhị phân `0` cho 1–2 sao và `1` cho 4–5 sao).
* **Tiền xử lý & Trích xuất đặc trưng:** Làm sạch văn bản (giữ nguyên các từ phủ định như *not, no, never*), chia tập huấn luyện/kiểm tra theo tỷ lệ **80/20** phân tầng, trích xuất đặc trưng bằng **TF-IDF** (`ngram_range=(1, 2)`, `max_features=10000`).
* **Các mô hình huấn luyện & so sánh** (đối chiếu giữa tham số mặc định và cấu hình cân bằng trọng số lớp `class_weight="balanced"`):
  1. Multinomial Naive Bayes
  2. Logistic Regression
  3. Linear Support Vector Machine (LinearSVC kết hợp hiệu chuẩn xác suất CalibratedClassifierCV)
  4. Random Forest Classifier

---

## 2. Cấu trúc kho lưu trữ

| Tên tệp | Mô tả chức năng |
| :--- | :--- |
| `codetieuluan.ipynb` | Notebook Google Colab chứa toàn bộ mã nguồn tiền xử lý, huấn luyện, đánh giá chỉ số và vẽ biểu đồ. |
| `Womens Clothing E-Commerce Reviews.csv` | Bộ dữ liệu gốc dùng cho quá trình huấn luyện và kiểm thử. |
| `web.py` | Mã nguồn chính của ứng dụng web Flask (SentiLens). |
| `index.html` | Giao diện trang web nhập đánh giá và hiển thị kết quả phân tích. |
| `style.css` | Tệp định dạng giao diện người dùng. |
| `tfidf_vectorizer.pkl` | Bộ trích xuất đặc trưng TF-IDF đã huấn luyện. |
| `sentiment_models.pkl` | Bộ 4 mô hình phân loại cảm xúc đã huấn luyện và đóng gói. |
| `requirements.txt` | Danh sách các thư viện Python cần thiết để chạy ứng dụng web. |

---

## 3. Hướng dẫn cài đặt và chạy ứng dụng Web (SentiLens)

1. **Tải mã nguồn về máy:** Bấm nút **Code** (màu xanh lá) → chọn **Download ZIP** và giải nén thư mục.
2. **Cài đặt thư viện cần thiết:** Mở Terminal/Command Prompt tại thư mục vừa giải nén và chạy lệnh:
   ```bash
   pip install -r requirements.txt
3. Khởi chạy máy chủ web
   ```bash
    python web.py
