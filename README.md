# MRI Brain Tumor Diagnosis API

Hệ thống AI hỗ trợ chẩn đoán khối u não từ ảnh chụp cộng hưởng từ (MRI) sử dụng mô hình học sâu (ResNet) kết hợp cùng AI sinh tạo (Gemini) để đưa ra báo cáo y khoa tự động.

## Cài đặt dự án

### 1. Clone dự án và cài đặt thư viện
```bash
git clone https://github.com/your-username/MRIteam.git
cd MRIteam
pip install -r requirements.txt
```

### 2. Cài đặt API Key
Tạo một file `.env` ở thư mục gốc (ngang hàng với `main.py`) dựa trên file `.env.example`:
```bash
cp .env.example .env
```
Mở file `.env` và điền API Key của Google Gemini vào:
```env
GEMINI_API_KEY=your_real_api_key_here
```

### 3. Tải Mô hình AI
Vì mô hình AI nặng khoảng 300MB, nó không được đính kèm trực tiếp trên GitHub. Bạn có 2 cách để tải:

**Cách 1: Tải tự động bằng Script (Khuyên dùng)**
Chạy các lệnh sau để tải mô hình từ Google Drive và đặt vào đúng thư mục:
```bash
pip install gdown
python download_model.py
```

**Cách 2: Tải thủ công**
1. Tải file mô hình tại đây: **[Google Drive Link](https://drive.google.com/file/d/1JzNR-90JGLO8ddgqxHMUUwoIXoQ_AuU6/view?usp=sharing)**
2. Đặt file vừa tải vào thư mục `models/` với tên `brain_tumor_resnet_final_fixed.keras`.

*(Thư mục `models/` phải có cấu trúc như sau)*:
```
MRIteam/
├── models/
│   └── brain_tumor_resnet_final_fixed.keras
├── main.py
...
```

### 4. Khởi chạy Server
Chạy lệnh sau để khởi động API:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
API sẽ hoạt động tại: `http://localhost:8000`

## Hướng dẫn huấn luyện lại mô hình (Dành cho Developer)

Nếu bạn muốn tự huấn luyện lại mô hình từ đầu, hãy làm theo các bước sau:

### 1. Chuẩn bị dữ liệu
Tải bộ dữ liệu hình ảnh MRI và giải nén vào thư mục `archive/` ở thư mục gốc của dự án. Cấu trúc phải như sau:
```text
MRIteam/
├── archive/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
...
```

### 2. Huấn luyện mô hình cơ sở
Chạy script sau để bắt đầu quá trình huấn luyện bằng ResNet50:
```bash
python train_resnet_v2.py
```
*(Quá trình này sẽ sinh ra file `models/brain_tumor_resnet_final.h5`)*

### 3. Chuyển đổi và sửa lỗi mô hình (Quan trọng)
Để mô hình hoạt động tương thích với Grad-CAM trên máy chủ web, bạn BẮT BUỘC phải chạy script này để tạo ra bản `_fixed.keras`:
```bash
python convert_model.py
```

### 4. Học tăng cường (Active Learning) - Tùy chọn
Nếu bạn có thư mục `hard_examples/` chứa dữ liệu phản hồi từ bác sĩ, bạn có thể chạy file sau để AI học thêm từ các ca khó:
```bash
python fine_tune_active_learning.py
```
