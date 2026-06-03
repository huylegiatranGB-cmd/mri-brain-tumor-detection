import os
import gdown

# ID của file trên Google Drive
FILE_ID = "1JzNR-90JGLO8ddgqxHMUUwoIXoQ_AuU6"
# URL để tải trực tiếp từ gdown
URL = f"https://drive.google.com/uc?id={FILE_ID}"

# Thư mục đích và tên file
DEST_DIR = "models"
DEST_FILE = os.path.join(DEST_DIR, "brain_tumor_resnet_final_fixed.keras")

def download_model():
    # Tạo thư mục models/ nếu chưa có
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)
        print(f"Đã tạo thư mục: {DEST_DIR}/")

    # Kiểm tra xem file đã tồn tại chưa để tránh tải lại
    if os.path.exists(DEST_FILE):
        print(f"Mô hình đã tồn tại ở: {DEST_FILE}")
        print("Không cần tải lại!")
        return

    print("Bắt đầu tải mô hình từ Google Drive (~300MB)...")
    print("Vui lòng đợi vài phút tùy thuộc vào tốc độ mạng của bạn.")
    
    try:
        gdown.download(URL, DEST_FILE, quiet=False)
        print("\nTải mô hình thành công!")
    except Exception as e:
        print(f"\nLỗi khi tải mô hình: {e}")
        print("Vui lòng thử tải thủ công theo link trong README.md")

if __name__ == "__main__":
    download_model()
