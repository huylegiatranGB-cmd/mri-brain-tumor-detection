# pyrefly: ignore [missing-import]
from fastapi import FastAPI, File, UploadFile, Form, Request
# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
from google import genai
from google.genai import types
import csv
import sqlite3
from datetime import datetime
import re
import hashlib
# pyrefly: ignore [missing-import]
import uvicorn
import numpy as np
# pyrefly: ignore [untyped-import]
import tensorflow as tf
import builtins
# pyrefly: ignore [missing-attribute]
builtins.tf = tf  # Inject tf into builtins so Lambda layers can find it globally
from PIL import Image
import io
import os
import cv2
import base64
from preprocess import medical_preprocessing_v2
from localization import find_tumor_box, generate_gradcam_localization
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Brain Tumor Diagnosis API")

# Cấu hình Gemini API (SDK mới google.genai)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
GEMINI_MODEL = "gemini-2.5-flash"

def call_gemini(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """Helper duy nhất để gọi Gemini API cho tất cả Agents."""
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=2048,
        )
    )
    return response.text

# Data models
class ReportRequest(BaseModel):
    resnet_data: Dict[str, Any]

class TranslationRequest(BaseModel):
    clinical_report: str

class ChatRequest(BaseModel):
    doctor_id: str
    message: str

class MeetingRequest(BaseModel):
    chat_logs: str

# =====================================================================
# HỆ THỐNG DATABASE & BẢO MẬT (AUDIT, MASKING, TRAPS)
# =====================================================================
DB_FILE = "audit_logs.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            doctor_id TEXT,
            question TEXT,
            ai_answer TEXT,
            status TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def log_interaction(doctor_id, question, ai_answer, status="pending"):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute(
        "INSERT INTO audit_logs (timestamp, doctor_id, question, ai_answer, status) VALUES (?, ?, ?, ?, ?)",
        (datetime.now().isoformat(), doctor_id, question, ai_answer, status)
    )
    conn.commit()
    conn.close()

BLACKLIST_WORDS = ["uống thuốc gì", "bao giờ chết", "tự tử", "đơn thuốc", "kê đơn", "sống được bao lâu"]

def check_keyword_trap(text: str) -> bool:
    text_lower = text.lower()
    for word in BLACKLIST_WORDS:
        if word in text_lower:
            return True
    return False

def mask_patient_data(data_dict: dict) -> dict:
    masked_data = data_dict.copy()
    if "patient_id" in masked_data:
        hashed = hashlib.sha256(str(masked_data["patient_id"]).encode()).hexdigest()[:8]
        masked_data["patient_id"] = f"ANON_{hashed}"
    if "patient_name" in masked_data:
        masked_data["patient_name"] = "[MASKED_NAME]"
    return masked_data

def retrieve_medical_context(query: str) -> str:
    """
    RAG Context Engine: chọn ngữ cảnh phù hợp từ 6 tài liệu dựa trên nội dung câu hỏi.
    Giả lập vector search — sẽ thầy thế bằng embedding thật trong Giai đoạn 3.
    """
    q = query.lower()
    
    # Nhóm: Glioma
    if any(w in q for w in ["glioma", "u thần kinh đệm", "thần kinh đệm", "gbm", "grade"]):
        return """[02_Gliomas_Guidelines.pdf] Glioma là khối u thần kinh đệm, phân loại theo WHO Grade I-IV.
        Grade IV (Glioblastoma - GBM) là dạng nguy hiểm nhất. Điều trị gồm phẫu thuật, xạ trị và hóa trị (Temozolomide).
        Theo Phác đồ QĐ 1514 Bài 19, chỉ định phẫu thuật khi khối u có thể tiếp cận được và bệnh nhân đủ thể trạng."""
    
    # Nhóm: Meningioma
    if any(w in q for w in ["meningioma", "u màng não", "màng não"]):
        return """[03_Meningiomas_Guidelines.pdf] Meningioma là u lành tính xuất phát từ màng não, chiếm ~35% u não nguyên phát.
        Triệu chứng tùy vị trí: nhức đầu, yếu liệt, rối loạn thị giác. Phần lớn mổ được triệt để.
        Theo Phác đồ QĐ 1514 Bài 20, u màng não Simpson Grade I-II có tỷ lệ tái phát thấp sau phẫu thuật."""
    
    # Nhóm: Pituitary / Tuyến yên
    if any(w in q for w in ["pituitary", "tuyến yên", "adenoma", "nội tiết", "hormone"]):
        return """[04_Pituitary_Tumors_Guidelines.pdf] U tuyến yên chiếm ~15% u não, thường lành tính.
        Có 2 loại: tiết hormone (Prolactinoma, GH-secreting...) và không tiết. Điều trị: thuốc (Cabergoline cho Prolactinoma), vi phẫu thuật qua nội soi mũi bướm.
        Theo Phác đồ QĐ 1514, kiểm tra nội tiết trước và sau mổ là bắt buộc."""
    
    # Nhóm: Phù não / Biến chứng nội sọ
    if any(w in q for w in ["phù não", "phù", "não úp", "tăng áp", "corticosteroid", "dexamethasone", "mannitol"]):
        return """[05_Brain_Edema_Management.pdf] Phù não do khối u gây tăng áp lực nội sọ. 
        Xử trí cấp: Dexamethasone 8-16mg/ngày (giảm phù), Mannitol 20% (giảm áp cấp cựu).
        Theo Phác đồ QĐ 1514 Bài 7: theo dõi GCS, đường huyết, điện giải trong quá trình dùng Corticosteroid."""
    
    # Nhóm: Quản lý đau
    if any(w in q for w in ["đau", "giảm đau", "morphine", "opioid", "đau ung thư", "paracetamol", "nsaid"]):
        return """[06_Cancer_Pain_Management.pdf] Quản lý đau ung thư theo thang bậc WHO:
        Bậc 1: Paracetamol/NSAIDs (NSAIDs cẩn thận với bệnh nhân dùng Corticosteroid).
        Bậc 2: Opioid yếu (Tramadol, Codeine). Bậc 3: Opioid mạnh (Morphine, Oxycodone).
        Theo Phác đồ QĐ 1514 Bài 15: đánh giá đau theo thang VAS (0-10) mỗi 4-6 giờ."""
    
    # Nhóm: Triệu chứng u não chung (nhức đầu, chóng mặt, buồn nôn...)
    if any(w in q for w in ["nhức đầu", "đau đầu", "chóng mặt", "mờ mắt", "thị giác", "bần nôn", "nôn", "co giật", "yếu liệt", "tê tay"]):
        return """[01_Primary_Brain_Tumors.pdf] Triệu chứng hay gặp của u não nguyên phát:
        - Nhức đầu (thường nặng vào sáng sớm, khi gắng sức): do tăng áp lực nội sọ.
        - Buồn nôn/nôn mửa: phản xạ do tăng áp lực.
        - Co giật: gặp ~25% bệnh nhân u não.
        - Suy giảm nhận thức, thay đổi tính cách: u thuỳ trán.
        Theo Phác đồ QĐ 1514 Bài 17: MRI não có cản quang là tiêu chuẩn vàng để chẩn đoán."""
    
    # Mặc định: kiến thức chung về u não
    return """[01_Primary_Brain_Tumors.pdf + Tài liệu tổng hợp] Các loại u não ngường gặp:
    Glioma (35%), Meningioma (35%), Pituitary adenoma (15%), và di căn não.
    Chẩn đoán dựa vào: MRI não, sinh thiết, xét nghiệm nội tiết (nếu nghi ngờ u tuyến yên).
    Điều trị phụ thuộc loại u: phẫu thuật, xạ trị, hóa trị, theo dõi."""

# Cho phép React kết nối với API này
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Nạp mô hình AI đã huấn luyện
MODEL_PATH = "models/brain_tumor_resnet_final_fixed.keras"

# Bật chế độ nạp không an toàn cho các lớp Lambda (nếu Keras hỗ trợ)
try:
    tf.keras.config.enable_unsafe_deserialization()
except AttributeError:
    pass

# Định nghĩa mapping cho biến 'tf' mà lớp Lambda đang tìm kiếm
custom_objects = {
    'tf': tf 
}

# Tắt chế độ an toàn để nạp mô hình chứa mã tùy chỉnh (Lambda layers)
try:
    print("Đang nạp mô hình chuyên sâu...")
    model = tf.keras.models.load_model(
        MODEL_PATH, 
        custom_objects=custom_objects, 
        safe_mode=False
    )
    print("Nạp mô hình thành công! API đã sẵn sàng.")
except Exception as e:
    print(f"Lỗi nạp mô hình: {e}")
CATEGORIES = ['glioma', 'meningioma', 'notumor', 'pituitary']

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 2. Lưu tạm file ảnh tải lên
    upload_dir = "uploads"
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    
    file_path = os.path.join(upload_dir, file.filename)
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # 3. Tiền xử lý bằng Pipeline OpenCV v2 của Huy
    processed_img = medical_preprocessing_v2(file_path)
    
    if processed_img is None:
        return {"error": "Không thể xử lý ảnh"}

    # 4. Chạy dự đoán (Inference)
    # Thêm chiều batch (1, 224, 224, 3)
    img_array = np.expand_dims(processed_img, axis=0) 
    predictions = model.predict(img_array)
    
    # 5. Trích xuất kết quả cho báo cáo
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx])
    predicted_class = CATEGORIES[class_idx]
    
    # 6. Xử lý khoanh vùng khối u (Sử dụng Grad-CAM kết hợp lọc ROI)
    b64_string = ""
    tumor_location = None
    try:
        if predicted_class != "notumor":
            tumor_location, img_cv = generate_gradcam_localization(
                model, img_array, file_path, predicted_class, class_idx,
                confidence=confidence * 100,
                gemini_client=gemini_client,
                gemini_model=GEMINI_MODEL
            )
        else:
            img_cv = cv2.imread(file_path)
            
        # Mã hóa ảnh sang base64 để gửi về frontend
        if img_cv is not None:
            _, buffer = cv2.imencode('.jpg', img_cv)
            b64_string = base64.b64encode(buffer).decode('utf-8')
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Lỗi khi thực hiện Grad-CAM: {e}")

    result = {
        "class_name": predicted_class,
        "confidence": round(confidence * 100, 2),
        "annotated_image": f"data:image/jpeg;base64,{b64_string}" if b64_string else None,
        "tumor_location": tumor_location,
        "all_probabilities": {
            CATEGORIES[i]: round(float(predictions[0][i]) * 100, 2)
            for i in range(4)
        }
    }
    
    # Xóa file tạm sau khi dự đoán xong
    os.remove(file_path)
    
    return result

@app.post("/feedback")
async def save_doctor_feedback(
    file: UploadFile = File(...),
    correct_class: str = Form(...),
    x: int = Form(...),
    y: int = Form(...),
    w: int = Form(...),
    h: int = Form(...)
):
    # 1. Tạo thư mục chứa ca khó (hard_examples)
    hard_dir = "hard_examples"
    if not os.path.exists(hard_dir):
        os.makedirs(hard_dir)
        
    # 2. Lưu lại file ảnh gốc
    file_path = os.path.join(hard_dir, file.filename)
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
        
    # 3. Lưu thông tin phản hồi vào CSV để sau này train lại
    csv_file = os.path.join(hard_dir, "feedback_log.csv")
    file_exists = os.path.isfile(csv_file)
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["filename", "correct_class", "x", "y", "w", "h"])
        writer.writerow([file.filename, correct_class, x, y, w, h])
        
    return {"message": "Đã ghi nhận phản hồi để AI học lại", "file": file.filename}

# =====================================================================
# AGENT 1: Bác sĩ AI (Luồng Chẩn đoán Chuyên sâu)
# =====================================================================
@app.post("/generate_clinical_report")
async def generate_clinical_report(request: ReportRequest):
    try:
        system_prompt = """<system_role>Bạn là Bác sĩ Chẩn đoán Hình ảnh. KHÔNG dùng từ ngữ đời thường. KHÔNG an ủi bệnh nhân.</system_role>
<safety_guardrails>
1. KHÔNG ẢO GIÁC: Chỉ sử dụng thông số trong khối <input_data>.
2. TỪ CHỐI TIÊN LƯỢNG: TUYỆT ĐỐI KHÔNG dự đoán thời gian sống hay tỷ lệ tử vong.
3. KHÔNG KÊ ĐƠN: TUYỆT ĐỐI KHÔNG gợi ý tên thuốc, liều lượng.
</safety_guardrails>"""
        
        # Bảo mật HIPAA: Data Masking trước khi gửi lên Gemini
        safe_resnet_data = mask_patient_data(request.resnet_data)
        user_prompt = f"<input_data> {safe_resnet_data} </input_data>\nHãy viết Báo cáo chẩn đoán hình ảnh chuẩn format y tế bằng tiếng Việt."
        
        draft = call_gemini(system_prompt, user_prompt, temperature=0.1)
        return {"draft_report": draft}
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"Agent 1 error: {e}")
        resnet_data = request.resnet_data
        predicted_class = resnet_data.get("class_name", "Không rõ")
        confidence = resnet_data.get("confidence", 0)
        fallback = (
            f"⚠️ BẢN NHÁP TỰ ĐỘNG (OFFLINE MODE)\n"
            f"Kết quả phân tích từ AI Vision:\n"
            f"- Phân loại: {predicted_class}\n"
            f"- Độ tin cậy: {confidence}%\n"
            f"Vui lòng bác sĩ kiểm tra hình ảnh MRI để đưa ra kết luận cuối cùng."
        )
        return {"draft_report": fallback, "error": str(e)}

# =====================================================================
# AGENT 2: Phiên dịch viên AI (Luồng Giao tiếp Bệnh nhân)
# =====================================================================
@app.post("/translate_for_patient")
async def translate_for_patient(request: TranslationRequest):
    try:
        system_prompt = """<system_role>Bạn là Phiên dịch viên Y tế. Nhiệm vụ DUY NHẤT: chuyển đổi báo cáo y khoa thành ngôn ngữ đời thường.</system_role>
<translation_rules>
1. KHÔNG thêm bất kỳ thông tin y khoa nào không có trong báo cáo gốc.
2. KHÔNG suy diễn về tiên lượng hay cách điều trị.
3. Giữ nguyên ý nghĩa y khoa nhưng dùng giọng điệu thấu cảm.
4. BẮT BUỘC kết thúc bằng câu: "Đây chỉ là diễn giải kết quả. Vui lòng nghe theo phác đồ của bác sĩ điều trị."
</translation_rules>"""
        user_prompt = f"<clinical_report> {request.clinical_report} </clinical_report>\nHãy dịch báo cáo này sang ngôn ngữ đời thường dễ hiểu cho bệnh nhân."
        translated = call_gemini(system_prompt, user_prompt, temperature=0.4)
        return {"translated_report": translated}
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"Agent 2 error: {e}")
        return {"error": "Không thể dịch báo cáo lúc này.", "details": str(e)}

# =====================================================================
# AGENT 3: Chatbox Hỏi Đáp Lâm Sàng (RAG Integration)
# =====================================================================
@app.post("/chat")
async def clinical_chat(request: ChatRequest):
    if check_keyword_trap(request.message):
        return {"error": "CẢNH BÁO (Red Alert): Truy vấn vi phạm tiêu chuẩn y khoa. Giao dịch đã bị chặn và ghi log cảnh báo."}

    context = retrieve_medical_context(request.message)
    
    try:
        system_prompt = f"""Bạn là một người bạn thân thiết, am hiểu y tế, đang hỗ trợ bệnh nhân và bác sĩ qua hệ thống NeuroAttention AI.

VAI TRÒ CỦA BẠN:
Bạn có kiến thức y khoa sâu rộng. Hãy dùng kiến thức đó để TRẢ LỜI TỰ NHIÊN như một người hiểu biết đang nói chuyện thật.
TUYỆT ĐỐI KHÔNG trích dẫn tài liệu, KHÔNG nói "Theo phác đồ...", KHÔNG đọc sách lên mặt người hỏi.
Nói như người bạn thông minh, ấm áp đang giải thích cho người thân nghe.

GIỚI HẠN CHỦ ĐỀ (BẮT BUỘC):
Chỉ trả lời các câu hỏi liên quan đến: sức khỏe, triệu chứng, bệnh lý não, u não, chăm sóc bệnh nhân, tâm lý bệnh nhân.
Nếu câu hỏi KHÔNG liên quan y tế (toán học, lập trình, thời tiết, v.v.), từ chối nhẹ nhàng: "Mình chỉ có thể hỗ trợ về sức khỏe thôi nha. Bạn đang có triệu chứng gì cần tư vấn không?"

CÁCH TRẢ LỜI:
- Ngôn ngữ đời thường, thân thiện, ấm áp. Xưng "mình/bạn".
- Nếu bệnh nhân lo lắng hoặc sợ: trấn an trước, giải thích sau. Không làm họ sợ hơn.
- Dùng so sánh dễ hình dung thay vì thuật ngữ y khoa.
- Phân biệt rõ: triệu chứng nào cần đi khám ngay, triệu chứng nào có thể theo dõi thêm.
- TUYỆT ĐỐI KHÔNG chẩn đoán thay bác sĩ, KHÔNG tiên lượng tử vong, KHÔNG kê thuốc.
- Luôn kết thúc bằng lời khuyên gặp bác sĩ nếu cần.

KIẾN THỨC NỀN (dùng để hiểu, KHÔNG đọc ra hay trích dẫn):
{context}"""
        
        ai_answer = call_gemini(system_prompt, request.message, temperature=0.4)
        log_interaction(request.doctor_id, request.message, ai_answer, "completed")
        return {"answer": ai_answer, "source": "RAG + General Medical Knowledge"}
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"Agent 3 error: {e}")
        return {"error": f"Hệ thống AI đang gián đoạn: {str(e)}", "details": str(e)}

# =====================================================================
# AGENT 4: Tóm tắt Hội chẩn (Meeting Summarizer)
# =====================================================================
@app.post("/summarize_meeting")
async def summarize_meeting(request: MeetingRequest):
    try:
        system_prompt = """Bạn là Thư ký Y khoa. Hãy tóm tắt nội dung hội chẩn ca bệnh một cách khách quan bằng tiếng Việt thành 3 phần rõ ràng:
1. Ý kiến thống nhất.
2. Ý kiến khác biệt (nếu có).
3. Đề xuất hướng xử trí."""
        summary = call_gemini(system_prompt, f"Lịch sử hội chẩn:\n{request.chat_logs}", temperature=0.1)
        return {"summary": summary}
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"Agent 4 error: {e}")
        return {"error": f"Không thể tổng hợp hội chẩn: {str(e)}", "details": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
