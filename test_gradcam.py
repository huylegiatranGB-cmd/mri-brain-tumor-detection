import builtins
import numpy as np
import cv2
import os
import tensorflow as tf
builtins.tf = tf

try:
    tf.keras.config.enable_unsafe_deserialization()
except:
    pass

print("Loading model...")
model = tf.keras.models.load_model(
    "models/brain_tumor_resnet_final_fixed.keras",
    custom_objects={"tf": tf},
    safe_mode=False
)
print("Model loaded OK")

from preprocess import medical_preprocessing_v2
from localization import generate_gradcam_localization

# Tìm ảnh test
test_img = None
for folder in ["uploads", "hard_examples", "."]:
    for f in os.listdir(folder) if os.path.isdir(folder) else []:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            test_img = os.path.join(folder, f)
            break
    if test_img:
        break

if not test_img:
    # Tạo ảnh giả để test pipeline
    fake = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
    test_img = "test_fake.jpg"
    cv2.imwrite(test_img, fake)
    print(f"No real image found, using fake: {test_img}")
else:
    print(f"Using test image: {test_img}")

processed = medical_preprocessing_v2(test_img)
img_array = np.expand_dims(processed, axis=0)
preds = model.predict(img_array)
class_idx = int(np.argmax(preds[0]))
CATEGORIES = ['glioma', 'meningioma', 'notumor', 'pituitary']
predicted_class = CATEGORIES[class_idx]
confidence = float(preds[0][class_idx]) * 100
print(f"Prediction: {predicted_class} ({confidence:.1f}%)")

if predicted_class != "notumor":
    print("Running Grad-CAM++ localization...")
    tumor_loc, result_img = generate_gradcam_localization(
        model, img_array, test_img, predicted_class, class_idx
    )
    print(f"Tumor location: {tumor_loc}")
    if result_img is not None:
        cv2.imwrite("test_gradcam_result.jpg", result_img)
        print("Result saved to test_gradcam_result.jpg")
    print("SUCCESS — Pipeline OK!")
else:
    print("No tumor detected, skipping localization test.")
    print("SUCCESS — Pipeline OK!")
