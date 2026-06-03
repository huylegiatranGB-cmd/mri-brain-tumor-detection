"""
Test multiple candidate layers to find which one gives the best Grad-CAM heatmap.
"""
import builtins, numpy as np, cv2, tensorflow as tf, os
builtins.tf = tf
try: tf.keras.config.enable_unsafe_deserialization()
except: pass

model = tf.keras.models.load_model(
    'models/brain_tumor_resnet_final_fixed.keras',
    custom_objects={'tf': tf}, safe_mode=False
)
from preprocess import medical_preprocessing_v2

p = 'archive/Testing/glioma/Te-gl_1.jpg'
proc = medical_preprocessing_v2(p)
arr = np.expand_dims(proc, 0)
preds = model.predict(arr, verbose=0)
class_idx = int(np.argmax(preds[0]))
CATS = ['glioma', 'meningioma', 'notumor', 'pituitary']
print(f"Prediction: {CATS[class_idx]} {preds[0][class_idx]*100:.1f}%")

img_cv = cv2.imread(p)
h, w = img_cv.shape[:2]

# Candidate layers to test (Conv layers with spatial dimensions)
candidate_layers = [
    "conv5_block3_out",   # ResNet last conv (7x7)
    "conv5_block2_out",   # ResNet second-to-last (7x7)
    "conv5_block1_out",   # ResNet (7x7)
    "conv4_block6_out",   # Earlier block (14x14) - higher resolution
    "conv4_block5_out",   # (14x14)
    "multiply",           # CBAM channel attention output
    "multiply_1",         # CBAM spatial attention output
]

os.makedirs("gradcam_tests", exist_ok=True)

for layer_name in candidate_layers:
    try:
        layer = model.get_layer(layer_name)
        out = layer.output
        # Check if spatial (4D tensor)
        if len(out.shape) != 4:
            print(f"  SKIP {layer_name}: shape {out.shape} (not spatial 4D)")
            continue

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[out, model.output]
        )

        with tf.GradientTape() as tape:
            conv_out, predictions = grad_model(arr)
            loss = predictions[:, class_idx]
        grads = tape.gradient(loss, conv_out)

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_out_np = conv_out[0].numpy()
        heatmap = conv_out_np @ pooled_grads.numpy()[..., np.newaxis]
        heatmap = np.squeeze(heatmap)
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 1e-8:
            heatmap = heatmap / heatmap.max()

        # Find peak location
        peak_y_norm, peak_x_norm = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        peak_x_px = int(peak_x_norm / heatmap.shape[1] * w)
        peak_y_px = int(peak_y_norm / heatmap.shape[0] * h)

        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        jet = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(jet, 0.5, img_cv, 0.5, 0)
        cv2.circle(overlay, (peak_x_px, peak_y_px), 10, (0, 255, 0), 3)
        cv2.putText(overlay, f"{layer_name}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.putText(overlay, f"peak=({peak_x_px},{peak_y_px})", (5, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

        out_path = f"gradcam_tests/{layer_name.replace('/', '_')}.jpg"
        cv2.imwrite(out_path, overlay)
        print(f"  OK {layer_name}: feature shape {conv_out.shape[1:3]}, peak=({peak_x_px},{peak_y_px}), saved {out_path}")
    except Exception as e:
        print(f"  ERR {layer_name}: {e}")

print("\nDone. Check gradcam_tests/ folder.")
