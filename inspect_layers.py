import builtins
import tensorflow as tf
import builtins

# Load model
try:
    tf.keras.config.enable_unsafe_deserialization()
except:
    pass

builtins.tf = tf
model = tf.keras.models.load_model(
    "models/brain_tumor_resnet_final_fixed.keras",
    custom_objects={"tf": tf},
    safe_mode=False
)

print("=== ALL LAYERS ===")
for i, layer in enumerate(model.layers):
    try:
        out_shape = layer.output_shape
    except:
        out_shape = "?"
    print(f"{i:3d} | {layer.name:<45} | {str(out_shape)}")
