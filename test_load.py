import tensorflow as tf
import keras

MODEL_PATH = "c:/Users/Administrator/OneDrive/Desktop/MRI/models/best_resnet_model.keras"

tf.keras.config.enable_unsafe_deserialization()

# Monkey patch Lambda compute_output_shape
original = keras.layers.Lambda.compute_output_shape

def custom_compute_output_shape(self, input_shape):
    try:
        return original(self, input_shape)
    except NotImplementedError:
        return tuple(list(input_shape[:-1]) + [1])

keras.layers.Lambda.compute_output_shape = custom_compute_output_shape

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("LOADED SUCCESSFULLY!")
except Exception as e:
    import traceback
    traceback.print_exc()
