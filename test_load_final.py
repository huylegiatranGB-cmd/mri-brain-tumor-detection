import tensorflow as tf
MODEL_PATH = "c:/Users/Administrator/OneDrive/Desktop/MRI/models/brain_tumor_resnet_final.keras"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("SUCCESS")
    model.summary()
except Exception as e:
    print(e)
