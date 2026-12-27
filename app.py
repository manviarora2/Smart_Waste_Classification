import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="♻️",
    layout="wide"
)

st.title("♻️ Smart Waste Classification System")
st.write("Upload a waste image and let our AI model identify its category.")

# Load trained model
model = tf.keras.models.load_model(
    "model/waste_classifier.keras"
)

# Load class names
with open("model/class_names.json", "r") as file:
    class_names = json.load(file)

st.divider()

uploaded_file = st.file_uploader(
    "Upload a waste image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width=350)

    # Prepare image
    image = image.convert("RGB")
image = image.resize((180, 180))

image_array = np.array(image, dtype=np.float32)
image_array = np.expand_dims(image_array, axis=0)

prediction = model.predict(image_array)

print("Prediction scores:", prediction[0])

    # Make prediction
prediction = model.predict(image_array)

predicted_index = np.argmax(prediction[0])
predicted_class = class_names[predicted_index]
confidence = np.max(prediction[0]) * 100

st.success("Classification Complete!")

st.subheader("Predicted Category: " + predicted_class.title())

st.write(f"Prediction Confidence: {confidence:.2f}%")