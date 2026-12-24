import streamlit as st
from PIL import Image
from src.detector import DeepfakeDetector
st.set_page_config(page_title="Deepfake Detector", layout="centered")
st.title("Deepfake Image Detector")
st.write("Upload a face image to check whether it looks real or fake.")
@st.cache_resource
def load_detector():
    return DeepfakeDetector()
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    if st.button("Analyze image"):
        with st.spinner("Running model..."):
            detector = load_detector()
            result = detector.predict(image)
        st.subheader(f"Prediction: {result['label']} ({result['confidence']}%)")
        st.write("Confidence scores:")
        for label, score in result["scores"].items():
            st.write(f"- {label}: {score}%")
            st.progress(min(max(score / 100, 0.0), 1.0))
