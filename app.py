
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
from io import BytesIO

st.set_page_config(
    page_title="Pavement Crack Detection",
    page_icon="🛣️",
    layout="wide"
)

MODEL_PATH = Path("weights/best.pt")

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


st.title("🛣️ Pavement Crack Detection System")

st.write(
    "Upload a road image to detect pavement cracks "
    "using a trained YOLO11n deep learning model."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Check the model path.")
    st.stop()

model = load_model()

confidence = st.slider(
    "Detection Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

uploaded_file = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    # Identify the currently uploaded image
    upload_id = f"{uploaded_file.name}_{uploaded_file.size}"

    if st.session_state.get("upload_id") != upload_id:
        st.session_state["upload_id"] = upload_id
        st.session_state.pop("prediction", None)

    st.image(
        image,
        caption="Uploaded Road Image",
        width=350
    )

    if st.button("Detect Cracks", type="primary"):

        with st.spinner("Detecting pavement cracks..."):

            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            # Generate annotated image from this same prediction
            annotated_array = result.plot()
            annotated_image = Image.fromarray(
                annotated_array[:, :, ::-1]
            )

            boxes = result.boxes
            count = len(boxes) if boxes is not None else 0

            scores = []

            if count > 0:
                scores = [
                    float(box.conf[0])
                    for box in boxes
                ]

            # Store all outputs together
            st.session_state["prediction"] = {
                "original": image.copy(),
                "annotated": annotated_image,
                "count": count,
                "scores": scores
            }

    # Display stored prediction
    if "prediction" in st.session_state:

        prediction = st.session_state["prediction"]

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(
                prediction["original"],
                use_container_width=True
            )

        with col2:
            st.subheader("Detection Result")
            st.image(
                prediction["annotated"],
                use_container_width=True
            )

        st.divider()

        st.subheader("Detection Summary")

        count = prediction["count"]

        st.metric(
            "Detected Crack Regions",
            count
        )

        if count > 0:

            for i, score in enumerate(
                prediction["scores"], start=1
            ):
                st.write(
                    f"**Crack {i}:** Confidence {score:.2%}"
                )

        else:
            st.info(
                "No cracks detected above the selected "
                "confidence threshold."
            )

        # Download annotated image
        image_buffer = BytesIO()

        prediction["annotated"].save(
            image_buffer,
            format="JPEG"
        )

        st.download_button(
            label="⬇️ Download Annotated Image",
            data=image_buffer.getvalue(),
            file_name="pavement_crack_detection.jpg",
            mime="image/jpeg"
        )
