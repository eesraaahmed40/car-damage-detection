from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "car_damage_yolo11n.pt"

st.set_page_config(page_title="Car Damage Detection", page_icon="🚗", layout="wide")


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def detect(model, image: Image.Image, conf: float):
    result = model.predict(image, conf=conf, imgsz=640, verbose=False)[0]
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    rows = [
        {
            "Damage type": result.names[int(c)],
            "Confidence": float(p),
        }
        for c, p in zip(result.boxes.cls, result.boxes.conf)
    ]
    return annotated, pd.DataFrame(rows)


st.title("🚗 Car Damage Detection")
st.write(
    "Upload a photo of a car and the model will draw boxes around damage it finds — "
    "dents, broken glass, and damaged lights or mirrors."
)

with st.sidebar:
    st.header("Settings")
    conf = st.slider(
        "Minimum confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
        help="Only show detections the model is at least this sure about.",
    )
    st.divider()
    st.markdown(
        "**Model:** YOLO11n, trained for 30 epochs on ~15,000 labelled images "
        "covering 22 damage types.\n\n"
        "**Test set:** mAP50 0.73 · precision 0.92 · recall 0.69\n\n"
        "Works best on dents, broken windscreens, and headlight / taillight / mirror "
        "damage. Scratches and paint chips are rarely detected."
    )

files = st.file_uploader(
    "Car photo(s)",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
)

if not files:
    st.info("Upload one or more images to get started.")
    st.stop()

model = load_model()

for f in files:
    image = Image.open(f).convert("RGB")
    with st.spinner(f"Analysing {f.name}..."):
        annotated, df = detect(model, image, conf)

    st.subheader(f.name)
    left, right = st.columns(2)
    left.image(image, caption="Original", width="stretch")
    right.image(annotated, caption="Detected damage", width="stretch")

    if df.empty:
        st.success("No damage detected at this confidence level.")
    else:
        st.dataframe(
            df.sort_values("Confidence", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", format="percent", min_value=0, max_value=1
                )
            },
        )
    st.divider()
