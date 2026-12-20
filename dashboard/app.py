import base64
from io import BytesIO

import requests
import streamlit as st
from PIL import Image

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Industrial Vision AI", layout="wide")
st.title("Industrial Vision AI — Defect Detection & Localization")
st.caption("Local OpenVINO CPU inference • MVTec AD (`metal_nut`, 256×256)")

uploaded = st.file_uploader("Upload a metal_nut image (PNG/JPG)", type=["png", "jpg", "jpeg"])
mode = st.radio("Inspection Mode", ["Single Model", "Compare All 3 Models"], horizontal=True)

if uploaded:
    img_bytes = uploaded.getvalue()
    col_orig, col_res = st.columns([1, 2])
    with col_orig:
        st.image(Image.open(BytesIO(img_bytes)), caption="Uploaded Product Image", use_container_width=True)

    models_to_run = ["PatchCore", "PaDiM", "EfficientAD"] if mode == "Compare All 3 Models" else [
        st.selectbox("Select Model", ["PatchCore", "PaDiM", "EfficientAD"])
    ]

    if st.button("Run Inspection", type="primary"):
        cols = st.columns(len(models_to_run))
        for col, m_name in zip(cols, models_to_run):
            with col:
                with st.spinner(f"Running {m_name}..."):
                    resp = requests.post(
                        f"{API_URL}/predict",
                        files={"file": (uploaded.name, img_bytes, uploaded.type)},
                        data={"model_name": m_name},
                        timeout=60,
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    overlay_img = Image.open(BytesIO(base64.b64decode(data["overlay_b64"])))
                    st.subheader(m_name)
                    st.image(overlay_img, caption="Anomaly Heatmap Overlay", use_container_width=True)
                    st.metric("Anomaly Score (max)", f"{data['anomaly_score']:.4f}")
                    st.metric("CPU Latency", f"{data['latency_ms']:.1f} ms")
                else:
                    st.error(f"{m_name} error: {resp.text}")