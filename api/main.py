import time
import base64
from io import BytesIO
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from openvino import Core
from PIL import Image

app = FastAPI(title="Industrial Vision AI — Inspection API")

MODELS_ROOT = Path(__file__).resolve().parent.parent / "src" / "models" / "exported"
MODEL_MAP = {
    "PatchCore": MODELS_ROOT / "patchcore_metal_nut_256" / "weights" / "openvino" / "model.xml",
    "PaDiM": MODELS_ROOT / "padim_metal_nut_256" / "weights" / "openvino" / "model.xml",
    "EfficientAD": MODELS_ROOT / "efficientad_metal_nut_256" / "weights" / "openvino" / "model.xml",
}

ie = Core()
compiled_models: Dict[str, object] = {}


def load_model(model_name: str):
    if model_name not in MODEL_MAP:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")
    if model_name not in compiled_models:
        xml_path = MODEL_MAP[model_name]
        if not xml_path.exists():
            raise HTTPException(status_code=404, detail=f"OpenVINO XML not found: {xml_path}")
        model = ie.read_model(model=str(xml_path))
        compiled_models[model_name] = ie.compile_model(model=model, device_name="CPU")
    return compiled_models[model_name]


def preprocess_image(image_bytes: bytes, size: int = 256):
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    orig_np = np.array(img.resize((size, size)))
    # Feed [0.0, 1.0] RGB tensor — Anomalib's exported graph already applies ImageNet normalization internally!
    arr = orig_np.astype(np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return orig_np, tensor

def create_overlay_b64(orig_np: np.ndarray, anomaly_map: np.ndarray) -> str:
    amap = anomaly_map.squeeze().astype(np.float32)
    amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    heatmap = cv2.applyColorMap(np.uint8(255 * amap_norm), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_np, 0.6, heatmap, 0.4, 0)
    buf = BytesIO()
    Image.fromarray(overlay).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "device": "CPU (OpenVINO)", "models_dir": str(MODELS_ROOT)}


@app.get("/outputs/{model_name}")
def inspect_outputs(model_name: str):
    """Debug endpoint to view exact OpenVINO output tensor names and shapes."""
    compiled = load_model(model_name)
    return {
        "model": model_name,
        "outputs": [
            {
                "index": i,
                "name": compiled.output(i).get_any_name(),
                "shape": [int(d) for d in compiled.output(i).shape],
                "dtype": str(compiled.output(i).element_type),
            }
            for i in range(len(compiled.outputs))
        ],
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form("PatchCore"),
):
    image_bytes = await file.read()
    orig_np, tensor = preprocess_image(image_bytes, size=256)
    compiled = load_model(model_name)

    input_layer = compiled.input(0)
    t0 = time.perf_counter()
    results = compiled({input_layer: tensor})
    latency_ms = (time.perf_counter() - t0) * 1000

    # Match outputs by OpenVINO tensor name so we never grab binary pred_mask
    named_outputs = {}
    for i in range(len(compiled.outputs)):
        out = compiled.output(i)
        name = out.get_any_name().lower()
        named_outputs[name] = results[out]

    if "anomaly_map" in named_outputs:
        anomaly_map = named_outputs["anomaly_map"]
    else:
        spatial = [
            v for k, v in named_outputs.items()
            if v.ndim >= 3 and v.shape[-1] > 1 and "mask" not in k
        ]
        anomaly_map = spatial[0] if spatial else list(named_outputs.values())[0]

    if "pred_score" in named_outputs:
        pred_score = float(np.squeeze(named_outputs["pred_score"]))
    else:
        pred_score = float(np.max(anomaly_map))

    overlay_b64 = create_overlay_b64(orig_np, anomaly_map)
    return {
        "model": model_name,
        "anomaly_score": round(pred_score, 4),
        "latency_ms": round(latency_ms, 2),
        "overlay_b64": overlay_b64,
    }