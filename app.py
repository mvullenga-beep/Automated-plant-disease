import json
from pathlib import Path
import requests
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

st.set_page_config(page_title="PlantVillage Leaf Classifier", page_icon="🌿", layout="centered")

MODEL_PATH = Path("best_plant_model.pt")
LABELS_PATH = Path("class_names.json")
MODEL_URL = MODEL_URL = "https://github.com/mvullenga-beep/Automated-plant-disease/releases/download/v1.0/best_plant_model.pt"

CONF_THRESHOLD = 0.60

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def ensure_model_file():
    if MODEL_PATH.exists():
        return
    tmp_path = MODEL_PATH.with_suffix(".pt.part")
    with requests.get(MODEL_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(MODEL_PATH)

@st.cache_resource
def load_model_and_labels():
    device = torch.device("cpu")
    ensure_model_file()
    with open(LABELS_PATH, "r") as f:
        class_names = json.load(f)

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, class_names, device

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

st.title("🌿 PlantVillage Leaf Disease Classifier")
st.caption("Upload a leaf photo to get top disease predictions and confidence scores.")

model, class_names, device = load_model_and_labels()

uploaded = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Leaf", use_container_width=True)

    x = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].cpu()

    top_probs, top_idxs = torch.topk(probs, k=min(3, len(class_names)))
    best_label = class_names[top_idxs[0].item()]
    best_conf = float(top_probs[0].item())

    if best_conf < CONF_THRESHOLD:
        st.warning(f"Low confidence ({best_conf:.1%}) — closest match: **{best_label}**.")
    else:
        st.success(f"Prediction: **{best_label}** ({best_conf:.1%})")

    st.subheader("Top 3 Predictions")
    for prob, idx in zip(top_probs, top_idxs):
        score = float(prob.item())
        st.write(f"**{class_names[idx.item()]}** — {score:.2%}")
        st.progress(min(max(score, 0.0), 1.0))
def ensure_model_file():
    if MODEL_PATH.exists():
        return
    tmp_path = MODEL_PATH.with_suffix(".pt.part")
    headers = {"User-Agent": "streamlit-plantvillage-app"}
    try:
        with requests.get(MODEL_URL, headers=headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(MODEL_PATH)
    except requests.HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Failed to download model from {MODEL_URL} "
            f"(status={exc.response.status_code if exc.response is not None else 'unknown'}). "
            "Check the exact asset filename under Releases -> v1.0 -> Assets."
        ) from exc
