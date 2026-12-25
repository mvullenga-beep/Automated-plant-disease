# 🌿 PlantVillage Leaf Disease Classifier

An end-to-end plant leaf disease classification web app built with **PyTorch**, **Torchvision (EfficientNet-B0)**, and **Streamlit**.

## Live Demo
- **Streamlit App:** https://automated-plant-disease-sqzfhv7yvvmjjcclgh7khr.streamlit.app/[cite: 3]
- **Model Release (`v1.0`):** https://github.com/mvullenga-beep/Automated-plant-disease/releases/tag/v1.0[cite: 1, 2]

## Repository Structure
- `app.py` — Streamlit application that downloads the `v1.0` model weights if not present locally, runs preprocessing, and displays top-3 predictions with confidence scores.
- `class_names.json` — Ordered list of PlantVillage class labels from training.
- `requirements.txt` — Python dependencies for Streamlit Community Cloud.
- `.gitignore` — Excludes large model weights (`.pt`, `.pth`, `.onnx`) and local cache files from Git tracking.

## How It Works
1. Uploads a leaf image (`JPG`, `JPEG`, `PNG`, or `WEBP`)[cite: 3].
2. Resizes to `224x224` and normalizes using ImageNet mean/std (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).
3. Runs CPU inference with `EfficientNet-B0` (`@st.cache_resource`).
4. Shows a low-confidence warning below `0.60` along with the top-3 predicted classes and progress bars.

## Run Locally
```bash
git clone [https://github.com/mvullenga-beep/Automated-plant-disease.git](https://github.com/mvullenga-beep/Automated-plant-disease.git)
cd Automated-plant-disease
pip install -r requirements.txt
streamlit run app.py
