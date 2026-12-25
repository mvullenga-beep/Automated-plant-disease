# Automated Plant Disease Classification: Leaf Disease Classifier

Machine-learning project for classifying plant leaf diseases from RGB images using **PyTorch**, **Torchvision (`EfficientNet-B0`)**, and a **Streamlit** web app. Model weights are hosted on a GitHub Release (`v1.0`) and downloaded on demand so the repository stays lean.

Live app: https://automated-plant-disease-sqzfhv7yvvmjjcclgh7khr.streamlit.app/
Model release (`v1.0`): https://github.com/mvullenga-beep/Automated-plant-disease/releases/tag/v1.0
Author: Vullenga manik
walkthrough:

## Why this matters
Manual crop scouting is slow and inconsistent across large fields or small farms. Automated leaf classification helps flag potential diseases early so growers can inspect affected plants sooner and reduce yield loss.

## Data and setup
- **Input format:** RGB leaf images (`JPG`, `JPEG`, `PNG`, `WEBP`), resized to `224x224` and normalized with ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Labels:** Defined in `class_names.json` from the training run.
- **Model weights:** `best_plant_model.pt` attached to the `v1.0` GitHub Release rather than committed to Git.

## What was done
- Trained an `EfficientNet-B0` classifier in Google Colab and exported `best_plant_model.pt` and `class_names.json`.
- Built `app.py` with Streamlit to fetch and cache the weights via `@st.cache_resource`, run CPU inference, and surface a low-confidence warning below `0.60`.
- Added `.gitignore` to keep `.pt`, `.pth`, `.onnx`, and local cache artifacts out of the repository.
- Deployed on Streamlit Community Cloud, resolving a notebook magic-command `SyntaxError` and a `404` release-URL mismatch during startup.

## App behavior
- **Confidence threshold:** Predictions below `0.60` trigger a low-confidence warning alongside the closest match.
- **Top-3 breakdown:** Displays the top three predicted classes with percentage scores and progress bars.

## Run the app
```bash
pip install -r requirements.txt
streamlit run app.py
