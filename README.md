---
title: Knee Osteoarthritis Prediction
emoji: 🦴
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Knee Osteoarthritis Prediction

FastAPI + EfficientNet-B0 app for classifying knee X-ray osteoarthritis grade and showing a Grad-CAM heatmap. The production demo is served as a Docker Hugging Face Space.

## Test On Hugging Face Space

Open the live Space:

- https://huggingface.co/spaces/bindeptrai/OA-PREDICTON-MLOps
- App URL: https://bindeptrai-oa-predicton-mlops.hf.space

User flow:
1. Open the Space app.
2. Drag and drop a JPEG/PNG knee X-ray image.
3. Wait for the API to return diagnosis grade, confidence, and Grad-CAM heatmap.
4. The app also sends the prediction image/heatmap, result, confidence, and latency to Discord through `ai_prediction_webhook`.
5. Users or doctors can choose "Đúng" or "Sai". If "Sai" (incorrect) is selected, they specify the correct osteoarthritis grade and submit. This moves the cached image from a temp directory to a final folder under `data/feedback/` for future retraining datasets.

The Web UI is served by the same FastAPI app at `/`, and browser uploads call the same-origin `/predict` endpoint. Do not serve `deployment/web_ui` separately for production because the JavaScript expects the backend on the same origin.

## Hugging Face Configuration

Set these Space secrets in **Settings > Variables and secrets**:

- `api_alerts_webhook`: Discord webhook for API alerts such as startup failure, rate limits, oversized files, and 500 errors.
- `ai_prediction_webhook`: Discord webhook for successful prediction monitoring with image/heatmap attachments.
- `MLFLOW_TRACKING_URI`: MLflow Tracking Server URL (e.g., `https://dagshub.com/tranchivy2005official/OA-Prediction-MLOps-Project.mlflow`).
- `MLFLOW_TRACKING_USERNAME`: Your DagsHub or MLflow username.
- `MLFLOW_TRACKING_PASSWORD`: Your DagsHub token or MLflow password.
- `MODEL_DOWNLOAD_URL` (Optional): Direct URL to download `best_knee_model.pth` directly if you want to bypass MLflow.

The Space uses the root `Dockerfile`, exposes port `7860`, and starts:

```bash
uvicorn deployment.api.main:app --host 0.0.0.0 --port 7860
```

## Local Development

Create/use a virtual environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\dvc.exe pull
```

Run the API and Web UI locally:

```bash
.\.venv\Scripts\python.exe -m uvicorn deployment.api.main:app --reload
```

Open:

```text
http://localhost:8000/
```

Run tests:

```bash
.\.venv\Scripts\python.exe -m pytest -q
```

## Model Performance & Training

The production checkpoint (`models/best_knee_model.pth`, `15.60 MiB` via Git LFS) was trained with 2-stage fine-tuning (`EfficientNet-B0`, `224x224`, 5 KL grades `0-4`, Stage 1 head warm-up for 4 epochs + Stage 2 full backbone fine-tuning with cosine LR and sqrt class weighting) in `experiments/notebooks/02_colab_train_efficientnet_b0.ipynb` (see `experiments/training_curves.png`):

- **Dataset (`KneeKL224`):** `train` = 5,778 | `val` = 826 | `test` = 1,656 | `auto_test` = 1,526 (MD5 leakage check: 0 overlap).
- **Best Validation Checkpoint (Stage 2 Epoch 11 / overall Epoch 15):** `Val Macro-F1 = 0.6578`, `Val Acc = 63.32%`.
- **Test Set (`1,656` images):**
  - Standard: **Accuracy `67.51%`** | **Macro-F1 `0.6706`** | **Weighted-F1 `0.6663`** | **QWK `0.8199`**
  - TTA (original + horizontal flip): **Accuracy `67.69%`** | **Macro-F1 `0.6675`** | **QWK `0.8245`**
- **Auto-Test Set (`1,526` images):**
  - Standard: **Accuracy `65.60%`** | **Macro-F1 `0.6588`** | **QWK `0.8112`**
  - TTA: **Accuracy `67.37%`** | **Macro-F1 `0.6749`** | **QWK `0.8189`**

### Colab End-to-End Fine-Tuning (Recommended)

Open `experiments/notebooks/02_colab_train_efficientnet_b0.ipynb` in Google Colab (T4 GPU) and run all cells to automatically download `KneeKL224`, fine-tune `EfficientNet-B0`, evaluate `test`/`auto_test`, inspect Grad-CAM, and export `best_knee_model.pth`.

### Local Quick Training

To train a quick verification model locally:

1. Check `configs/config.yml` and use `fraction: 0.02` for fast mode.
2. Run:

```bash
.\.venv\Scripts\python.exe -m src.train
```

The best checkpoint is saved to `models/best_knee_model.pth` and logged to MLflow.

## Monitoring & Data Drift Detection

To check for statistical data drift (based on brightness, contrast, sharpness, and shape metrics of knee X-rays):

1. Generate simulated clinician feedback images with drift and run the analysis:
   ```bash
   .\.venv\Scripts\python.exe -m monitoring.drift_detection --generate-feedback --threshold 0.1
   ```
2. Run drift check using only existing real feedback images on disk:
   ```bash
   .\.venv\Scripts\python.exe -m monitoring.drift_detection
   ```
3. View the generated reports at:
   - HTML Report: `monitoring/reports/drift_report.html`
   - JSON Data: `monitoring/reports/drift_report.json`

## Automated & Manual Retraining

If data drift is detected (where the proportion of drifted features exceeds the `--threshold`), retraining is automatically triggered unless `--no-retrain` is passed to the drift detection script.

1. **Manual Retraining**: To trigger retraining manually using collected feedback data:
   ```bash
   .\.venv\Scripts\python.exe -m src.retrain
   ```
2. **MLflow Tracking**: Access the MLflow dashboard locally to view experiment details:
   ```bash
   .\.venv\Scripts\mlflow.exe ui --backend-store-uri experiments/mlruns
   ```

## Deployment And Push

This repo supports automated CI/CD, Hugging Face Space Docker hosting, and static frontend deployment on Vercel:

- **GitHub CI/CD (`.github/workflows/`):**
  - `ci.yml`: Runs `flake8` and `pytest` on Python `3.12`.
  - `cd.yml`: Builds and pushes the Docker image (`python:3.12-slim-bookworm`) to GHCR and automatically syncs `main` (including Git LFS model weights) to Hugging Face Space when `HF_TOKEN` is set.
  - `keep-alive.yml`: Pings `/health` every 12 hours (`0 */12 * * *`) so the free `cpu-basic` Space stays awake.
- **Vercel Static Frontend (`vercel.json`):** Serves `deployment/web_ui/` as a static site (`@vercel/static`) that calls the Hugging Face Space backend directly and auto-wakes `/health` if needed.
- **Manual Dual-Remote Push (Optional):**

```bash
git remote set-url --add --push origin https://github.com/CHIVY2005/OA-Prediction-MLOps-Project.git
git remote set-url --add --push origin https://huggingface.co/spaces/bindeptrai/OA-PREDICTON-MLOps
git push origin main
```

## Docker

For local Docker testing:

```bash
docker compose -f deployment/docker/docker-compose.yml up --build
```

## Data

The full dataset is large. DVC (Data Version Control) tracks `data/kneeKL224/test/` to keep Git lightweight, while the trained production model (`models/best_knee_model.pth`, `15.60 MiB`) is tracked via **Git LFS** (`.gitattributes`) so Hugging Face Space loads it directly on startup.
For training on the full dataset, download KneeKL224 from:

- https://data.mendeley.com/datasets/56rmx5bjcr/1
- Or run `experiments/notebooks/02_colab_train_efficientnet_b0.ipynb` (auto-downloads the dataset).
