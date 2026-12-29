# MLOps Journey: From Data to Deployment

This document outlines the complete MLOps lifecycle of the Knee Osteoarthritis Prediction project. It explains how we built, trained, and deployed the model, following best practices in machine learning operations.

## 1. Project Inception
**Goal**: Automate the grading of Knee Osteoarthritis (OA) from X-ray images using Deep Learning.
**Problem**: Manual diagnosis is time-consuming and subjective.
**Solution**: An AI model (EfficientNet-B0) that classifies X-rays into 5 grades (0-4), served via a web interface.

## 2. Data Pipeline
The data handling is managed by `src/data_loader.py`.
- **Source**: Medical X-ray datasets (e.g., Mendeley Data).
- **Preprocessing**:
    - **Resize**: All images are resized to 224x224 (Input size for EfficientNet).
    - **Augmentation**: To prevent overfitting, we apply transformations like rotation and flipping during training.
    - **Loading**: We use PyTorch `DataLoader` for efficient batched loading.
- **Handling Imbalance**: The code supports weighting classes in the Loss function (`CrossEntropyLoss`) to handle class imbalance.

## 3. Model Development & Training
The training logic resides in `src/train.py`, `src/model.py`, and the Colab full fine-tuning notebook `experiments/notebooks/02_colab_train_efficientnet_b0.ipynb`.
- **Architecture**: **EfficientNet-B0** (pretrained on ImageNet-1k, `4,013,953` params) with `Dropout(0.3) + Linear(1280, 5)`.
- **2-Stage Fine-Tuning (Production Model)**:
  - **Stage 1 (4 epochs)**: Warm-up classification head with frozen features (`lr=1e-3`).
  - **Stage 2 (up to 25 epochs, Early Stopping)**: Unfreeze all layers with differential LR (`features: 1e-4`, `classifier: 3e-4`), `CosineAnnealingLR`, AMP, `label_smoothing=0.05`, and sqrt inverse-frequency class weights.
  - **Recorded Metrics**: `Test (1,656)` Accuracy `67.51%`, Macro-F1 `0.6706`, QWK `0.8199` (TTA: `67.69%`, QWK `0.8245`); `Auto-Test (1,526)` Standard `65.60%` / TTA `67.37%` (Macro-F1 `0.6749`, QWK `0.8189`).
- **Configuration**: Local training hyperparameters are decoupled into `configs/config.yml`.
- **Experiment Tracking (MLflow)**:
    - We use MLflow to track training runs (`train_loss`, `val_loss`, `val_accuracy`) and store artifacts.

## 4. Evaluation & Verification
Before deployment, the model undergoes verification:
- **Fast Testing**: We use a `fraction` parameter in `config.yml` to run quick sanity checks (train on 2% data) to ensure the pipeline works.
- **Explainability (Grad-CAM)**: To trust the AI, we implemented Grad-CAM in `src/utils.py`. This highlights *where* the model is looking (e.g., bone edges, joint space) to make its decision.

## 5. Deployment Information
We have two interfaces:
1.  **Production Web UI (`deployment/web_ui/`)**: A fast HTML/CSS/JS interface served directly by FastAPI on Hugging Face Spaces.
2.  **Legacy Streamlit App (`deployment/web_ui/app.py`)**: A prototype kept for internal demoing.

The backend (`deployment/api/main.py`) using **FastAPI** serves the Web UI at `/`, exposes `/predict`, returns prediction results to users, and sends prediction images/heatmaps to Discord through `ai_prediction_webhook`.

**Containerization (Docker)**:
We have containerized the application to ensure consistency across environments.
- **Hugging Face Space Container**: Runs the FastAPI backend and serves the Web UI from the same origin.
- **Port**: The root Dockerfile exposes `7860`, which is the native Hugging Face Spaces app port.
- **Local orchestration**: `deployment/docker/docker-compose.yml` can run the same app locally for verification.


## 6. Continuous Improvement & Monitoring (CI/CD)
- **Versioning**: Code is versioned with Git.
- **Reproducibility**: `requirements.txt` ensures the environment is consistent.
- **Containerization**: Fully containerized API using Docker and Docker Compose.
- **CI/CD Pipeline**: GitHub Actions (`ci.yml`, `cd.yml`, `keep-alive.yml`) run `pytest` + `flake8` on Python 3.12, build/push Docker images (`python:3.12-slim-bookworm`) to GHCR, automatically sync `main` + Git LFS weights to Hugging Face Spaces via `HF_TOKEN`, and ping `/health` every 12 hours to keep the Space awake. Pipeline statuses are optionally reported to Discord.
- **Static Web UI Hosting (Vercel)**: `vercel.json` serves `deployment/web_ui/` as a static frontend that connects directly to the Hugging Face Space backend and checks `/health` readiness on load.
- **Real-time Monitoring (Discord Webhooks)**:
    - **🚨 Red Alert (#api-alerts)**: Instantly notifies the team of critical failures (500 errors, rate limit abuses, oversized files, or model startup failures).
    - **📊 Gold Tier (#ai-predictions)**: Alerts on invalid non-knee X-ray uploads (`400`) to monitor misuse.
- **API Security & Reliability**:
    - **Offline IP Geolocation**: The API uses a localized cache of Vietnam CIDR blocks with binary search (`bisect`) and `X-Forwarded-For` proxy resolution (`get_client_ip`) to restrict `/predict` and `/feedback` to Vietnamese IPs in `< 0.1ms`, while exempting `/health` and CORS `OPTIONS` preflight requests.
    - **Endpoint Rate Limiting**: Uses `slowapi` to enforce strict in-memory rate limiting per IP (`10 req/min` for predictions, `60 req/min` for health checks) preventing abuse and out-of-memory errors.
- **Data & Model Versioning (DVC + Git LFS)**: Implemented **DVC** to track `data/kneeKL224/test/` and **Git LFS** (`.gitattributes`) to version `models/best_knee_model.pth` (`15.60 MiB`) cleanly so Hugging Face Space always bundles the latest production model directly.
- **Data Drift Monitoring (Evidently AI)**: Integrated data drift detection tracking brightness, contrast, sharpness, and image dimensions. Triggers alerts to Discord and kicks off automated retraining if data drift exceeds the defined threshold.
- **Continuous Training (CT) / Retraining Pipeline**: Built an incremental fine-tuning loop (`src/retrain.py`) that merges clinician feedback with baseline datasets, logs model performance to the `Knee_Osteoarthritis_Retrain` experiment in MLflow, and automatically updates the production weights.
- **Dynamic Startup Model Bootstrapping**: Solved HF Space startup errors due to Git-untracked model binaries by implementing automatic download on startup from a public URL or by fetching the best run from DagsHub's remote MLflow tracking server.
- **Future Steps**:
    - **Cloud Deployment**: Deploy the Docker containers to a cloud server (AWS EC2 / GCP) so the app can be accessed globally.
    - **Advanced Monitoring**: Integrate Prometheus/Grafana to monitor system metrics.
    - **Persistent Feedback Storage**: Migrate the local ephemeral `data/feedback/` directory to a Persistent Storage solution (e.g., Hugging Face Persistent Storage, AWS S3, or Google Drive API). This guarantees that valuable user/clinician feedback is securely preserved across container restarts and can be automatically aggregated for future model retraining loops.
