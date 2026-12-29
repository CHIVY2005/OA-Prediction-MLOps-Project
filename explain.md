# Explaination of Files and Folders

This document provides an overview of the purpose and functionality of each file and folder in the restructured OA-Prediction-MLOps project.

## Root Level

- **.github/**: Contains GitHub-specific configurations (e.g., issue templates, workflows for CI/CD).
  - **workflows/**: CI/CD pipelines.
    - `ci.yml`: Automated testing (`pytest`) and linting (`flake8`) on Python 3.12.
    - `cd.yml`: Automated Docker build/push to GHCR and Git LFS sync to Hugging Face Space.
    - `keep-alive.yml`: Scheduled cron every 12 hours (`0 */12 * * *`) waking/verifying `/health` on Hugging Face Space.
- **configs/**: Configuration files for the project.
  - `config.yml`: Main configuration file defining data, model, and training parameters.
- **data/**: Stores the dataset used for training and evaluation.
  - `kneeKL224/`: The knee osteoarthritis dataset split into train, validation, and test sets.
  - `feedback/`: Dynamically generated folder storing user feedback images. Images are automatically sorted into `correct/` or `incorrect/grade_X/` directories for future retraining loops (this directory is ignored by git).
- **deployment/**: Contains all files related to deploying the model as a service.
  - **api/**: FastAPI application for serving predictions.
    - `main.py`: Entry point for the Hugging Face Space app; serves the Web UI at `/`, handles `/predict`, loads the model, generates Grad-CAM heatmaps, and sends Discord webhook monitoring events.
  - **docker/**: Docker-related files for containerization.
    - `docker-compose.yml`: Defines services for running the application with Docker Compose.
  - **web_ui/**: Web interface for interacting with the model.
    - `index.html`: Main HTML file served by FastAPI in production.
    - `assets/`: Static assets (CSS, JavaScript, images) for the web UI.
- **experiments/**: For research and experimentation.
  - **notebooks/**: Jupyter notebooks for data exploration and full training.
    - `01_data_exlporation.ipynb`: Initial data exploration, leakage check, and quick prototyping.
    - `02_colab_train_efficientnet_b0.ipynb`: End-to-end Google Colab 2-stage fine-tuning notebook (`EfficientNet-B0`, auto-download KneeKL224, evaluation & Grad-CAM).
  - `training_curves.png`: Loss, Validation Accuracy, Macro-F1, and QWK curves from the latest training run.
  - **mlruns/**: MLflow tracking data (automatically generated during training).
- **models/**: Stores trained model weights.
  - `best_knee_model.pth`: Production EfficientNet-B0 checkpoint (`15.60 MiB`, tracked via Git LFS; Test Acc `67.51%`, Macro-F1 `0.6706`, QWK `0.8199`).
- **pipelines/**: Scripts for orchestrating workflows (e.g., training, evaluation, deployment).
- **src/**: Core source code of the project (a reusable library).
  - **config_loader.py**: Loads and processes the configuration from `configs/config.yml`.
  - **data_loader.py**: Defines the dataset class and functions for loading and preparing data.
  - **model.py**: Contains functions to build and configure the model architecture.
  - **train.py**: Script to train the model.
  - **retrain.py**: Script to incrementally retrain/fine-tune the model using feedback data.
  - **utils.py**: Utility functions, including Grad-CAM for heatmap generation.
- **tests/**: Unit and integration tests.
- **monitoring/**: Contains monitoring and continuous training trigger components.
  - **drift_detection.py**: Runs Evidently AI data drift check on statistical image features (brightness, contrast, sharpness, shape) using clinician feedback vs validation datasets.
  - **reports/**: Contains generated Evidently AI drift reports (`drift_report.html` and `drift_report.json`).
- **dvc_remote/**: Local remote storage directory for DVC. Contains the actual large files tracked by DVC (ignored by Git).
- **.dvc/**: Configuration folder for DVC.

## Key Files

- `requirements.txt`: Single source of truth for all project dependencies (FastAPI, PyTorch, DVC, etc.).
- `README.md`: Overview of the project and instructions for getting started.
- `Dockerfile`: Root Dockerfile (`python:3.12-slim-bookworm`) used by Hugging Face Spaces and CD. It exposes port `7860` and runs `deployment.api.main:app`.
- `vercel.json` & `.vercelignore`: Static deployment config serving `deployment/web_ui/` on Vercel (`@vercel/static`).
- `MLOPS_JOURNEY.md`: Document detailing the MLOps journey and lessons learned.
- `change logs.md`: History of changes made to the project.
- `LICENSE`: License information.
- `.gitignore`: Specifies files and directories to be ignored by Git.
- `.env`: Local-only environment variables. In Hugging Face Spaces, configure `api_alerts_webhook` and `ai_prediction_webhook` in Space secrets instead.

## Notes

- The `src/` directory is designed to be importable as a module. The `deployment/api/main.py` adjusts the system path to import from `src`.
- The `experiments/` directory is isolated from the production code to keep the main repository clean.
- The `monitoring/` and `reports/` directories are placeholders for future work on model monitoring and reporting.
- The production user flow is hosted on Hugging Face Space at `https://huggingface.co/spaces/bindeptrai/OA-PREDICTON-MLOps`; users should open the Space app and upload images through the FastAPI-served Web UI.
