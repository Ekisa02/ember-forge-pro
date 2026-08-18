# Architecture Notes

Overview
- This repository demonstrates a minimal yet practical MLOps pattern:
  - A reproducible training pipeline using PyTorch and scikit-learn
  - A local file-based registry for tracking model versions and production promotion
  - A FastAPI inference service that dynamically loads the production model at startup

Components
- Training
  - Generates a synthetic dataset using scikit-learn (configurable feature count)
  - Fits a StandardScaler and persists it alongside the model
  - Trains a simple MLP with configurable hidden layers
  - Saves model.pt, scaler.joblib, and metadata.json to artifacts/models/vN/
  - Updates artifacts/registry.json and promotes the new version
- Serving
  - FastAPI app that loads production artifacts (model, scaler, metadata)
  - Provides endpoints for health checks, metadata, and prediction
- Registry
  - registry.json mapping versions to artifact directories
  - production pointer to the current production version

Promotion Strategy
- By default, the newest trained model is promoted to production.
- Swap the logic in Registry.register_version to add metrics-based rules (e.g., only promote if accuracy improves).

Extension Ideas
- Replace the local registry with MLflow Model Registry or a cloud-native registry
- Add feature stores (e.g., Feast) for consistent offline/online features
- Add CI/CD for tests, linting, and image builds
- Integrate model monitoring (latency, drift) and logging
- Persist datasets and artifacts to object storage (S3, GCS, Azure Blob)
