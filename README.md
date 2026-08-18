# ember-forge

A production-minded MLOps template that marries a FastAPI inference service with a PyTorch training pipeline, plus a lightweight local model registry for simple versioning and promotion.

Features
- FastAPI inference server with typed schemas, health checks, and metadata endpoints
- PyTorch training pipeline with reproducible configuration and CPU-friendly defaults
- Lightweight, file-based model registry with versioning and simple promotion
- Automated pre/post-processing using scikit-learn (StandardScaler)
- Modular Python package structure under src/
- Dockerfiles for serving and training
- Makefile for common workflows (setup, train, serve, test)
- Pytest unit tests for training and serving

High-level Architecture
- Data/Features: Synthetic classification dataset (configurable) produced on-the-fly
- Training: PyTorch MLP classifier with scikit-learn scaling and metrics
- Registry: Local JSON index mapping versions to artifacts
- Artifacts: Versioned directories containing model.pt, scaler.joblib, and metadata.json
- Serving: FastAPI app loads "production" model from registry at startup

ASCII Diagram

  +---------------------+         +---------------------+          +---------------------+
  |   Data/Features     |  --->   |  Training Pipeline  |  --->    |   Artifact Store    |
  |  (synthetic, cfg)   |         | (PyTorch + Sklearn) |          | (models/vN/*)       |
  +---------------------+         +----------+----------+          +----------+----------+
                                              |                                |
                                              v                                v
                                      +---------------+               +--------------------+
                                      |  Registry     |<------------- |  FastAPI Serving   |
                                      | (registry.json)|              | (loads production) |
                                      +---------------+               +--------------------+

Directory Layout
- config/config.yaml - Training/serving configuration
- src/ember_forge - Core Python package
  - data/ - Data generation and preprocessing
  - models/ - PyTorch model definitions
  - training/ - Training pipeline orchestration
  - registry/ - Lightweight local model registry
  - serving/ - FastAPI app and Pydantic schemas
  - utils/ - Logging and configuration helpers
- artifacts/ - Created at runtime (versioned model artifacts and registry)
- scripts/ - CLI entry points
- tests/ - Pytest suite
- docs/ - Extra documentation (architecture, API)

Quickstart
1) Prerequisites
- Python 3.11+
- CPU-only is fine; PyTorch installs the appropriate build automatically

2) Install
- python -m venv .venv && source .venv/bin/activate
- pip install --upgrade pip
- pip install -r requirements.txt

3) Train a model
- make train
  - Produces artifacts/models/v1/ with model.pt, scaler.joblib, metadata.json
  - Updates artifacts/registry.json and promotes the new version to production

4) Serve the API
- make serve
- Open http://localhost:8000/docs for interactive Swagger UI

5) Example request
- curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"inputs": [[0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.7, 0.2, -0.4, 0.3, 0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.7, 0.2, -0.4, 0.3]]}'

Configuration
- Edit config/config.yaml to adjust features, network size, epochs, batch size, and train/test split.
- Environment variables can override select settings (see src/ember_forge/config.py).

Docker
- Build and run serving container: make docker-api-build && make docker-api-run
- Build training container: make docker-train-build (then run with your desired command)

Testing
- pip install -r requirements.txt
- make test

Notes
- Local registry is intentionally simple for clarity; upgrade to MLflow, ModelDB, or a cloud registry for production environments.
- The sample project is CPU-optimized for portability; enable GPUs if available for larger workloads.

License
- MIT (replace or update as needed for your organization)
