# API Reference

Base URL
- http://localhost:8000

Endpoints
- GET /health
  - 200 OK
  - { status: "ok" | "cold", model_version: number | null }

- GET /metadata
  - 200 OK
  - { model_version, input_dim, output_dim, metrics }

- POST /predict
  - Request: { inputs: number[][] }
  - Response: { predictions: number[], probabilities: number[][], model_version: number }

- POST /reload
  - Forces the server to reload the current production model
  - 200 OK: { status: "reloaded", model_version }
