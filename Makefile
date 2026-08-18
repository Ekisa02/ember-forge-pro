PY=python
PIP=pip
UVICORN=uvicorn
PACKAGE=ember_forge

.PHONY: setup train serve test fmt lint docker-api-build docker-api-run docker-train-build

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

train:
	$(PY) scripts/train.py --config config/config.yaml

serve:
	$(PY) scripts/serve.py

test:
	pytest -q

fmt:
	@echo "(add your formatter here, e.g., black)"

lint:
	@echo "(add your linter here, e.g., flake8)"

docker-api-build:
	docker build -f Dockerfile.api -t ember-forge-api:latest .

docker-api-run:
	docker run --rm -p 8000:8000 ember-forge-api:latest

docker-train-build:
	docker build -f Dockerfile.train -t ember-forge-train:latest .
