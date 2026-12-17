VENV ?= .venv
PY = PYTHONPATH=src $(VENV)/bin/python

install:
	python3 -m venv $(VENV) && $(VENV)/bin/pip install -r requirements-dev.txt

data:               ## generate 2,400 annotated synthetic thermograms
	$(PY) -m thermal.synth --out data/synthetic --n-per-class 600

train:              ## train on CPU (~15 min, 8 cores), reports in runs/local
	$(PY) -m thermal.train --data-dir data/synthetic --out runs/local

figures:            ## samples, preprocessing steps and Grad-CAM figures
	$(PY) -m thermal.visualize && $(PY) -m thermal.gradcam

test:
	$(VENV)/bin/python -m pytest

lint:
	$(VENV)/bin/ruff check . && $(VENV)/bin/ruff format --check .

serve:              ## inference API on http://localhost:8000/docs
	PYTHONPATH=src:. $(VENV)/bin/uvicorn api.main:app --reload

sagemaker:          ## train on AWS (BUCKET=... ROLE=arn:aws:iam::...)
	aws s3 sync data/synthetic s3://$(BUCKET)/thermal/synthetic
	$(PY) sagemaker/launch.py --bucket $(BUCKET) --role $(ROLE) --spot

.PHONY: install data train figures test lint serve sagemaker
