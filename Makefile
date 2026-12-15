PY ?= python
export PYTHONPATH := src

.PHONY: all data train grud evaluate explain export test serve docker clean

all: data train grud evaluate explain export

data:       ## PSV -> Parquet, profiling, features (~1 min)
	$(PY) scripts/01_data.py
train:      ## baselines, LightGBM, adaptation, fine-tuning (~40 min on 2 CPU cores)
	$(PY) scripts/02_train.py
grud:       ## GRU-D (~5 min CPU per hospital; a Kaggle GPU allows bigger models)
	$(PY) scripts/03_grud.py --epochs 20
evaluate:   ## all clinical metrics + figures
	$(PY) scripts/04_evaluate.py
explain:    ## SHAP, subgroups, failure analysis
	$(PY) scripts/05_explain.py
export:     ## deploy.json, demo data for the static site
	$(PY) scripts/06_export.py
	$(PY) scripts/07_site.py
test:
	pytest -q
verify:     ## recompute headline numbers with the official scoring loop
	$(PY) scripts/verify_results.py
serve:
	uvicorn api.main:app --reload --port 8000
docker:
	docker build -t sepsis-ews . && docker run --rm -p 8000:8000 sepsis-ews
mlflow:
	mlflow ui --backend-store-uri ./mlruns
clean:
	rm -rf data/processed models mlruns reports/runs.jsonl
