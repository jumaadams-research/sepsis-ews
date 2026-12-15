# Sepsis early warning with cross-hospital validation

Predict sepsis 6 hours before onset in the ICU, then ask the harder question: **does the model still work at a different hospital, and what does it take to make it transfer?**

Built on 40,331 ICU stays from two US hospital systems (PhysioNet/CinC 2019), with patient-level splits, leakage tests, the official challenge utility score, external validation in both directions, five domain-adaptation strategies, calibration, decision curves, alert burden, SHAP, subgroup analysis, a failure analysis, a FastAPI service, Docker and CI.

**Live demo:** https://jumaadams-research.github.io/sepsis-ews/ · **Report:** [docs/REPORT.md](docs/REPORT.md) · **Model card:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)

## Headline results

| LightGBM, utility (95% CI) | Tested at A | Tested at B |
|---|---:|---:|
| Trained at A | **0.380** [0.336, 0.417] | 0.316 [0.255, 0.365] (−17%) |
| Trained at B | 0.272 [0.215, 0.320] (−37%) | **0.433** [0.381, 0.478] |
| Trained at A + B | 0.384 | 0.427 |

* AUROC barely moves (0.81 → 0.80 A→B) while clinical utility drops; the frozen alert threshold is the main casualty.
* The hospitals are separable with AUROC 1.00 from routine data, mostly through **how often labs are ordered** (base excess 40× more often at A; troponin 15× more often at B).
* Unsupervised fixes (site normalisation, importance weighting, dropping measurement-process features) recover little. **10–25% labelled target data** pooled with the source closes 64–72% of the gap; multi-site training closes it.
* Half of the worst misses had onset within 6 h of ICU admission.
* Every headline number is recomputed from raw predictions with the official scoring formula (`scripts/verify_results.py`).

![Adaptation strategies](reports/figures/04_adaptation_strategies.png)

## Repository

```
src/sepsis_ews/   config, data layer, labels/censoring/splits, causal features, metrics (official utility),
                  models (LightGBM, LR, rules, adaptation), GRU-D, plotting
scripts/          01_data  02_train  03_grud  04_evaluate  05_explain  06_export
tests/            leakage guards (with a canary), utility equivalence + anchors, API contract
api/              FastAPI scoring service with per-hour TreeSHAP contributions
site/             static GitHub Pages demo (patient timelines, results, figures, report)
docs/             REPORT.md, MODEL_CARD.md
reports/          figures/, tables/ (every number in the report comes from here)
```

## Run it

```bash
pip install -e ".[deep,explain,serve,track,dev]"
# put the challenge folders at data/raw/training_setA and data/raw/training_setB
make data train grud evaluate explain export    # ~1.5 h on 2 CPU cores
make test
make serve                                       # http://localhost:8000/docs
docker build -t sepsis-ews . && docker run -p 8000:8000 sepsis-ews
```

Score a stay:

```bash
curl -X POST localhost:8000/score -H 'content-type: application/json' \
  -d '{"patient_id":"demo","records":[{"HR":96,"Resp":23,"SBP":101,"Temp":38.3,"Age":71,"Gender":1},
                                      {"HR":104,"Resp":25,"SBP":96,"Temp":38.6,"Lactate":2.4}]}'
```

The response holds hourly risk, alert flags at the frozen threshold, the first alert hour, and the top feature contributions for the latest hour. A test checks that scoring a prefix of a stay reproduces the same hours exactly (no look-ahead in the service).

## Stack
Python, Polars, DuckDB, LightGBM, PyTorch (GRU-D), SHAP, scikit-learn calibration, MLflow, FastAPI, Docker, pytest, ruff, GitHub Actions.

## Data and licence
Reyna MA et al., *Crit Care Med* 2020;48(2):210–217. Data CC BY 4.0 (not redistributed here, except 22 de-identified example stays in `site/data/demo.json`). Code MIT.

Juma Adams Awiti · ORCID 0009-0001-4548-2758
