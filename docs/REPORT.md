# Can a sepsis model trained at one hospital warn six hours early at another?

**Juma Adams Awiti** · December 2026 · PhysioNet/Computing in Cardiology Challenge 2019 data

## Summary

A LightGBM early-warning model reaches a normalised utility of 0.380 at hospital A and 0.433 at hospital B on held-out patients. For context, the challenge's winning entry scored 0.433 and 0.434 on hidden test sets from the same two hospital systems, and −0.123 on a third hospital it had never seen (Reyna & Clifford, arXiv:2012.11013; different test patients, so the numbers are indicative, not directly comparable). Moved to the other hospital with its alert threshold frozen, it keeps most of its ranking ability (AUROC 0.81 → 0.80 and 0.86 → 0.76) but loses **17% (A→B) and 37% (B→A) of its clinical utility**. In the B→A direction the frozen threshold fires on 73% of non-septic patients, almost double the alert burden of the local model.

The two hospitals are perfectly separable from routine data alone (domain-classifier AUROC 1.00), driven mostly by *how often* things are measured rather than by patient physiology. That is why the classic unsupervised fixes barely help: site-wise normalisation changes nothing, importance weighting collapses to an effective sample size of 3–6%, and dropping measurement-process features recovers only part of the gap (A→B 0.316 → 0.342). What recovers it is **labelled data from the new hospital**: pooling the source data with 25% of the target's training patients reaches 0.391 and 0.350 (64–72% of the gap closed), and a model trained on both hospitals matches each hospital's own local model (0.427 vs 0.433 at B; 0.384 vs 0.380 at A).

Practical message: validate at the deployment site, re-select the alert threshold there, and budget for local labels. Discrimination metrics alone (AUROC) hide most of the damage.

## 1. Question and data

**Question.** Can a model trained at one hospital predict sepsis 6 hours before clinical onset at a different hospital, and what does it take to make it transfer?

**Data.** PhysioNet/CinC 2019 training sets A and B: hourly vitals, labs and demographics from ICU stays at two separate US hospital systems, with Sepsis-3 onset labels. The open-access set has 20,336 patients in A and 20,000 in B; the GitHub mirror used here was missing 5 B patients (19,995 used). PhysioNet itself was not reachable from the build environment; `scripts/01_data.py` reads the official folder layout unchanged.

| | Hospital A | Hospital B |
|---|---:|---:|
| Patients | 20,336 | 19,995 |
| Patient-hours | 790,215 | 761,824 |
| Septic stays | 8.8% | 5.7% |
| Median ICU stay (h) | 39 | 38 |
| Median age | 64.7 | 62.0 |
| Male | 58.2% | 53.7% |
| ICU unit not recorded | 46.8% | 30.5% |

**The sites measure differently.** Hospital A records base excess 40× more often than B, HCO3 50×, chloride 13× and FiO2 6×; B records troponin 15× more often, glucose 1.8× and diastolic pressure 1.7×; EtCO2 is never recorded at A. Vitals are sampled almost identically (ratio 0.87–1.02).

![Lab sampling](../reports/figures/01_lab_sampling_ratio.png)

## 2. Leakage-safe design

* **Patient-level splits only.** Each patient is hashed (SHA-1 of the id) into one of five folds: folds 0–2 train, fold 3 validation (early stopping, calibration, threshold), fold 4 test. A test asserts no patient appears in two folds.
* **Prediction target.** The challenge label is 1 from 6 h before onset; onset is `first label + 6 h`. Stays labelled from hour 0 (onset within the first 6 ICU hours) are flagged as left-censored (203 in A, 223 in B).
* **Censoring.** Training excludes septic hours later than onset + 3 h (detection, not prediction) and the last 6 h of non-septic stays, whose "no sepsis in the next 6 h" label is unobserved after discharge. Evaluation always scores every hour, as the official scorer does.
* **Causal features, enforced by tests.** `tests/test_leakage.py` recomputes features on truncated stays and on stays whose future is scrambled; any feature whose past value changes fails the build. A deliberately leaky backward-fill feature is included as a canary to prove the check catches leakage.
* **Utility score verified.** The challenge utility is implemented vectorised and checked against a direct port of the official loop and against hand-computed anchor values (correct alert 6 h early = +1, miss at onset + 3 h = −2, false alarm = −0.05).

## 3. Features (288)

For each of 34 vitals and labs: last value carried forward, hours since last measured, measurements so far, measured-this-hour flag, and change since the previous measurement. For seven core vitals: trailing 6/12/24 h mean, SD, min, max and OLS slope. Clinical scores: qSOFA (2 of 3 criteria; mentation is not recorded), partial SOFA (respiratory via SpO2/FiO2, coagulation, liver, cardiovascular, renal) and its 24 h rise, a NEWS2-style score and its rise. Derived: shock index, pulse pressure, BUN/creatinine, SpO2/FiO2. Context: age, sex, ICU unit, hospital-to-ICU time, ICU hour. 102 of the 288 describe the measurement process (timing and counts) rather than physiology.

## 4. Models

| Family | Detail |
|---|---|
| Rule baselines | qSOFA, NEWS2-style score, 24 h SOFA rise (Platt-calibrated on source validation; ranking unchanged) |
| Logistic regression | 58 clinically motivated features, median imputation, L2 |
| LightGBM | all 288 features, early stopping on validation AUPRC |
| GRU-D | decay-based recurrent network on raw irregular series (34 inputs + masks + time since observation + log ICU hour), 32k parameters, CPU-trained; code runs unchanged on a Kaggle GPU |

Experiments, parameters and validation scores are logged with MLflow (`mlruns/`, `make mlflow`) and to `reports/runs.jsonl`.

## 5. Results

The threshold for every model is the one that maximises utility on the **training** hospital's validation fold, then frozen. Brackets are 95% patient-bootstrap intervals (200 resamples).

| Model | Train → test | AUROC | AUPRC | Utility | Septic patients alerted by onset | Alerts per patient-day |
|---|---|---:|---:|---:|---:|---:|
| qSOFA | A → A | 0.565 | 0.024 | −0.016 | 94% | 9.0 |
| NEWS2-style | A → A | 0.639 | 0.033 | 0.082 | 79% | 4.3 |
| | B → B | 0.710 | 0.041 | 0.139 | 70% | 2.6 |
| Logistic regression | A → A | 0.726 | 0.081 | 0.276 [0.230, 0.320] | 68% | 4.2 |
| | A → B | 0.741 | 0.060 | 0.278 [0.222, 0.329] | 63% | 3.4 |
| | B → B | 0.760 | 0.068 | 0.311 [0.259, 0.361] | 66% | 2.7 |
| | B → A | 0.698 | 0.060 | 0.189 [0.134, 0.237] | 74% | 7.1 |
| GRU-D | A → A | 0.762 | 0.074 | 0.286 [0.241, 0.331] | 64% | 4.5 |
| | A → B | 0.723 | 0.046 | 0.143 [0.098, 0.189] | 43% | 1.4 |
| | B → B | 0.791 | 0.107 | 0.295 [0.246, 0.339] | 62% | 2.0 |
| | B → A | 0.674 | 0.044 | 0.182 [0.138, 0.227] | 61% | 4.1 |
| **LightGBM** | A → A | 0.810 [0.790, 0.829] | 0.105 | **0.380** [0.336, 0.417] | 77% | 3.9 |
| | A → B | 0.799 [0.774, 0.823] | 0.072 | **0.316** [0.255, 0.365] | 65% | 2.5 |
| | B → B | 0.861 [0.840, 0.878] | 0.153 | **0.433** [0.381, 0.478] | 87% | 4.0 |
| | B → A | 0.759 [0.739, 0.780] | 0.081 | **0.272** [0.215, 0.320] | 91% | 7.6 |
| LightGBM, both hospitals | A+B → A | 0.809 | 0.105 | 0.384 [0.329, 0.427] | 86% | 5.6 |
| | A+B → B | 0.860 | 0.154 | 0.427 [0.374, 0.471] | 80% | 3.5 |

![Internal vs external](../reports/figures/04_internal_vs_external.png)

**What the table says.**

1. **The best model loses the most.** LightGBM is the strongest model at home and drops 17% (A→B) and 37% (B→A) of utility at the other hospital. GRU-D drops 50% and 38%.
2. **AUROC understates the damage.** A→B AUROC falls by 0.01 while utility falls by 0.06; most of the loss is calibration and threshold, not ranking.
3. **Simpler models can travel better, but not reliably.** Logistic regression loses nothing A→B (0.276 → 0.278) yet loses 39% B→A (0.311 → 0.189). NEWS2 is a fixed rule, so its different scores at A (0.082) and B (0.139) reflect the two patient populations, not transfer.
4. **qSOFA is not an early-warning tool here**: near-zero or negative utility at both sites, alerting on 87–94% of patients.
5. **GRU-D underperforms gradient boosting** on this data, as in the challenge itself, where tree models on engineered features dominated. It is also the worst-calibrated model (ECE 0.06–0.14, against ≤ 0.008 for LightGBM and ≤ 0.015 for every other model).

### 5.1 Why performance drops

* **The hospitals are trivially distinguishable.** A LightGBM domain classifier separates A from B with AUROC 1.000; its top features are measurement-process ones (hours since HCO3, base excess, calcium and DBP were measured) plus values that exist only at one site (EtCO2). Removing the 102 process features does not reduce separability (AUROC still 1.000): the pattern of *which* labs have ever been measured is visible in the value columns too.
* **Threshold shift.** The utility-optimal threshold moves between sites. The B-trained model's threshold (0.015) alerts 7.6 times per patient-day at A and flags 73% of non-septic A patients, versus 38% for A's own model. Re-optimising the threshold on A's test set would recover only part of the loss (0.296 vs 0.272), so the ranking itself also degrades in that direction.
* **Feature reliance shifts.** The A model's measurement-process features carry 24.5% of total |SHAP| at A and 26.5% at B: it leans slightly more on measurement habits exactly where those habits differ.

![Threshold shift](../reports/figures/04_threshold_shift.png)

### 5.2 What recovers it

| Strategy (LightGBM) | A → B utility | B → A utility | Needs target labels |
|---|---:|---:|---|
| Source model, no adaptation | 0.316 | 0.272 | no |
| Drop measurement-process features | **0.342** | 0.288 | no |
| Site-wise robust normalisation | 0.314 | 0.286 | no (unlabelled stats) |
| Site-norm + drop process | 0.333 | 0.287 | no |
| Importance weighting (domain classifier) | 0.312 | **0.305** | no (unlabelled) |
| Recalibrate + re-threshold on 5% of target | 0.245 | 0.293 | 5% |
| Continue boosting on 5% of target | 0.295 | 0.286 | 5% |
| Pooled source + 10% of target | 0.343 | 0.350 | 10% |
| Pooled source + 25% of target | **0.391** | **0.350** | 25% |
| Trained on both hospitals | 0.427 | 0.384 | all |
| Local model (target only, all training data) | 0.433 | 0.380 | all |

![Adaptation](../reports/figures/04_adaptation_strategies.png)

* **Unsupervised fixes give small, inconsistent gains.** Dropping process features helps A→B most (+0.026) at a small internal cost; importance weighting helps B→A (+0.033) but its weights collapse (effective sample size 3% A→B, 6% B→A) because the domains barely overlap.
* **Small labelled slices are noisy.** With 2–5% of target patients (12–51 septic stays), recalibration and fine-tuning are unstable and can be worse than doing nothing; a model trained on the slice alone is far worse.
* **10–25% labelled target data is what works.** Pooling it with the source data closes 64–72% of the gap to the local model; continuing to boost the source model is the next best.
* **Multi-site training removes the problem for the sites it has seen**: the pooled A+B model matches each local model. This is the deployed model.

![Fine-tune curve](../reports/figures/04_finetune_curve.png)

### 5.3 Clinical evaluation

* **Calibration.** Within a hospital, LightGBM is well calibrated (ECE ≤ 0.005, slope 0.83–0.90). Transferred, the slope falls to 0.67–0.75 (over-confident); logistic recalibration on 5% of the target restores slope 0.80–0.91 but does not fix the threshold problem on its own.
* **Decision curves.** The local model gives the highest net benefit at every threshold. The transferred model is close below about 5% risk but falls below zero (worse than alerting no one) above roughly 10–12%; recalibration on 5% of the target lifts it back towards zero there. NEWS2 adds benefit only below about 5%.
* **Alert burden and lead time.** Read at a fixed 80% patient-level sensitivity, LightGBM needs 2.3 (B) to 4.4 (A) alerts per patient-day locally and 3.7–4.5 when transferred, with a median first alert 20–31 h before onset. Hourly re-alerting inflates these counts; a 6 h suppression window is implemented in `metrics.alert_stats(refractory_h=6)` for deployment planning.

![Alert burden](../reports/figures/04_alert_burden.png)

### 5.4 Explainability and fairness

* **Global drivers** (SHAP, A model): ICU hour, hours since FiO2 was last measured, ICU unit, creatinine, hospital-to-ICU time, number of SpO2 readings, BUN, hours since lactate, 24 h minimum respiratory rate, WBC and 6 h maximum temperature. Four of the top twelve describe measurement habits, not physiology.
* **Subgroups.** AUROC varies by subgroup (A model at A: 0.78 in 65–79 year-olds vs 0.86 in 18–44); after transfer B→A, sensitivity stays above 80% in every age, sex and unit group, but the false-alarm rate in non-septic MICU patients reaches 79%. Groups with under 50 septic patients have wide uncertainty; see `reports/tables/subgroups.csv`.

![Subgroups](../reports/figures/05_subgroups.png)

### 5.5 The 50 worst false negatives (A model at B)

| | Detected septic (n = 167) | 50 worst missed |
|---|---:|---:|
| Median hours of data before onset | 61 | 8 |
| Median lab results before onset | 71 | 15 |
| Median peak NEWS2 | 8 | 4 |
| Median peak partial SOFA | 5 | 1.5 |
| Onset within the first 6 ICU hours | 8% | 48% |

Categories: 24 had onset within about 6 h of ICU admission (no window in which to warn), 19 had abnormal physiology the model did not weight enough, 4 had almost no labs before onset, 3 were physiologically quiet. Most misses are a data-availability problem, not a modelling one; the useful next step for those 24 is a pre-ICU (emergency department or ward) model.

## 6. Limitations

* The same validation fold is used for early stopping and for choosing the alert threshold, which makes internal thresholds slightly optimistic; test folds were never used for any choice.
* AUPRC is scikit-learn's average precision, which can differ slightly from the challenge's own AUPRC routine; utility and AUROC were re-checked against the official formulas (`reports/tables/verification_recomputed.json`).

* Two hospitals are the minimum for a transfer study; claims about "a new hospital" generalise from one pair.
* PhysioNet 2019 labels are a retrospective Sepsis-3 approximation; antibiotic and culture timing are not released.
* GRU-D was trained on CPU with a modest budget (20 epochs, 64 hidden units); more tuning on a GPU may narrow its gap to LightGBM, though it is unlikely to fix transfer.
* Alert counts are hourly and unsuppressed in the headline table.
* 5 of B's 20,000 patients were absent from the mirror used.

## 7. Verification

* Utility code matches the official scorer line by line and reproduces its documented worked example (3.3889).
* 15 headline results were recomputed from the raw hourly predictions with the slow per-patient official loop: all match the tables exactly.
* On real data: ICU hour increases by exactly 1 between consecutive rows for every patient; no label reverts from 1 to 0; no patient is in two folds or two hospitals; labelled fine-tuning slices come only from training folds; the truncate-and-scramble leakage test passes on 15 real patients.

## 8. Reproduce

```
make data train grud evaluate explain export   # about 1.5 h on 2 CPU cores
make test                                       # leakage, utility and API tests
make serve                                      # FastAPI on :8000
```

Data: Reyna MA et al. Early prediction of sepsis from clinical data: the PhysioNet/Computing in Cardiology Challenge 2019. *Crit Care Med* 2020;48(2):210–217. Data licence CC BY 4.0.
