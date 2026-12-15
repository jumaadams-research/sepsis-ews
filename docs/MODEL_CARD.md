# Model card: sepsis early-warning, multi-site LightGBM (v1.0.0)

**Status: research prototype. Not a medical device. Not validated for clinical use.**

## Model
* Gradient-boosted trees (LightGBM 4), 288 causal features from hourly vitals, labs and demographics (`src/sepsis_ews/features.py`).
* File: `models/lgbm_at_AB.txt`; config and frozen threshold: `models/deploy.json`.
* Output: probability that sepsis onset (Sepsis-3, PhysioNet 2019 definition) occurs within the next 6 hours, updated every ICU hour.
* Alert threshold: 0.0248, chosen to maximise the PhysioNet 2019 normalised utility on pooled validation folds, then frozen.

## Intended use
Teaching and research on early-warning systems and dataset shift. Out of scope: any clinical decision, paediatric or non-ICU patients, hospitals not represented in training without local validation.

## Training data
PhysioNet/CinC 2019 training sets A and B (two US hospital systems), patient-level folds 0–2 (about 24,000 stays). Validation fold 3, test fold 4 (about 8,100 stays), all patient-disjoint.

## Performance (held-out test patients)

| Hospital | AUROC [95% CI] | AUPRC | Utility [95% CI] | Septic alerted by onset | Non-septic alerted | Alerts per patient-day |
|---|---|---:|---|---:|---:|---:|
| A | 0.809 [0.791, 0.827] | 0.105 | 0.384 [0.329, 0.427] | 86% | 48% | 5.6 |
| B | 0.860 [0.839, 0.877] | 0.154 | 0.427 [0.374, 0.471] | 80% | 29% | 3.5 |

Calibration: ECE 0.004 at both sites; calibration slope 1.03 (A), 1.24 (B).

## Known failure modes
* **New hospitals.** Single-site versions of this model lose 17–37% of utility at the other hospital; the alert threshold does not transfer. Validate and re-threshold locally before any use.
* **Early onset.** Half of the worst misses had sepsis onset within 6 h of ICU admission, when little data exists.
* **Measurement-process reliance.** About a quarter of the model's attribution comes from when and how often tests are ordered, which reflects local practice and clinician suspicion, not only physiology.
* **High alert volume** at the utility-optimal threshold; a suppression window and threshold review are needed for real workflows.

## Subgroups
Discrimination and alert rates by age band, sex and ICU unit are in `reports/tables/subgroups.csv`. No subgroup falls below 0.76 AUROC within its home hospital; groups with fewer than 50 septic patients have wide intervals.

## Ethical considerations
Data are de-identified and openly licensed (CC BY 4.0). Race and ethnicity are not available, so fairness across them cannot be assessed. False alarms carry real costs (alert fatigue, unnecessary antibiotics); misses carry higher ones.

## Author
Juma Adams Awiti (ORCID 0009-0001-4548-2758), December 2026.
