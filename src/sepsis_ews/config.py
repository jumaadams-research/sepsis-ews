"""Central constants: variable groups, paths, challenge utility parameters."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
MODELS = ROOT / "models"

PID = "patient_id"
SITE = "site"
T = "t"  # hours since ICU admission (row index within patient)
LABEL = "SepsisLabel"

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
DYNAMIC = VITALS + LABS
ALL_RAW = DYNAMIC + DEMOGRAPHICS

# Vitals that get rolling-window trend features
TREND_VARS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
WINDOWS = (6, 12, 24)

# PhysioNet/CinC 2019 utility parameters (official scoring code defaults)
DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0

# Censoring: hours at the end of a non-septic stay whose 6-h-ahead label is unobserved
NONSEPTIC_TAIL_CENSOR_H = 6

SEED = 2019
N_FOLDS = 5
TEST_FOLD = 4
VAL_FOLD = 3
