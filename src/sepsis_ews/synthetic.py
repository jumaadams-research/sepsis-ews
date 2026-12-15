"""Small synthetic cohort with the PhysioNet 2019 schema, for tests, CI and Docker smoke runs.

It is *not* realistic data: values are random walks with site-specific
measurement frequency, and septic patients drift towards abnormal physiology.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from .config import ALL_RAW, LABEL, LABS, PID, SITE, T, VITALS

_BASE = {"HR": 85, "O2Sat": 97, "Temp": 37, "SBP": 122, "MAP": 82, "DBP": 63, "Resp": 18, "EtCO2": 33,
         "BaseExcess": 0, "HCO3": 24, "FiO2": 0.4, "pH": 7.39, "PaCO2": 40, "SaO2": 93, "AST": 60, "BUN": 22,
         "Alkalinephos": 90, "Calcium": 8, "Chloride": 105, "Creatinine": 1.3, "Bilirubin_direct": 0.5,
         "Glucose": 135, "Lactate": 2, "Magnesium": 2, "Phosphate": 3.5, "Potassium": 4.1,
         "Bilirubin_total": 1.2, "TroponinI": 0.5, "Hct": 31, "Hgb": 10.5, "PTT": 38, "WBC": 11,
         "Fibrinogen": 280, "Platelets": 200}
_DRIFT = {"HR": 2.0, "Resp": 0.6, "Temp": 0.08, "SBP": -2.0, "MAP": -1.5, "Lactate": 0.15, "WBC": 0.4,
          "Platelets": -6, "Creatinine": 0.05}


def make_cohort(n_patients: int = 60, seed: int = 0, septic_rate: float = 0.3) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_patients):
        site = "A" if i % 2 == 0 else "B"
        n = int(rng.integers(12, 80))
        septic = rng.random() < septic_rate
        onset = int(rng.integers(8, n + 3)) if septic else None
        lab_p = 0.08 if site == "A" else 0.15
        vit_p = 0.9 if site == "A" else 0.75
        cur = {k: v * (1 + 0.05 * rng.standard_normal()) for k, v in _BASE.items()}
        age = float(rng.integers(18, 90)); sex = float(rng.integers(0, 2))
        unit = rng.integers(0, 3)
        for t in range(n):
            row = {}
            for k in VITALS + LABS:
                drift = _DRIFT.get(k, 0) if (septic and t >= onset - 10) else 0
                cur[k] = cur[k] + drift + 0.02 * abs(_BASE[k]) * rng.standard_normal()
                p = vit_p if k in VITALS else lab_p
                row[k] = float(cur[k]) if rng.random() < p else None
            row.update({"Age": age, "Gender": sex, "Unit1": 1.0 if unit == 1 else (0.0 if unit == 2 else None),
                        "Unit2": 1.0 if unit == 2 else (0.0 if unit == 1 else None), "HospAdmTime": -1.0,
                        "ICULOS": float(t + 1), LABEL: int(septic and t >= onset - 6),
                        PID: f"s{i:05d}", SITE: site, T: t})
            rows.append(row)
    df = pl.DataFrame(rows, schema_overrides={c: pl.Float32 for c in ALL_RAW})
    return df.with_columns(pl.col(LABEL).cast(pl.Int8), pl.col(T).cast(pl.Int32)).sort([PID, T])
