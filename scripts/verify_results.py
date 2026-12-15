"""Independent re-check: recompute key results from cached predictions with the slow, line-by-line port of the
official scorer and sklearn metrics, and compare with reports/tables/results_all.csv."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from sepsis_ews.metrics import official_normalized_utility

ROOT = Path(__file__).resolve().parents[1]
P = pl.read_parquet(ROOT / "data/processed/preds_eval.parquet").filter(pl.col("fold") == 4).sort(["patient_id", "t"])
R = pl.read_csv(ROOT / "reports/tables/results_all.csv")
EXPS = [("lgbm@A", "A"), ("lgbm@A", "B"), ("lgbm@B", "B"), ("lgbm@B", "A"), ("lgbm@AB", "A"), ("lgbm@AB", "B"),
        ("logreg@A", "B"), ("logreg@B", "A"), ("news2@A", "B"), ("grud@A", "B"), ("grud@B", "A"), ("lgbm_noproc@A", "B"),
        ("lgbm_iw@B>A", "A"), ("ft_pooled_25pct@A>B", "B"), ("ft_pooled_25pct@B>A", "A")]
out, bad = {}, []
for exp, site in EXPS:
    r = R.filter((pl.col("experiment") == exp) & (pl.col("eval_site") == site)).row(0, named=True)
    q = P.filter(pl.col("site") == site)
    ys, ps = [], []
    for _, g in q.group_by("patient_id", maintain_order=True):
        ys.append(g["SepsisLabel"].to_numpy().astype(int)); ps.append(g[exp].to_numpy() >= r["threshold"])
    u = official_normalized_utility(ys, ps)
    auc = roc_auc_score(np.concatenate(ys), q[exp].to_numpy())
    ok = abs(u - r["utility"]) < 1e-6 and abs(auc - r["auroc"]) < 1e-6
    out[f"{exp} -> {site}"] = {"utility_recomputed": round(u, 6), "utility_table": round(r["utility"], 6),
                               "auroc_recomputed": round(auc, 6), "auroc_table": round(r["auroc"], 6), "match": ok}
    print(exp, site, out[f"{exp} -> {site}"], flush=True)
    if not ok:
        bad.append(exp)
json.dump(out, open(ROOT / "reports/tables/verification_recomputed.json", "w"), indent=1)
print("MISMATCHES:", bad)
