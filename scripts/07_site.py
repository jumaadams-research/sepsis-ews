"""Step 7 - assemble the static site: figures, headline numbers, and report.html rendered from docs/REPORT.md."""
import json
import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
site = ROOT / "site"
(site / "figures").mkdir(parents=True, exist_ok=True)
for f in (ROOT / "reports" / "figures").glob("*.png"):
    shutil.copy(f, site / "figures" / f.name)

d = json.loads((site / "data" / "demo.json").read_text())  # NaN is accepted on read, never written
R = {(r["experiment"], r["eval_site"]): r for r in d["results"]}
drop_ab = 1 - R[("lgbm@A", "B")]["utility"] / R[("lgbm@A", "A")]["utility"]
drop_ba = 1 - R[("lgbm@B", "A")]["utility"] / R[("lgbm@B", "B")]["utility"]
d["headline"] = f"A sepsis model loses up to {round(drop_ba * 100)}% of its clinical value at a new hospital"
d["kpis"] = [
    {"v": f"{R[('lgbm@B', 'B')]['utility']:.3f}", "l": "Utility at home (LightGBM, hospital B)"},
    {"v": f"{R[('lgbm@B', 'A')]['utility']:.3f}", "l": f"Same model at hospital A (−{round(drop_ba * 100)}%)"},
    {"v": f"−{round(drop_ab * 100)}%", "l": "Utility drop in the A to B direction"},
    {"v": "1.00", "l": "AUROC for telling the hospitals apart"},
    {"v": f"{R[('lgbm@AB', 'B')]['utility']:.3f}", "l": "Trained on both hospitals, tested at B"},
]
def clean(x):
    if isinstance(x, float) and x != x:
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


(site / "data" / "demo.json").write_text(json.dumps(clean(d), separators=(",", ":"), allow_nan=False))

md = (ROOT / "docs" / "REPORT.md").read_text().replace("../reports/figures/", "figures/")
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
body = re.sub(r"<table>", '<div class="scroll"><table>', body).replace("</table>", "</table></div>")
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sepsis Transfer Report</title>
<link href="https://fonts.googleapis.com/css2?family=Nunito:wght@400;700;800;900&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light;--bg:#ffffff;--ink:#1d1a24;--ink2:#5f5868;--line:#e7e4ea;--a:#257de0;--soft:#f6f4f8}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 Nunito,"Segoe UI Rounded",system-ui,sans-serif;overflow-x:clip}}
main{{max-width:880px;margin:0 auto;padding:32px max(5vw,16px) 64px}}
h1{{font-size:clamp(30px,4vw,44px);font-weight:900;line-height:1.08;letter-spacing:-.02em;text-wrap:balance}}
h2{{font-size:26px;font-weight:900;margin-top:2em;letter-spacing:-.01em}}h3{{font-size:20px;font-weight:800;margin-top:1.6em}}
a{{color:var(--a)}}.back{{font-weight:800}}
img{{max-width:100%;height:auto;background:#fff;border:1px solid var(--line);border-radius:16px;padding:8px;margin:8px 0}}
.scroll{{overflow-x:auto;margin:12px 0}}table{{border-collapse:collapse;width:100%;font-size:15px}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left}}th{{color:var(--ink2);font-weight:800}}
td{{font-variant-numeric:tabular-nums}}pre{{overflow-x:auto;background:var(--soft);padding:12px;border-radius:12px}}
code{{overflow-wrap:anywhere;font-family:inherit;background:var(--soft);padding:1px 5px;border-radius:6px}}
@media(max-width:600px){{table{{font-size:13px}}th,td{{padding:6px 4px}}}}
</style></head><body><main><p><a class="back" href="index.html">Back to the demo</a></p>{body}</main></body></html>"""
(site / "report.html").write_text(html)
print("site ready:", sorted(p.name for p in site.iterdir()))
