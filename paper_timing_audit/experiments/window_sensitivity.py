"""Evaluation-window sensitivity of the leakage-injection results (abstract and Sect. 5.3 of the paper).
Recomputes RMSE ratios over all 31 quarters and without 2020-2022 (19 quarters) from the per-forecast
predictions of leakage_injection.py (four families) and leaky_refit.py.
Usage: python experiments/window_sensitivity.py <results dir>
Reads <dir>/injection_preds.csv.gz if present; otherwise builds it from the *_preds.npy files that
leakage_injection.py writes (leakage_injection_preds.npy = Elastic Net, fam_<family>_preds.npy).
Writes <dir>/window_sensitivity.csv and prints a summary."""
import sys, numpy as np, pandas as pd
from pathlib import Path
D = Path(sys.argv[1])
qs = [str(q) for q in pd.period_range("2019Q1", "2026Q3", freq="Q") for h in (1, 2, 3)]
gz = D/"injection_preds.csv.gz"
if not gz.exists():
    files = {"elastic_net": D/"leakage_injection_preds.npy", "ridge": D/"fam_ridge_preds.npy",
             "random_forest": D/"fam_random_forest_preds.npy", "gradient_boosting": D/"fam_gradient_boosting_preds.npy"}
    rows = []
    for fam, f in files.items():
        d = np.load(f, allow_pickle=True).item()
        for (kind, s, dr), p in d["preds"].items():
            rows.append(pd.DataFrame({"family": fam, "kind": kind, "share": s, "draw": dr, "quarter": qs,
                                      "h": d["H"], "y": d["y"], "pred": p}))
    pd.concat(rows).to_csv(gz, index=False, float_format="%.10g")
P = pd.read_csv(gz)
P["year"] = P.quarter.str[:4].astype(int)
windows = {"all_31q": lambda df: df, "excl_2020_2022_19q": lambda df: df[~df.year.isin([2020, 2021, 2022])]}
rmse = lambda df, col="pred": float(np.sqrt(np.mean((df.y-df[col])**2)))
out = []
for (fam, kind), g in P.groupby(["family", "kind"], sort=False):
    for w, f in windows.items():
        gw = f(g); base = rmse(gw[(gw.share == 0) & (gw.draw == 0)])
        for s, gs in gw[gw.share > 0].groupby("share"):
            r = [rmse(gd)/base for _, gd in gs.groupby("draw")]
            out.append(dict(family=fam, kind=kind, window=w, share=s, ratio_min=min(r), ratio_max=max(r), n_draws=len(r)))
L = D/"leaky_refit_preds.csv"
if L.exists():
    R = pd.read_csv(L); R["year"] = R.quarter.str[:4].astype(int)
    for w, f in windows.items():
        Rw = f(R)
        for col in ("leaky_fixed", "leaky_refit"):
            r = rmse(Rw, col)/rmse(Rw, "valid")
            out.append(dict(family="elastic_net", kind="quarter_start_"+col, window=w, share=1.0, ratio_min=r, ratio_max=r, n_draws=1))
O = pd.DataFrame(out); O.to_csv(D/"window_sensitivity.csv", index=False)
full = O[O.share == 1.0].pivot_table(index=["family", "kind"], columns="window", values="ratio_min", sort=False)
print("Full-dose RMSE ratios (leaky/valid):"); print(full.round(3).to_string())
rng = O[(O.kind == "month_end")].groupby("window").agg(lo=("ratio_min", "min"), hi=("ratio_max", "max"))
print("\nMonth-end dating, all doses and draws, all four families:"); print(rng.round(3).to_string())
