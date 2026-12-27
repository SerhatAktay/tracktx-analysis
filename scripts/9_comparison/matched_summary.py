#!/usr/bin/env python3
"""At the call number of each PINTS operating point, what does TrackTx's threshold curve give? (log-linear interpolation of the TrackTx
threshold series 2..100 against distal calls). Reads results/caller_scores.tsv (centre footprint) -> results/matched_summary.tsv"""
import os
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(os.environ.get("COMPARISON_DIR", Path(__file__).resolve().parents[2] / "results/comparison"))
d = pd.read_csv(HERE / "results/caller_scores.tsv", sep="\t")
d = d[d["mode"] == "centre"]
metrics = ["promoters_found", "weakest_promoters_found", "strongest_promoters_found", "h3k27ac_support", "h3k27ac_recall", "cap_all_support", "cap_all_recall", "cap_strong_distal_recall", "published_support", "published_recall"]
metrics = [m for m in metrics if m in d.columns and d[m].notna().any()]
rows = []
for sp, g in d.groupby("species"):
    curve = g[(g.tool == "TrackTx") & g.point.str.startswith("threshold")].sort_values("distal_calls")
    for r in g[g.tool == "PINTS"].itertuples():
        row = dict(species=sp, pints=f"{r.point}/{r.tier}", distal_calls=r.distal_calls)
        x = np.log10(curve.distal_calls.clip(lower=1).to_numpy())
        inside = x.min() <= np.log10(max(r.distal_calls, 1)) <= x.max()
        for m in metrics:
            pv = getattr(r, m)
            row[f"PINTS_{m}"] = pv
            row[f"TT_{m}"] = float(np.interp(np.log10(max(r.distal_calls, 1)), x, curve[m].to_numpy())) if inside else np.nan
        rows.append(row)
out = pd.DataFrame(rows)
out.to_csv(HERE / "results/matched_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
for sp, g in out.groupby("species"):
    print("==", sp)
    print(g.drop(columns="species").round(3).T.to_string(header=False))
