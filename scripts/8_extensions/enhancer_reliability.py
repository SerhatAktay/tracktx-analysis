#!/usr/bin/env python3
"""Reliability of each contrast's enhancer fold changes (rank r between replicate pairs, same enhancer) and pair co-response divided by it.
Run from the repository root after extension_contrasts.py."""
import importlib.util, re, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("x", HERE / "extension_contrasts.py"); x = importlib.util.module_from_spec(spec); spec.loader.exec_module(x)
def rel(b1, b2, t1, t2):
    ok = (b1 + b2 + t1 + t2) >= 20
    a, b = (pd.Series(np.log2((t + 1) / (c + 1))[ok]).rank() for c, t in ((b1, t1), (b2, t2)))
    return float(a.corr(b))
rows = []
for name, ds, brx, trx, enh in x.C:
    if not enh: continue
    B, T = x.libs(ds, brx), x.libs(ds, trx)
    z = [np.load(x.CACHE / f"{ds}__{n}.npz")["enh"] for n in (B[1], B[2], T[1], T[2])]
    rows.append(dict(contrast=name, reliability=rel(*z)))
for sp in ("human", "dog", "mouse", "drosophila", "arabidopsis"):
    r = pd.read_csv(x.ana.TT / f"results/figure_data/ecluster_biology/rep_{sp}.tsv", sep="\t")
    rows.append(dict(contrast=f"species {sp}", reliability=rel(*(r[c].to_numpy() for c in ("base1", "base2", "trt1", "trt2")))))
R = pd.DataFrame(rows)
p = pd.read_csv(x.OUT / "enhancer_pairs.tsv", sep="\t")
sp = pd.read_csv(x.ana.TT / "results/tables/supplement/enhancer_pair_coresponse.tsv", sep="\t")
sp = sp[(sp.group == "all") & (sp["filter"] == "all") & (sp.measure == "different replicate pairs")]
p = pd.concat([p, sp.assign(contrast="species " + sp.species)[["contrast", "hi_kb", "r"]]])
w = p.pivot_table(index="contrast", columns="hi_kb", values="r")
w = w.div(R.set_index("contrast").reliability, axis=0).join(R.set_index("contrast"))
w.to_csv(x.OUT / "enhancer_pairs_per_reliability.tsv", sep="\t")
print(w.round(2).to_string())
