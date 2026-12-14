#!/usr/bin/env python3
"""
ecluster_checks.py -- stricter tests behind ecluster_biology.py.

  far      pairs on one chromosome 1 to 5 Mb apart (baseline for the range of co-response)
  genes    enhancer-gene co-response, clustered minus unclustered enhancers, with the interval from resampling whole clusters (members of one
           cluster are not independent) and, for unclustered enhancers, whole stitched regions
  top      one value per stitched region (median centred log2 fold change): top-ranked against all other regions (Mann-Whitney)
Outputs: data/ecluster_biology/{far_pairs,gene_coupling_clustered,top_regions_test}.tsv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import ana

spec = importlib.util.spec_from_file_location("e42", HERE / "ecluster_biology.py")
e42 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e42)


def boot_by_unit(x, y, unit, rng, n=2000):
    _, inv = np.unique(unit, return_inverse=True)
    s = np.zeros((inv.max() + 1, 6))
    np.add.at(s, inv, np.c_[x, y, x * x, y * y, x * y, np.ones_like(x)])
    w = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=n) @ s
    sx, sy, sxx, syy, sxy, k = w.T
    return (k * sxy - sx * sy) / np.sqrt((k * sxx - sx * sx) * (k * syy - sy * sy))


def main():
    rng = np.random.default_rng(0)
    FAR, GC, TOP = [], [], []
    for sp in e42.SPECIES:
        e = pd.read_csv(e42.OUT / f"enh_{sp}.tsv", sep="\t", dtype={"chr": str}).fillna({"host": ""})
        mid, ch, cl = e.mid.to_numpy(), e.chr.to_numpy().astype(str), e.cluster.to_numpy()
        R = e42.ranked(e.log2FoldChange)
        i = rng.integers(0, len(e), 3_000_000)
        j = rng.integers(0, len(e), 3_000_000)
        d = np.abs(mid[i] - mid[j])
        k = (ch[i] == ch[j]) & (d > 1_000_000) & (d <= 5_000_000)
        if k.sum() >= 200:
            i, j = i[k][:20000], j[k][:20000]
            r, lo, hi = e42.corr_ci(R[i], R[j], i, rng)
            FAR.append(dict(species=sp, lo_kb=1000, hi_kb=5000, n=len(i), r=r, r_lo=lo, r_hi=hi))
        sid, st = e42.stitch(e)
        s = e42.sample(sp)
        _, de = ana.gene_classes(s["dataset"], ana.hs_minutes(s))
        _, g = ana.genes_for(s["dataset"])
        g = g[g.gene_id.isin(de.index[de.log2FoldChange.notna()])].reset_index(drop=True)
        Rg = e42.ranked(de.log2FoldChange.reindex(g.gene_id).to_numpy())
        gl, gh = np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()
        Q = e42.all_pairs(mid, ch, g.tss.to_numpy(), g.chr.to_numpy().astype(str), 200000, False)
        ei, gi, dq = Q[:, 0], Q[:, 1], Q[:, 2]
        outside = (mid[ei] < gl[gi] - 1000) | (mid[ei] > gh[gi] + 1000)
        for a, b in ((0, 12500), (12500, 50000), (50000, 200000)):
            got = {}
            for name, m in (("clustered", cl[ei] >= 0), ("unclustered", cl[ei] < 0)):
                k = (dq > a) & (dq <= b) & outside & m
                if k.sum() < 40:
                    continue
                unit = cl[ei[k]] if name == "clustered" else sid[ei[k]]
                got[name] = (np.corrcoef(R[ei[k]], Rg[gi[k]])[0, 1], boot_by_unit(R[ei[k]], Rg[gi[k]], unit, rng), len(np.unique(unit)), int(k.sum()))
            if len(got) == 2:
                diff = got["clustered"][1] - got["unclustered"][1]
                GC.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, r_clustered=got["clustered"][0], r_unclustered=got["unclustered"][0],
                               difference=got["clustered"][0] - got["unclustered"][0], diff_lo=np.nanpercentile(diff, 2.5), diff_hi=np.nanpercentile(diff, 97.5),
                               clusters=got["clustered"][2], pairs_clustered=got["clustered"][3]))
        cen = e.log2FoldChange.to_numpy() - np.median(e.log2FoldChange)
        v = pd.Series(cen).groupby(sid).median()
        t = st.top.reindex(v.index).to_numpy()
        TOP.append(dict(species=sp, top_regions=int(t.sum()), other_regions=int((~t).sum()), median_top=v[t].median(), median_other=v[~t].median(),
                        frac_top_down=float((v[t] < 0).mean()), frac_other_down=float((v[~t] < 0).mean()), p=mannwhitneyu(v[t], v[~t]).pvalue))
    pd.set_option("display.width", 200)
    for name, rows in (("far_pairs", FAR), ("gene_coupling_clustered", GC), ("top_regions_test", TOP)):
        t = pd.DataFrame(rows)
        t.to_csv(e42.OUT / f"{name}.tsv", sep="\t", index=False)
        print("\n##", name)
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
