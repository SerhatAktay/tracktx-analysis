#!/usr/bin/env python3
"""
enhancer_gene_replicates.py -- enhancer / gene co-response with and without shared libraries (Fig. 6C).

42 correlates each enhancer's heat shock fold change with that of nearby genes (genes that do not contain the enhancer) using all libraries.
Here each side comes from one replicate pair (replicate r: treated r over baseline r):
  'different replicate pairs'      enhancer from one pair, gene from the other, in both directions: no library is shared
  'same replicate pair'            both from the same pair: the same amount of data, with shared libraries
  'all libraries (current panel)'  both from all libraries, as in 42
Same enhancers, genes, distance bins, rank correlation and resampling over enhancers as 42. Kept as its own script so that 42's random
draws, and with them its reported intervals, do not change. Needs 42's replicate count caches (rep_<species>.tsv).

Output: data/ecluster_biology/enhancer_gene_replicates.tsv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "lib"), str(ROOT / "scripts/lib")]


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e42 = _mod("e42", HERE / "ecluster_biology.py")
ana = e42.ana
import common  # noqa: E402
oc = _mod("oc", ROOT / "scripts/5_cross_species/ortholog_conservation.py")


def main():
    man = common.load_datasets_manifest(str(ana.TT / "config"))
    rng = np.random.default_rng(0)
    rows = []
    for sp in e42.SPECIES:
        ds, e = e42.enhancers(sp)
        cache = pd.read_csv(e42.OUT / f"rep_{sp}.tsv", sep="\t", dtype={"chr": str})
        assert cache[["chr", "start", "end"]].equals(e[["chr", "start", "end"]].astype({"chr": str})), f"{sp}: enhancer count cache does not match; run 42"
        v = {r: np.log2((cache[f"trt{r}"] + 1) / (cache[f"base{r}"] + 1)).to_numpy() for r in (1, 2)}
        eok = (cache[["base1", "base2", "trt1", "trt2"]].sum(axis=1) >= 20).to_numpy()

        mins = ana.hs_minutes(e42.sample(sp))
        _, de = ana.gene_classes(ds, mins)
        _, g = ana.genes_for(ds)
        g = g[g.gene_id.isin(de.index[de.log2FoldChange.notna()])].reset_index(drop=True)
        row = man[(man.dataset_dir == ds) & man.arm_label.fillna("").isin(["", "WT"])].iloc[0]
        counts = common.load_replicate_counts(str(ana.RES), ds)
        sub = counts[(counts.condition == row.baseline_condition) | ((counts.condition == row.treated_condition) & (counts.timepoint == mins))]
        halves = oc.split_half_halves(counts, row.baseline_condition, row.treated_condition, mins, set(de.loc[g.gene_id].gene_name))
        halves = halves[~halves.index.duplicated()]
        total = sub.groupby("gene_id").body_count.sum()
        gok = (halves.reindex(g.gene_id).h1.notna() & (total.reindex(g.gene_id) >= 20)).to_numpy()
        G = {k: e42.ranked(halves.reindex(g.gene_id)[f"h{k}"].fillna(0).to_numpy()) for k in (1, 2)}
        E = {r: e42.ranked(v[r]) for r in (1, 2)}
        R, Rg = e42.ranked(e.log2FoldChange), e42.ranked(de.log2FoldChange.reindex(g.gene_id).to_numpy())

        mid, ch = e.mid.to_numpy(), e.chr.to_numpy().astype(str)
        gl, gh = np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()
        Q = e42.all_pairs(mid, ch, g.tss.to_numpy(), g.chr.to_numpy().astype(str), e42.BINS[-1], False)
        ei, gi, dist = Q[:, 0], Q[:, 1], Q[:, 2]
        outside = (mid[ei] < gl[gi] - 1000) | (mid[ei] > gh[gi] + 1000)
        for a, b in zip(e42.BINS[:-1], e42.BINS[1:]):
            k = (dist > a) & (dist <= b) & outside
            k2 = k & eok[ei] & gok[gi]
            if k2.sum() < 40:
                continue
            i, j = ei[k2], gi[k2]
            for measure, (g1, g2) in (("different replicate pairs", (2, 1)), ("same replicate pair", (1, 2))):
                r, lo, hi = e42.corr_ci(np.r_[E[1][i], E[2][i]], np.r_[G[g1][j], G[g2][j]], np.r_[i, i], rng)
                rows.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, measure=measure, n=int(k2.sum()), r=r, r_lo=lo, r_hi=hi))
            r, lo, hi = e42.corr_ci(R[ei[k]], Rg[gi[k]], ei[k], rng)
            rows.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, measure="all libraries (current panel)", n=int(k.sum()), r=r, r_lo=lo, r_hi=hi))
        print(sp, "done", flush=True)
    out = pd.DataFrame(rows)
    common.atomic_write_csv(out, e42.OUT / "enhancer_gene_replicates.tsv", sep="\t")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
