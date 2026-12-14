#!/usr/bin/env python3
"""arabidopsis_agreement.py -- does the Arabidopsis heat shock response agree with the animal ones, gene by gene?

Genes are joined through the human gene: config/orthologs_arabidopsis_1to1.tsv (strictly one-to-one human / Arabidopsis pairs,
0_cohort/build_arabidopsis_orthologs.py) and config/orthologs_1to1.tsv (human to dog, mouse, Drosophila). Same shrunk log2 fold changes
and contrasts as ortholog_baselines.py. Rule set before any correlation was computed: Arabidopsis is shown only if every animal comparison
has at least 500 pairs measured in both.

Output tables/cross_species/ortholog_baselines/arabidopsis.tsv, one row per value:
  comparison 'correlation'   Spearman rho of Arabidopsis against each animal (95% bootstrap interval over genes; chance_975 = 97.5th
                             percentile of |rho| over shuffles of the gene pairing), and of every animal pair on all its orthologs
                             (gene_set 'all') and on the genes that also have an Arabidopsis partner (gene_set 'plant_shared'): the control
                             for whether this gene set by itself gives low agreement
  comparison 'reliability'   split-half reliability of each dataset (as in ortholog_conservation.py), all tested genes and plant_shared

Usage: python3 arabidopsis_agreement.py --results-dir R --config-dir C --deseq2-table T --outdir O
"""
import argparse
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common  # noqa: E402

_sp = importlib.util.spec_from_file_location("oc", HERE / "ortholog_conservation.py")
oc = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(oc)

CONTRASTS = {"human": ("human_K562_GSE89230_2017", 30, ""), "mouse": ("mouse_MEF_GSE183243", 60, "WT"), "dog": ("dog_DH82_GSE274105", 30, ""),
             "drosophila": ("drosophila_S2Rplus_GSE244231", 20, ""), "arabidopsis": ("arabidopsis_GSE128698", 5, "")}
ANIMALS = ["human", "mouse", "dog", "drosophila"]
MIN_PAIRS, N_BOOT, N_SHUFFLE = 500, 1000, 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--results-dir", "--config-dir", "--deseq2-table", "--outdir"):
        ap.add_argument(name, required=True)
    a = ap.parse_args()
    cfg = Path(a.config_dir)
    de = pd.read_csv(a.deseq2_table, sep="\t", low_memory=False)
    animal = pd.read_csv(cfg / "orthologs_1to1.tsv", sep="\t", dtype=str)
    plant = pd.read_csv(cfg / "orthologs_arabidopsis_1to1.tsv", sep="\t", dtype=str)
    shared = set(plant.human)

    tables = {}
    for sp, (ds, minutes, arm) in CONTRASTS.items():
        d = de[(de.dataset == ds) & (de.treated_timepoint_min == minutes) & de.arm_label.fillna("").isin(["", arm])]
        assert len(d), ds
        tables[sp] = d.dropna(subset=["log2FoldChange_shrunk", "pvalue"])

    def key(sp, d):
        return d.gene_id.str.upper() if sp == "arabidopsis" else d.gene_name

    def value(sp):
        d = tables[sp]
        s = pd.Series(d.log2FoldChange_shrunk.to_numpy(), index=key(sp, d))
        return s[~s.index.duplicated(keep=False)]

    V = {sp: value(sp) for sp in CONTRASTS}

    def symbols(sp, humans):
        """names in dataset sp of the genes whose human ortholog is in humans"""
        if sp == "human":
            return set(humans)
        if sp == "arabidopsis":
            return set(plant[plant.human.isin(humans)].agi)
        return set(animal[animal.human.isin(humans)][sp].dropna())

    def paired(a_, b_):
        """frame human, x (value in a_), y (value in b_), one row per ortholog measured in both"""
        t = plant.copy() if "arabidopsis" in (a_, b_) else animal[["human"]].copy()
        for col, sp in (("x", a_), ("y", b_)):
            if sp == "human":
                t[col] = t.human.map(V[sp])
            elif sp == "arabidopsis":
                t[col] = t.agi.map(V[sp])
            else:
                names = t.human.map(animal.dropna(subset=[sp]).set_index("human")[sp])
                t[col] = names.map(V[sp])
        return t[["human", "x", "y"]].dropna()

    rng = np.random.default_rng(1)
    rows = []

    def correlate(a_, b_, gene_set, t, shuffle):
        x, y = t.x.to_numpy(), t.y.to_numpy()
        rho, lo, hi = oc.spearman_ci(x, y, N_BOOT)
        chance = float(np.percentile([abs(oc.spearman(x, rng.permutation(y))) for _ in range(N_SHUFFLE)], 97.5)) if shuffle else np.nan
        rows.append(dict(comparison="correlation", a=a_, b=b_, gene_set=gene_set, n=len(t), rho=rho, ci_lo=lo, ci_hi=hi, chance_975=chance))

    for sp in ANIMALS:
        t = paired("arabidopsis", sp)
        assert len(t) >= MIN_PAIRS, f"{sp}: only {len(t)} pairs, below the preset {MIN_PAIRS}"
        correlate("arabidopsis", sp, "plant_shared", t, True)
    for a_, b_ in itertools.combinations(ANIMALS, 2):
        t = paired(a_, b_)
        correlate(a_, b_, "all", t, False)
        correlate(a_, b_, "plant_shared", t[t.human.isin(shared)], False)

    manifest = common.load_datasets_manifest(cfg)
    for sp, (ds, minutes, arm) in CONTRASTS.items():
        row = manifest[(manifest.dataset_dir == ds) & manifest.arm_label.fillna("").isin(["", arm])].iloc[0]
        halves = oc.split_half_halves(common.load_replicate_counts(a.results_dir, ds), row.baseline_condition, row.treated_condition,
                                      minutes, set(tables[sp].gene_name))
        wanted = symbols(sp, shared)
        names = halves.index.str.upper() if sp == "arabidopsis" else halves.gene_name
        for gene_set, h in (("all", halves), ("plant_shared", halves[names.isin(wanted)])):
            x, y = h.h1.to_numpy(), h.h2.to_numpy()
            boots = [oc.reliability(x[i], y[i]) for i in (rng.integers(0, len(h), len(h)) for _ in range(300))]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(comparison="reliability", a=sp, b=sp, gene_set=gene_set, n=len(h), rho=oc.reliability(x, y), ci_lo=lo, ci_hi=hi,
                             chance_975=np.nan))

    _, tabdir = common.script_output_dirs(a.outdir, "ortholog_baselines")
    out = pd.DataFrame(rows)
    common.atomic_write_csv(out, tabdir / "arabidopsis.tsv", sep="\t")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
