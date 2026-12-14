#!/usr/bin/env python3
"""
ortholog_permutation_null.py -- What Spearman rho does a pair of contrasts give when the ortholog assignment is wrong?

For each pair of contrasts in ortholog_lfc_matrix.tsv, shuffle the genes of contrast b among the shared genes (1,000 permutations)
and report the mean and 97.5th percentile of rho, next to the observed rho. Only all shared genes are permuted: selecting genes
on either contrast (the responsive-gene restriction of ortholog_responsive.py) makes rho of a shuffled pair negative by selection,
so that restriction is reported there, not here.

Input : tables/cross_species/ortholog_conservation/ortholog_lfc_matrix.tsv
Output: tables/cross_species/ortholog_permutation_null/ortholog_permutation_null.tsv
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common

N_PERM = 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    m = pd.read_csv(Path(args.outdir) / "tables/cross_species/ortholog_conservation/ortholog_lfc_matrix.tsv", sep="\t", index_col=0)
    _, out = common.script_output_dirs(args.outdir, "ortholog_permutation_null")
    rng = np.random.default_rng(0)
    rows = []
    for a, b in itertools.combinations(m.columns, 2):
        d = m[[a, b]].dropna()
        x, y = d[a].to_numpy(), d[b].to_numpy()
        for label, mask in (("all", np.ones(len(x), bool)),):
            xs, ys = x[mask], y[mask]
            obs = spearmanr(xs, ys)[0]
            null = np.array([spearmanr(xs, rng.permutation(ys))[0] for _ in range(N_PERM)])
            rows.append({"contrast_a": a, "contrast_b": b, "genes": label, "n": int(mask.sum()), "rho_observed": obs,
                         "rho_null_mean": null.mean(), "rho_null_p97_5": np.percentile(null, 97.5), "p_perm": (1 + (null >= obs).sum()) / (N_PERM + 1)})
    df = pd.DataFrame(rows)
    common.atomic_write_csv(df, out / "ortholog_permutation_null.tsv", sep="\t")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
