#!/usr/bin/env python3
"""
hse_adjusted.py -- Does the heat shock element (HSE) result at promoters survive a stricter class rule,
expression matching, and (Drosophila) a positive control?

08/08b compare induced promoters with a random sample of 'unchanged' promoters under the nominal-P rule. Induced genes are
more expressed and have different promoters, so that comparison is confounded. This script, for every dataset with a heat shock
contrast and for the three-repeat HSE and the two-repeat definition at +/-300 nt:
  rule A  nominal P < 0.05, FC 1.25 (the paper's rule), reference = unchanged class (as 08b)
  rule B  adjusted P < 0.05 and FC >= 1.5, reference = unchanged genes (padj >= 0.05, |FC| < 1.25)
and, for each rule, a reference drawn to match the baseMean decile of the induced genes (100 draws, mean share, mean Fisher P).
Reports share, odds ratio with a Woolf 95% interval and Fisher P.
Positive control: share of known HSF target genes with an HSE in the window, against the share of all promoters.
Known fly targets: Hsp70Aa/Ab/Ba/Bb/Bbb, Hsp83, Hsp26, Hsp27, Hsp23, Hsp68, Hsp22, Hsp67Bc.
Other datasets: HSPA1A, HSPA1B, HSPH1, DNAJB1, HSP90AA1, HSPA6 (symbols matched case-insensitively).

Output: data/hse_adjusted.tsv, data/hse_positive_control.tsv
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import ana  # noqa: E402

spec = importlib.util.spec_from_file_location("hse08b", HERE / "hse_sensitivity.py")
h8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h8)

FLY = ["Hsp70Aa", "Hsp70Ab", "Hsp70Ba", "Hsp70Bb", "Hsp70Bbb", "Hsp83", "Hsp26", "Hsp27", "Hsp23", "Hsp68", "Hsp22", "Hsp67Bc"]
MAM = ["HSPA1A", "HSPA1B", "HSPH1", "DNAJB1", "HSP90AA1", "HSPA6"]
WINDOW = 300
DEFS = {k: v for k, v in h8.DEFS.items() if k in ("three repeats", "two repeats")}
RNG = np.random.default_rng(0)


def woolf(a, na, b, nb):
    a, b, c, d = a + .5, na - a + .5, b + .5, nb - b + .5
    orr = a * d / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return orr, orr * np.exp(-1.96 * se), orr * np.exp(1.96 * se)


def hits(fa, loci, rx):
    return h8.count(fa, loci, rx, WINDOW)


def main():
    from pyfaidx import Fasta
    hs = [s for s in ana.samples() if s["treated"] and ana.ready(s)]
    rows, pos = [], []
    for s in hs:
        print(s["species"], flush=True)
        g, _ = ana.load(s)
        _, de = ana.gene_classes(s["dataset"], ana.hs_minutes(s))
        g = g.set_index("gene_id")
        g = g[g.index.isin(de.index)].copy()
        g["baseMean"] = de.loc[g.index, "baseMean"]
        g["padj"] = de.loc[g.index, "padj"]
        g["lfc"] = de.loc[g.index, "log2FoldChange"]
        g = g[g.has_tsn] if g.has_tsn.mean() > 0.3 else g
        g["pos"] = np.where(g.tsn.notna(), g.tsn, g.tss)
        g = g[~g.outlier]
        build, _ = ana.genes_for(s["dataset"])
        fa = Fasta(str(ana.fasta_for(s["dataset"], build)))
        lfc_up, lfc_dn = np.log2(1.5), np.log2(1.25)
        masks = {
            "A_nominal_vs_unchanged": (g.cls == "induced", g.cls == "unchanged"),
            "B_adjP_fc1.5_vs_unchanged": ((g.padj < 0.05) & (g.lfc >= lfc_up), (g.padj >= 0.05) & (g.lfc.abs() < lfc_dn)),
        }
        dec = pd.qcut(g.baseMean.rank(method="first"), 10, labels=False)
        for rule, (ind_m, ref_m) in masks.items():
            ind, ref = g[ind_m], g[ref_m]
            if len(ind) < 15 or len(ref) < 15:
                continue
            for dname, rx in DEFS.items():
                a, na = hits(fa, ind, rx)
                b, nb = hits(fa, ref, rx)
                orr, lo, hi = woolf(a, na, b, nb)
                ms, ps = [], []
                for _ in range(100):
                    pick = []
                    for k in range(10):
                        need = int((ind_m & (dec == k)).sum())
                        pool = g[ref_m & (dec == k)]
                        if need and len(pool):
                            pick.append(pool.iloc[RNG.integers(0, len(pool), need)])
                    if not pick:
                        continue
                    bm_, nbm = hits(fa, pd.concat(pick), rx)
                    ms.append(bm_ / nbm)
                    ps.append(fisher_exact([[a, na - a], [bm_, nbm - bm_]])[1])
                msh = float(np.mean(ms)) if ms else np.nan
                rows.append({"species": s["species"], "rule": rule, "definition": dname, "window_nt": WINDOW, "n_induced": na, "hse_induced": a,
                             "share_induced": a / na, "n_reference": nb, "share_reference": b / nb, "odds_ratio": orr, "or_lo": lo, "or_hi": hi,
                             "fisher_p": fisher_exact([[a, na - a], [b, nb - b]])[1],
                             "share_reference_expression_matched": msh,
                             "odds_ratio_matched": ((a + .5) / (na - a + .5)) / ((msh * na + .5) / (na - msh * na + .5)) if ms else np.nan,
                             "fisher_p_matched_mean": float(np.mean(ps)) if ps else np.nan})
                print(s["species"], rule, dname, round(a / na, 3), round(b / nb, 3), round(msh, 3), flush=True)
        low = {n.lower() for n in (FLY if s["species"] == "drosophila" else MAM)}
        tg = g[g.index.str.lower().isin(low)]
        for dname, rx in DEFS.items():
            a, na = hits(fa, tg, rx)
            b, nb = hits(fa, g, rx)
            pos.append({"species": s["species"], "definition": dname, "window_nt": WINDOW, "n_targets_found": na, "targets_with_hse": a,
                        "share_targets": a / na if na else np.nan, "share_all_promoters": b / nb, "targets": ",".join(tg.index)})
    pd.DataFrame(rows).to_csv(ana.DATA / "hse_adjusted.tsv", sep="\t", index=False)
    pd.DataFrame(pos).to_csv(ana.DATA / "hse_positive_control.tsv", sep="\t", index=False)
    print(pd.DataFrame(pos).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
