#!/usr/bin/env python3
"""gene_end_readthrough.py -- does heat-shock readthrough (downstream-of-gene transcription, DoGs) contaminate the gene-end window used for normalization?

Gene-end normalization (gene_end_normalization.py) assumes that Pol II in the last 500 bp before the TES is unchanged by the stress.
Stress-induced readthrough from an upstream tandem gene adds reads to the next gene's end and would inflate the treated size factor
(shifting the global shift downward).

Measures (treated against baseline, merged tracks, per dataset)
  1. Readthrough signal: D = strand-matched reads in [TES+1 kb, TES+11 kb] (no same-strand gene overlapping the window), E = reads in the
     500-bp gene-end window. DoG index = log2[(D/E)_treated / (D/E)_baseline] per gene (E >= 20 reads in both). Reported: median,
     fraction >= 1, and the ratio of summed D/E.
  2. Sensitivity of the global shift. Size factors are recomputed from the window totals of restricted gene sets: all genes; without the top
     quartile of DoG index; without genes that have a same-strand gene within 50 kb upstream (tandem neighbours, where an upstream DoG would
     reach the window); both exclusions. The global shift is the median per-gene log2 fold change of normalised body counts.
Outputs: tables/cross_species/gene_end_readthrough/{readthrough_summary,global_shift_by_geneset}.tsv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common
from tracks import bw_sum

D_LO, D_HI, E_WIN, NEIGHBOUR = 1000, 11000, 500, 50000
DATASETS = [(d, arm) for d, arm, _ in common.CROSS_SPECIES_COHORT]


def windows(g):
    """gene-end window E and downstream window D as (lo, hi) arrays (0-based, half-open), strand aware."""
    plus = (g["strand"] == "+").to_numpy()
    tes = g["tes"].to_numpy()
    e_lo = np.where(plus, tes - E_WIN, tes - 1)
    e_hi = np.where(plus, tes, tes - 1 + E_WIN)
    d_lo = np.where(plus, tes + D_LO, tes - 1 - D_HI)
    d_hi = np.where(plus, tes + D_HI, tes - 1 - D_LO)
    return np.maximum(e_lo, 0), e_hi, np.maximum(d_lo, 0), d_hi


def overlaps_same_strand(g, lo, hi):
    """True where another same-strand gene overlaps [lo, hi)."""
    hit = np.zeros(len(g), bool)
    chrom_a, strand_a = g["chr"].to_numpy(), g["strand"].to_numpy()
    start_a, end_a = g["start"].to_numpy(), g["end"].to_numpy()
    for (chrom, s) in set(zip(chrom_a, strand_a)):
        ii = np.where((chrom_a == chrom) & (strand_a == s))[0]
        order = np.argsort(start_a[ii])
        starts = start_a[ii][order]
        cummax = np.maximum.accumulate(end_a[ii][order])
        k = np.searchsorted(starts, hi[ii], side="right")
        hit[ii] = (k > 0) & (cummax[np.maximum(k - 1, 0)] >= lo[ii])
    return hit


def has_upstream_neighbour(g):
    """True where a same-strand gene ends within NEIGHBOUR bp upstream of (or overlapping) this gene's TSS."""
    res = np.zeros(len(g), bool)
    chrom_a, strand_a = g["chr"].to_numpy(), g["strand"].to_numpy()
    start_a, end_a = g["start"].to_numpy(), g["end"].to_numpy()
    for (chrom, s) in set(zip(chrom_a, strand_a)):
        ii = np.where((chrom_a == chrom) & (strand_a == s))[0]
        st, en = start_a[ii], end_a[ii]
        if s == "-":  # mirror so upstream is always to the left
            st, en = -en, -st
        order = np.argsort(st)
        st_o, en_o = st[order], en[order]
        prev_max = np.concatenate([[-np.inf], np.maximum.accumulate(en_o)[:-1]])
        res[ii[order]] = prev_max >= st_o - NEIGHBOUR
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    manifest = common.load_datasets_manifest(a.manifest_dir)
    wcdir = Path(a.outdir) / "tables/cross_species/gene_end_normalization"
    _, outdir = common.script_output_dirs(a.outdir, "gene_end_readthrough")
    summ, shifts = [], []
    for ds, arm in DATASETS:
        if not (Path(a.results_dir) / ds).is_dir():
            print(f"[skip] {ds}: no results folder", file=sys.stderr)
            continue
        row = manifest[(manifest["dataset_dir"] == ds) & (manifest["arm_label"].fillna("") == (arm or ""))].iloc[0]
        base, trt = str(row["baseline_condition"]), str(row["treated_condition"])
        R = Path(a.results_dir) / ds
        counts = common.load_replicate_counts(a.results_dir, ds)
        tp = float(sorted(counts.loc[counts["condition"] == trt, "timepoint"].unique())[0])
        g = pd.read_csv(next((R / "00_references").glob("*/*.genes.tsv")), sep="\t").drop_duplicates("gene_id").reset_index(drop=True)
        e_lo, e_hi, d_lo, d_hi = windows(g)
        chroms = g["chr"].to_numpy()
        sig = {}
        for tag, cond, t in (("base", base, 0), ("trt", trt, tp)):
            d = next((R / "03_genome_tracks").glob(f"{cond}_{t:g}_merged"))
            sig[tag] = {"E": np.full(len(g), np.nan), "D": np.full(len(g), np.nan)}
            for st, sname in (("+", "pos"), ("-", "neg")):
                bw = pyBigWig.open(str(next(p for p in (d / "3p").glob(f"*.3p.{sname}.bw") if "allMap" not in p.name).resolve()))
                m = (g["strand"] == st).to_numpy()
                sig[tag]["E"][m], sig[tag]["D"][m] = bw_sum(bw, chroms[m], [(e_lo[m], e_hi[m]), (d_lo[m], d_hi[m])])
                bw.close()
        free = ~overlaps_same_strand(g, d_lo, d_hi)
        E_b, E_t, D_b, D_t = sig["base"]["E"], sig["trt"]["E"], sig["base"]["D"], sig["trt"]["D"]
        ok = free & (E_b >= 20) & (E_t >= 20) & np.isfinite(D_b + D_t)
        idx = np.log2(((D_t + 1) / E_t) / ((D_b + 1) / E_b))
        neigh = has_upstream_neighbour(g)
        for label, m in (("all_free", ok), ("isolated", ok & ~neigh), ("tandem", ok & neigh)):
            summ.append({"dataset": ds, "arm_label": arm or "", "geneset": label, "n_genes": int(m.sum()),
                         "median_dog_index": float(np.median(idx[m])), "frac_index_ge_1": float((idx[m] >= 1).mean()),
                         "summed_DE_ratio_log2": float(np.log2((D_t[m].sum() / E_t[m].sum()) / (D_b[m].sum() / E_b[m].sum())))})

        # sensitivity of the global shift to the gene set behind the size factors
        wc = pd.read_csv(wcdir / f"{ds}.window_counts.tsv", sep="\t", index_col=0)
        meta = pd.read_csv(R / "08b_pol_metrics_per_replicate/pol_gene_metrics_per_replicate.tsv", sep="\t")[
            ["sample_id", "condition", "timepoint", "replicate"]].drop_duplicates().set_index("sample_id")
        used = (wc >= 10).all(axis=1)
        keys = {s: tuple(meta.loc[s, ["condition", "timepoint", "replicate"]]) for s in wc.columns}
        wc = pd.DataFrame({k: wc[[s for s in wc.columns if keys[s] == k]].sum(axis=1) for k in dict.fromkeys(keys.values())})
        wc.columns = pd.MultiIndex.from_tuples(wc.columns)
        q75 = np.nanpercentile(idx[ok], 75)
        sets = {"all": np.ones(len(g), bool), "excl_top_quartile_DoG": ~(ok & (idx >= q75)),
                "excl_tandem_neighbour": ~neigh, "excl_both": ~(neigh | (ok & (idx >= q75)))}
        sub = counts[(counts["condition"] == base) | ((counts["condition"] == trt) & (counts["timepoint"] == tp))]
        body = sub.pivot_table(index="gene_id", columns=["condition", "timepoint", "replicate"], values="body_count", aggfunc="sum")
        body = body[~body.index.isin(set(sub.loc[sub["is_truncated"] == 1, "gene_id"]))]
        body = body.loc[body.sum(axis=1) >= 10]
        cols_b = [c for c in body.columns if c[0] == base]
        cols_t = [c for c in body.columns if c[0] == trt]
        for name, keep in sets.items():
            gs = wc.index[used.reindex(wc.index).fillna(False).to_numpy() & wc.index.isin(g["gene_id"][keep])]
            tot = wc.loc[gs].sum().reindex(body.columns)
            sf = tot / np.exp(np.log(tot).mean())
            norm = body / sf
            lfc = np.log2((norm[cols_t].mean(axis=1) + 0.5) / (norm[cols_b].mean(axis=1) + 0.5))
            shifts.append({"dataset": ds, "arm_label": arm or "", "geneset": name, "n_window_genes": len(gs),
                           "size_factor_ratio_trt_over_base": float(sf[cols_t].mean() / sf[cols_b].mean()),
                           "global_shift_median_log2fc": float(lfc.median())})
        print(f"[ok] {ds}")

    pd.set_option("display.width", 220)
    for name, rows in (("readthrough_summary", summ), ("global_shift_by_geneset", shifts)):
        df = pd.DataFrame(rows)
        common.atomic_write_csv(df, outdir / f"{name}.tsv", sep="\t")
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
