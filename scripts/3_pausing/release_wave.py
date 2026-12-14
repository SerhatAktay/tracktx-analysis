#!/usr/bin/env python3
"""
release_wave.py -- Does Pol II that leaves the pause at induced genes show up in the 5' gene body?

A falling promoter-proximal to gene-body ratio can come from release, but also from
readthrough into the gene body. Release predicts a specific shape: after heat shock the
share of signal moves from the pause region (first ~100 bp) into the first kilobases of the
gene body, and the shift is strongest at induced genes and absent or reversed at repressed
genes. Per gene we take sense 3'-end signal in 100-bp bins from TSS-100 to TSS+3000 in the
merged baseline and heat shock tracks, divide each bin by the window total (so the profile
is a share and needs no size factor), and report per class the median change in share per
bin (heat shock minus baseline) with a 95% interval from resampling genes. The same is done
on isolated genes only (no same-strand gene ending within --neighbour-bp upstream).

Outputs: tables/cross_species/release_wave/{wave_profiles,wave_summary}.tsv
Summary: share of window signal at +300 to +3000 (beyond the pause), baseline and heat shock, per class.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common
from tracks import bw_sum

_s = importlib.util.spec_from_file_location("gre", HERE / "gene_end_readthrough.py")
gre = importlib.util.module_from_spec(_s)
_s.loader.exec_module(gre)


def de_classes(de, ds, arm, tp):
    """induced / repressed / other per gene_id of one contrast, by the response rule (common.response_class)."""
    d = de[(de["dataset"] == ds) & (de["arm_label"] == (arm or "")) & (de["treated_timepoint_min"] == tp)].dropna(subset=["pvalue"])
    cls = common.response_class(d["pvalue"], d["log2FoldChange"])
    cls = np.where(np.isin(cls, ["induced", "repressed"]), cls, "other")
    return pd.Series(cls, index=d["gene_id"].to_numpy())

BIN, LO, HI = 100, -100, 3000
EDGES = np.arange(LO, HI + BIN, BIN)            # bin edges relative to the TSS
BEYOND = EDGES[:-1] >= 300                      # bins past the pause region
N_BOOT = 300
MIN_GENES = 20


def tss_windows(g):
    """strand-aware (lo, hi) arrays for every bin, TSS-relative."""
    plus = (g["strand"] == "+").to_numpy()
    tss = np.where(plus, g["start"], g["end"]).astype(float)
    wins = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        lo = np.where(plus, tss + a, tss - b)
        hi = np.where(plus, tss + b, tss - a)
        wins.append((np.clip(lo, 0, None), np.clip(hi, 0, None)))
    return wins


def boot_ci(x, rng):
    if len(x) < MIN_GENES:
        return np.full((2, x.shape[1]), np.nan)
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    return np.nanpercentile(np.nanmedian(x[idx], axis=1), [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--neighbour-bp", type=int, default=5000)
    a = ap.parse_args()
    manifest = common.load_datasets_manifest(a.manifest_dir)
    de = pd.read_csv(Path(a.outdir) / "tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv",
                     sep="\t", low_memory=False)
    de["arm_label"] = de["arm_label"].fillna("")
    _, outdir = common.script_output_dirs(a.outdir, "release_wave")
    rng = np.random.default_rng(1)
    prof_rows, sum_rows = [], []
    gre.NEIGHBOUR = a.neighbour_bp
    for ds, arm, org in common.CROSS_SPECIES_COHORT:
        R = Path(a.results_dir) / ds
        mrow = manifest[(manifest["dataset_dir"] == ds) & (manifest["arm_label"].fillna("") == (arm or ""))].iloc[0]
        base, trt = str(mrow["baseline_condition"]), str(mrow["treated_condition"])
        counts = common.load_replicate_counts(a.results_dir, ds)
        tp = float(sorted(counts.loc[counts["condition"] == trt, "timepoint"].unique())[0])
        g = pd.read_csv(next((R / "00_references").glob("*/*.genes.tsv")), sep="\t").drop_duplicates("gene_id").reset_index(drop=True)
        wins, chroms = tss_windows(g), g["chr"].to_numpy()
        mats = {}
        for tag, cond, t in (("base", base, 0), ("trt", trt, tp)):
            d = next((R / "03_genome_tracks").glob(f"{cond}_{t:g}_merged"))
            m = np.full((len(g), len(wins)), np.nan)
            for st, sname in (("+", "pos"), ("-", "neg")):
                bw = pyBigWig.open(str(next(p for p in (d / "3p").glob(f"*.3p.{sname}.bw") if "allMap" not in p.name).resolve()))
                sel = (g["strand"] == st).to_numpy()
                outs = bw_sum(bw, chroms[sel], [(lo[sel], hi[sel]) for lo, hi in wins])
                m[sel] = np.column_stack(outs)
                bw.close()
            mats[tag] = m
        tot_b, tot_t = np.nansum(mats["base"], 1), np.nansum(mats["trt"], 1)
        ok = (tot_b >= 50) & (tot_t >= 50)                         # reads in the window, per merged library
        share_b = mats["base"] / np.where(tot_b > 0, tot_b, np.nan)[:, None]
        share_t = mats["trt"] / np.where(tot_t > 0, tot_t, np.nan)[:, None]
        cls = de_classes(de, ds, arm, tp).reindex(g["gene_id"]).fillna("other").to_numpy()
        iso = ~gre.has_upstream_neighbour(g)
        for subset, mask0 in (("all", np.ones(len(g), bool)), (f"isolated_{a.neighbour_bp}bp", iso)):
            for c in ("induced", "repressed", "other"):
                m = (cls == c) & ok & mask0
                if m.sum() < MIN_GENES:
                    continue
                delta = share_t[m] - share_b[m]
                med = np.nanmedian(delta, axis=0)
                ci = boot_ci(delta, rng)
                for k, e in enumerate(EDGES[:-1]):
                    prof_rows.append({"dataset": ds, "arm_label": arm or "", "organism": org, "timepoint": tp, "subset": subset,
                                      "class": c, "n_genes": int(m.sum()), "bin_start": int(e), "median_delta_share": med[k],
                                      "ci_lo": ci[0][k], "ci_hi": ci[1][k]})
                beyond_b, beyond_t = np.nansum(share_b[m][:, BEYOND], 1), np.nansum(share_t[m][:, BEYOND], 1)
                db = beyond_t - beyond_b
                bi = rng.integers(0, len(db), (N_BOOT, len(db)))
                bc = np.percentile(np.median(db[bi], axis=1), [2.5, 97.5])
                sum_rows.append({"dataset": ds, "arm_label": arm or "", "organism": org, "timepoint": tp, "subset": subset,
                                 "class": c, "n_genes": int(m.sum()), "share_beyond_pause_base": float(np.median(beyond_b)),
                                 "share_beyond_pause_trt": float(np.median(beyond_t)), "median_delta": float(np.median(db)),
                                 "ci_lo": bc[0], "ci_hi": bc[1]})
        print(f"[ok] {ds}@{tp:g}")
    common.atomic_write_csv(pd.DataFrame(prof_rows), outdir / "wave_profiles.tsv", sep="\t")
    s = pd.DataFrame(sum_rows)
    common.atomic_write_csv(s, outdir / "wave_summary.tsv", sep="\t")
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
