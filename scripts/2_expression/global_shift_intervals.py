#!/usr/bin/env python3
"""
global_shift_intervals.py -- Uncertainty of the genome-wide shift (median gene log2 fold change) under each scaling.

The global shift of a contrast is set by the size factors, not by per-gene statistics, so a gene-level interval alone understates
its uncertainty: with two replicates per group the shift moves with the spike-in (or gene-end) ratio of each replicate.
For every dataset, arm and treated timepoint this script scores the median log2 fold change over tested genes under

  spike_replicate  each replicate scaled by its own spike-in reads           (datasets with a spike-in)
  spike_pooled     spike-in fraction pooled per condition, times own reads   (datasets with a spike-in)
  gene_end         500-bp window at gene ends (gene_end_normalization.py totals)

and reports (i) the estimate from group means, (ii) a 95% interval from 1,000 resamples of genes, and (iii) the minimum and
maximum over the baseline x treated replicate pairings, which shows what one replicate's scale alone can do. A shift is called
"resolved" when the gene interval AND every replicate pairing have the same sign.

Inputs : --results-dir, --manifest-dir, --outdir (needs tables/cross_species/gene_end_normalization/gene_end_totals.tsv)
Outputs: tables/cross_species/global_shift_intervals/global_shift_intervals.tsv
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common  # noqa: E402

_spec = importlib.util.spec_from_file_location("de01", HERE / "differential_expression.py")
de01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de01)

N_BOOT = 1000


def lfc(tm, bm):
    ok = (tm > 0) & (bm > 0)
    return np.log2(tm[ok] / bm[ok])


def row(norm, grp, rng):
    """norm: samples x genes normalised counts; grp: baseline/treated per sample."""
    b, t = norm[grp == "baseline"], norm[grp == "treated"]
    lf = lfc(t.mean(0).to_numpy(), b.mean(0).to_numpy())
    boot = [np.median(lf[rng.integers(0, len(lf), len(lf))]) for _ in range(N_BOOT)]
    pairs = [float(np.median(lfc(t.iloc[j].to_numpy(), b.iloc[i].to_numpy()))) for i in range(len(b)) for j in range(len(t))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    resolved = bool(np.sign(lo) == np.sign(hi) == np.sign(min(pairs)) == np.sign(max(pairs)) != 0)
    return {"median_log2fc": float(np.median(lf)), "gene_ci_low": float(lo), "gene_ci_high": float(hi),
            "pair_min": min(pairs), "pair_max": max(pairs), "n_genes": int(len(lf)), "sign_resolved": resolved}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dataset", action="append")
    a = ap.parse_args()
    out = Path(a.outdir)
    _, tabdir = common.script_output_dirs(out, "global_shift_intervals")
    manifest = common.load_datasets_manifest(a.manifest_dir)
    ge = pd.read_csv(out / "tables/cross_species/gene_end_normalization/gene_end_totals.tsv", sep="\t")
    rng = np.random.default_rng(1)
    datasets = a.dataset or sorted(d for d in manifest["dataset_dir"].unique() if not d.endswith("_hg19"))
    rows = []
    for ds in datasets:
        if not (Path(a.results_dir) / ds / "08b_pol_metrics_per_replicate").exists():
            continue
        counts_df = common.load_replicate_counts(a.results_dir, ds)
        for arm, bc, tc in de01.baseline_treated_labels(manifest, ds):
            keep = de01.compute_pooled_gene_filter(counts_df, bc, tc, 10, 1.0)
            for tp in de01.enumerate_treated_timepoints(counts_df, tc):
                wide, meta, _, _ = de01.build_contrast_inputs(counts_df, bc, tc, tp, keep)
                if wide is None:
                    continue
                grp = meta["group"]
                smap = {s: (r["condition"], r["timepoint"], r["replicate"]) for s, r in meta.iterrows()}
                scal = {}
                for mode in ("replicate", "pooled"):
                    sf = common.deseq2_spikein_size_factors(a.results_dir, ds, smap, mode=mode)
                    if sf is not None:
                        scal["spike_" + mode] = sf
                g = ge[ge.dataset == ds].set_index(["condition", "timepoint", "replicate"])["window_total"]
                tot = pd.Series({s: g.get(k, np.nan) for s, k in smap.items()})
                if tot.notna().all():
                    scal["gene_end"] = tot / np.exp(np.log(tot).mean())
                for name, sf in scal.items():
                    r = row(wide.div(sf, axis=0), grp, rng)
                    rows.append({"dataset": ds, "arm_label": arm, "timepoint_min": tp, "scaling": name, **r})
                    print(ds, arm, tp, name, round(r["median_log2fc"], 3), round(r["pair_min"], 3), round(r["pair_max"], 3), r["sign_resolved"], flush=True)
    common.atomic_write_csv(pd.DataFrame(rows), tabdir / "global_shift_intervals.tsv", sep="\t")


if __name__ == "__main__":
    main()
