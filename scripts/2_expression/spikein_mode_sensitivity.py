#!/usr/bin/env python3
"""spikein_mode_sensitivity.py -- effect of pooling the spike-in by group.

common.deseq2_spikein_size_factors(mode="auto") pools replicates (one spike fraction per condition, times each replicate's own
main reads) when the spike fraction of replicates of one condition differs by more than 2x (dog, K562 time course, S2R+). The
choice moves the minimum detectable effect, so it is shown here.

For every contrast of the spike-in datasets DESeq2 is fitted three ways with the same genes and counts:
  replicate  each replicate's own spike reads
  pooled     group spike fraction x replicate main reads
  mor        median-of-ratios (no spike-in; the no-reference case)
and reports significant up and down, the median log2 fold change (the global shift), the median lfcSE, the minimum detectable effect
MDE = (z_0.975 + z_0.8) * median lfcSE (as in replicate_power.py), the Spearman rho of the log2 fold changes against the pooled fit,
and the spike-fraction spread.
Output: tables/cross_species/spikein_mode_sensitivity/mode_comparison.tsv
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common

_spec = importlib.util.spec_from_file_location("de01", Path(__file__).resolve().parents[1] / "2_expression" / "differential_expression.py")
de01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de01)

Z = 1.959964 + 0.841621
DATASETS = common.SPIKEIN_DATASETS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    manifest = common.load_datasets_manifest(a.manifest_dir)
    _, outdir = common.script_output_dirs(a.outdir, "spikein_mode_sensitivity")
    rows = []
    for ds in DATASETS:
        counts = common.load_replicate_counts(a.results_dir, ds)
        reads = common.load_replicate_spikein_reads(a.results_dir, ds)
        for arm, base, trt in de01.baseline_treated_labels(manifest, ds):
            if arm not in ("", "WT"):
                continue
            keep = de01.compute_pooled_gene_filter(counts, base, trt, 10, 1.0)
            for tp in de01.enumerate_treated_timepoints(counts, trt):
                wide, md, _, _ = de01.build_contrast_inputs(counts, base, trt, tp, keep)
                if wide is None:
                    continue
                smap = {s: (r.condition, r.timepoint, r.replicate) for s, r in md.iterrows()}
                fr = reads[reads["spike_reads"] > 0].assign(f=lambda d: d["spike_reads"] / d["main_reads"])
                fr = fr[(fr["condition"] == base) | ((fr["condition"] == trt) & (fr["timepoint"] == tp))]
                spread = float(fr.groupby(["condition", "timepoint"])["f"].agg(lambda x: x.max() / x.min()).max()) if len(fr) else np.nan
                fits = {}
                for mode in ("replicate", "pooled", "mor"):
                    sf = None if mode == "mor" else common.deseq2_spikein_size_factors(a.results_dir, ds, smap, mode=mode)
                    if sf is None and mode != "mor":
                        break
                    res, _ = de01.run_deseq2_contrast(wide, md[["group"]], 0.05, size_factors=sf)
                    fits[mode] = res
                if "pooled" not in fits:
                    continue
                for mode, r in fits.items():
                    both = r["log2FoldChange"].to_frame("x").join(fits["pooled"]["log2FoldChange"].rename("y")).dropna()
                    rows.append({"dataset": ds, "arm_label": arm, "timepoint": tp, "mode": mode,
                                 "max_replicate_spike_spread": spread, "n_tested": int(r["padj"].notna().sum()),
                                 "n_up": common.response_counts(r)[0],
                                 "n_down": common.response_counts(r)[1],
                                 "median_log2fc": float(r["log2FoldChange"].median()),
                                 "median_lfcSE": float(r["lfcSE"].median()), "mde_log2fc": float(Z * r["lfcSE"].median()),
                                 "rho_vs_pooled": float(spearmanr(both["x"], both["y"])[0])})
                print(f"[ok] {ds} @ {tp:g}")
    df = pd.DataFrame(rows)
    common.atomic_write_csv(df, outdir / "mode_comparison.tsv", sep="\t")
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
