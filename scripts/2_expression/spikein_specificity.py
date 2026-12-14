#!/usr/bin/env python3
"""spikein_specificity.py -- is the spike-in signal specific, and do the results change when only uniquely aligned spike reads are used?

A spike-in read is a read that fails to align to the main genome and then aligns to the spike genome (module 05). In MEF, 85-87%
of those alignments are multi-mappers, mostly on small unplaced scaffolds (repeats, rDNA); mouse rRNA and other reads that do not
align to the main assembly can align there by chance. Such reads are not spike chromatin, and their number follows the junk
fraction of a library, not the amount of spike added.

Per library, for every dataset with a spike-in:
  1. spike reads as a fraction of main reads: all alignments (idxstats, as in differential_expression.py) and uniquely aligned reads
     (bowtie2 "aligned exactly 1 time" in bowtie2_spikein.log); share of spike alignments on primary chromosomes against unplaced scaffolds;
  2. spread between replicates of one condition (max/min fraction and CV) for both measures;
  3. DESeq2 refit of every contrast with size factors from unique spike reads (same per-replicate or pooled rule): global shift
     (median log2 fold change), significant up and down, Spearman rho of the fold changes against the current fit.
Outputs (tables/cross_species/spikein_specificity/): spike_specificity_per_library.tsv, spike_spread_per_condition.tsv, unique_vs_current_fit.tsv
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common

_spec = importlib.util.spec_from_file_location("de01", Path(__file__).resolve().parents[1] / "2_expression" / "differential_expression.py")
de01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de01)

DATASETS = common.SPIKEIN_DATASETS
PRIMARY = re.compile(r"^chr([0-9]+|[IVX]+|[2-4][LR]?|X|Y|M|MT|Mt|Pt|C)$")


def unique_spike(sample_dir, sample_id):
    t = (sample_dir / "bowtie2_spikein.log").read_text()
    u = int(re.search(r"(\d+) \([\d.]+%\) aligned exactly 1 time", t).group(1))
    m = int(re.search(r"(\d+) \([\d.]+%\) aligned >1 times", t).group(1))
    idx = pd.read_csv(sample_dir / f"{sample_id}_spikein.idxstats", sep="\t", header=None, names=["c", "len", "m", "u"])
    idx = idx[idx["c"] != "*"]
    prim = idx.loc[idx["c"].map(lambda c: bool(PRIMARY.match(c))), "m"].sum()
    return u, m, float(prim / max(idx["m"].sum(), 1))


def condition_spread(g):
    return pd.Series({"max_over_min_all": g["frac_all"].max() / g["frac_all"].min(),
                      "cv_all": g["frac_all"].std(ddof=0) / g["frac_all"].mean(),
                      "max_over_min_unique": g["frac_unique"].max() / g["frac_unique"].min(),
                      "cv_unique": g["frac_unique"].std(ddof=0) / g["frac_unique"].mean(),
                      "mean_frac_all": g["frac_all"].mean(), "mean_frac_unique": g["frac_unique"].mean(),
                      "mean_multi_share": g["multi_share"].mean(), "mean_share_primary_chr": g["share_primary_chr"].mean()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    manifest = common.load_datasets_manifest(a.manifest_dir)
    _, outdir = common.script_output_dirs(a.outdir, "spikein_specificity")
    lib_rows, fit_rows = [], []
    orig_loader = common.load_replicate_spikein_reads
    for ds in DATASETS:
        reads = orig_loader(a.results_dir, ds)
        extra = [unique_spike(Path(a.results_dir) / ds / "02_alignments" / r.sample_id, r.sample_id) for r in reads.itertuples()]
        reads["spike_unique"] = [x[0] for x in extra]
        reads["spike_multi"] = [x[1] for x in extra]
        reads["share_primary_chr"] = [x[2] for x in extra]
        reads["dataset"] = ds
        reads["frac_all"] = reads["spike_reads"] / reads["main_reads"]
        reads["frac_unique"] = reads["spike_unique"] / reads["main_reads"]
        reads["multi_share"] = reads["spike_multi"] / (reads["spike_multi"] + reads["spike_unique"])
        lib_rows.append(reads)

        uniq = reads.assign(spike_reads=reads["spike_unique"].astype(float))
        counts = common.load_replicate_counts(a.results_dir, ds)
        for arm, base, trt in de01.baseline_treated_labels(manifest, ds):
            if arm not in ("", "WT"):
                continue
            keep = de01.compute_pooled_gene_filter(counts, base, trt, 10, 1.0)
            for tp in de01.enumerate_treated_timepoints(counts, trt):
                wide, md, _, _ = de01.build_contrast_inputs(counts, base, trt, tp, keep)
                if wide is None:
                    continue
                smap = {s: (r.condition, r.timepoint, r.replicate) for s, r in md.iterrows()}
                out = {}
                for tag, df in (("current", reads), ("unique", uniq)):
                    common.load_replicate_spikein_reads = lambda *args, _d=df, **kw: _d
                    try:
                        sf = common.deseq2_spikein_size_factors(a.results_dir, ds, smap)
                    finally:
                        common.load_replicate_spikein_reads = orig_loader
                    mode = "pooled" if common.spike_fraction_instability(df) > common.SPIKE_INSTABILITY_MAX else "replicate"
                    res, _ = de01.run_deseq2_contrast(wide, md[["group"]], 0.05, size_factors=sf)
                    out[tag] = (res, mode)
                both = out["current"][0]["log2FoldChange"].to_frame("a").join(out["unique"][0]["log2FoldChange"].rename("b")).dropna()
                for tag, (res, mode) in out.items():
                    fit_rows.append({"dataset": ds, "arm_label": arm, "timepoint": tp, "spike_reads": tag, "mode": mode,
                                     "n_up": common.response_counts(res)[0],
                                     "n_down": common.response_counts(res)[1],
                                     "median_log2fc": float(res["log2FoldChange"].median()),
                                     "mde_log2fc": float(2.8 * res["lfcSE"].median()),
                                     "rho_current_vs_unique": float(spearmanr(both["a"], both["b"])[0])})
                print(f"[ok] {ds} @ {tp:g}", flush=True)

    libs = pd.concat(lib_rows, ignore_index=True)
    spr = libs.groupby(["dataset", "condition", "timepoint"]).apply(condition_spread, include_groups=False).reset_index()
    common.atomic_write_csv(libs, outdir / "spike_specificity_per_library.tsv", sep="\t")
    common.atomic_write_csv(spr, outdir / "spike_spread_per_condition.tsv", sep="\t")
    fit = pd.DataFrame(fit_rows)
    common.atomic_write_csv(fit, outdir / "unique_vs_current_fit.tsv", sep="\t")
    pd.set_option("display.width", 250)
    print(spr.groupby("dataset")[["mean_frac_all", "mean_frac_unique", "mean_multi_share", "mean_share_primary_chr",
                                  "max_over_min_all", "max_over_min_unique", "cv_all", "cv_unique"]].mean().round(3).to_string())
    print(fit.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
