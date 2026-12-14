#!/usr/bin/env python3
"""replicate_concordance.py -- replicate concordance of the TrackTx merge step, cohort-wide.

TrackTx merges the replicates of a condition only if their genome-wide correlation passes a threshold
(modules/05b_check_and_merge_replicates.nf: 10 kb bins, log2(n+1) Pearson, threshold 0.90); otherwise the
replicates stay separate. This script lists, from each dataset's concordance_report.tsv (common.load_concordance_report),
every condition the step evaluated and its minimum correlation. For each failing condition it recomputes the
bin-level statistic from the filtered BAMs (bedtools multicov, as in 05b) to show where the correlation is lost:
a genome-wide discordance, or a few one-sided bins (signal in one replicate, none in the other).

Differential expression is not affected by a failure: it always tests per-replicate counts. A failure means that no
merged track exists for the condition, so metagene_profile.py pools the replicate tracks.

Inputs
  --results-dir  TrackTx results/ directory (read-only)
  --outdir       output directory (figures/, tables/)
  --threshold    concordance threshold (default 0.90, the pipeline default)
Outputs
  tables/cross_species/replicate_concordance/cohort_concordance_summary.tsv: one row per (dataset_dir, condition,
    timepoint) the QC step evaluated: min_corr, threshold, status (pass/FAIL/single_replicate).
  tables/cross_species/replicate_concordance/bin_level_diagnostics.tsv: one row per failing condition: recomputed
    Pearson, n_bins, n_one_sided_bins, frac_one_sided.
  figures/cross_species/replicate_concordance/<dataset>_<condition>_<timepoint>_bin_scatter.png
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, dataset_style, savefig, wrap_title

BIN_SIZE = 10000
ONE_SIDED_HIGH = 10   # reads in the "present" replicate
ONE_SIDED_LOW = 1     # reads in the "absent" replicate


def cohort_concordance_table(results_dir, threshold):
    rows = []
    for report_path in sorted(Path(results_dir).glob("*/02_alignments/_merged/concordance_report.tsv")):
        dataset_dir = report_path.parent.parent.parent.name
        if dataset_dir in common.EXCLUDED_DATASETS:
            continue
        df = common.load_concordance_report(results_dir, dataset_dir)
        if df is None:
            continue
        df = df.copy()
        df["dataset_dir"] = dataset_dir
        rows.append(df)
    if not rows:
        return None
    combined = pd.concat(rows, ignore_index=True)
    combined["threshold"] = threshold
    combined["status"] = combined["merged"].map(
        {"yes": "pass", "no_failed": "FAIL", "no_single": "single_replicate"})
    return combined[["dataset_dir", "condition", "timepoint", "samples", "min_corr",
                      "method", "threshold", "status"]]


def bin_level_diagnostic(results_dir, dataset_dir, condition, timepoint, samples, stored_corr, figdir):
    sample_ids = samples.split()
    if len(sample_ids) != 2:
        print(f"[skip] {dataset_dir} {condition}@{timepoint}: bin diagnostic only handles "
              f"exactly 2 replicates (has {len(sample_ids)})")
        return None

    bam_paths = []
    for sid in sample_ids:
        bam = Path(results_dir) / dataset_dir / "02_alignments" / sid / f"{sid}.bam"
        if not bam.exists():
            print(f"[warn] {dataset_dir}/{sid}: missing BAM at {bam}, skipping diagnostic")
            return None
        bai = bam.with_suffix(bam.suffix + ".bai")
        if not bai.exists() or bai.stat().st_mtime < bam.stat().st_mtime:  # stale index after a re-run
            subprocess.run(["samtools", "index", str(bam)], check=True)
        bam_paths.append(bam)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        genome_file = tmp / "genome.sizes"
        idxstats = subprocess.run(["samtools", "idxstats", str(bam_paths[0])],
                                   capture_output=True, text=True, check=True).stdout
        with open(genome_file, "w") as f:
            for line in idxstats.splitlines():
                chrom, length = line.split("\t")[:2]
                if chrom != "*" and int(length) > 0:
                    f.write(f"{chrom}\t{length}\n")
        bins_bed = tmp / "bins.bed"
        with open(bins_bed, "w") as f:
            subprocess.run(["bedtools", "makewindows", "-g", str(genome_file), "-w", str(BIN_SIZE)],
                            stdout=f, check=True)
        multicov = subprocess.run(
            ["bedtools", "multicov", "-bams", *[str(b) for b in bam_paths], "-bed", str(bins_bed)],
            capture_output=True, text=True, check=True).stdout

    rows = [line.split("\t") for line in multicov.strip().splitlines()]
    a, b = sample_ids
    mat = pd.DataFrame(rows, columns=["chrom", "start", "end", a, b])
    mat[a] = mat[a].astype(int)
    mat[b] = mat[b].astype(int)
    mat["log2_a"] = np.log2(mat[a] + 1)
    mat["log2_b"] = np.log2(mat[b] + 1)

    recomputed_r = mat["log2_a"].corr(mat["log2_b"])
    one_sided = ((mat[a] >= ONE_SIDED_HIGH) & (mat[b] <= ONE_SIDED_LOW)) | \
                ((mat[b] >= ONE_SIDED_HIGH) & (mat[a] <= ONE_SIDED_LOW))
    n_one_sided = int(one_sided.sum())

    apply_style()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(mat.loc[~one_sided, "log2_a"], mat.loc[~one_sided, "log2_b"],
               s=4, alpha=0.25, color="#4477AA", label=f"10kb bins (n={len(mat)})")
    ax.scatter(mat.loc[one_sided, "log2_a"], mat.loc[one_sided, "log2_b"],
               s=6, color="#CC3311", label=f"one-sided bins (n={n_one_sided}, {n_one_sided/len(mat):.1%})")
    top = max(mat["log2_a"].max(), mat["log2_b"].max())
    ax.plot([0, top], [0, top], "k:", linewidth=0.6)
    ax.set_xlabel(f"log2({a} reads + 1) per 10kb bin")
    ax.set_ylabel(f"log2({b} reads + 1) per 10kb bin")
    ax.set_title(wrap_title(f"{dataset_style(dataset_dir)['label']} {condition}@{timepoint}: "
                             f"pearson(log2)={recomputed_r:.3f}, TrackTx recorded {stored_corr:.3f}"),
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fname = f"{dataset_dir}_{condition}_{str(timepoint).replace('.', '_')}_bin_scatter.png"
    savefig(fig, figdir / fname)
    plt.close(fig)

    return {
        "dataset_dir": dataset_dir, "condition": condition, "timepoint": timepoint,
        "stored_min_corr": stored_corr, "recomputed_pearson_log2": recomputed_r,
        "n_bins": len(mat), "n_one_sided_bins": n_one_sided,
        "frac_one_sided_bins": n_one_sided / len(mat),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--threshold", type=float, default=0.90)
    args = ap.parse_args()

    figdir, tabdir = common.script_output_dirs(args.outdir, "replicate_concordance")

    cohort = cohort_concordance_table(args.results_dir, args.threshold)
    if cohort is None:
        print(f"[done] no concordance_report.tsv under {args.results_dir} (merge step has not run yet)")
        return
    common.atomic_write_csv(cohort, tabdir / "cohort_concordance_summary.tsv", sep="\t")
    print(f"Wrote {len(cohort)} rows to {tabdir / 'cohort_concordance_summary.tsv'}")
    print(cohort.to_string(index=False))

    failing = cohort[cohort["status"] == "FAIL"]
    diag_rows = []
    for _, row in failing.iterrows():
        result = bin_level_diagnostic(args.results_dir, row["dataset_dir"], row["condition"],
                                       row["timepoint"], row["samples"], row["min_corr"], figdir)
        if result:
            diag_rows.append(result)

    if diag_rows:
        diag_df = pd.DataFrame(diag_rows)
        common.atomic_write_csv(diag_df, tabdir / "bin_level_diagnostics.tsv", sep="\t")
        print(f"\nWrote {len(diag_df)} rows to {tabdir / 'bin_level_diagnostics.tsv'}")
        print(diag_df.to_string(index=False))
    else:
        print("\n[done] No failing conditions had a diagnosable 2-replicate pair.")


if __name__ == "__main__":
    main()
