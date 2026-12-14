#!/usr/bin/env python3
"""spikein_qc.py -- spike-in QC for every dataset that uses spike-in normalization.

Spike-in normalization is only as good as the spike-in signal. Per dataset this reports
  1. per sample: main reads, spike reads, spike fraction (spike / (spike + main));
  2. per condition and timepoint: number of replicates, mean spike fraction, and the CV of the spike fraction across
     replicates (replicates should carry the same spike-in amount per cell; a large CV puts noise or bias into every
     fold change). Flags: LOW_SPIKE (a replicate with fewer than --min-spike-reads spike reads), HIGH_CV (CV above --max-cv);
  3. per contrast: median per-gene log2FC with spike-in size factors and with DESeq2 median-of-ratios, and their difference.
     Median-of-ratios assumes most genes are unchanged, so the difference is a model-free estimate of the global shift
     that self-normalization removes.
Datasets whose spike reads are all zero (no spike-in genome, e.g. Arabidopsis) are reported as `no_spikein` and skipped for 2 and 3.

Inputs: --results-dir, --manifest-dir (datasets_manifest.tsv, for baseline and treated labels), --outdir,
--dataset (repeatable; default every dataset with a cohort report), --min-spike-reads (default 5000), --max-cv (default 0.25).
Outputs
  tables/cross_species/spikein_qc/spikein_qc_per_sample.tsv, spikein_qc_per_group.tsv, spikein_qc_contrast_shift.tsv
  figures/cross_species/spikein_qc/spikein_qc.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, dataset_style, organism_color, savefig, wrap_title

DEFAULT_BASE, DEFAULT_TREAT = "no_heat_shock", "heat_shock"


def median_of_ratios_factors(counts_wide):
    """Classic DESeq2 size factors: median over genes (with no zeros) of
    count / geometric-mean-across-samples."""
    x = counts_wide.to_numpy(dtype=float)
    ok = (x > 0).all(axis=0)
    if ok.sum() < 10:
        return None
    logx = np.log(x[:, ok])
    ref = logx.mean(axis=0)
    return pd.Series(np.exp(np.median(logx - ref, axis=1)), index=counts_wide.index)


def contrast_shift(results_dir, dataset_dir, base_cond, treat_cond, tp, counts_df):
    sub = counts_df[(counts_df["condition"] == base_cond)
                    | ((counts_df["condition"] == treat_cond) & (counts_df["timepoint"] == tp))].copy()
    trunc = set(sub.loc[sub["is_truncated"] == 1, "gene_id"])
    sub = sub[~sub["gene_id"].isin(trunc)]
    sub["group"] = np.where(sub["condition"] == base_cond, "baseline", "treated")
    sub["sample"] = sub["group"] + "_rep" + sub["replicate"].astype(str)
    wide = sub.pivot_table(index="sample", columns="gene_id", values="body_count", aggfunc="sum", fill_value=0)
    wide = wide.loc[:, wide.sum(axis=0) >= 10]
    grp = sub.drop_duplicates("sample").set_index("sample")["group"].loc[wide.index]
    if (grp == "baseline").sum() < 1 or (grp == "treated").sum() < 1 or wide.shape[1] < 10:
        return None
    smap = {s: (r["condition"], r["timepoint"], r["replicate"])
            for s, r in sub.drop_duplicates("sample").set_index("sample").loc[wide.index].iterrows()}
    sf_spike = common.deseq2_spikein_size_factors(results_dir, dataset_dir, smap)
    sf_mor = median_of_ratios_factors(wide)
    if sf_spike is None or sf_mor is None:
        return None

    def median_lfc(sf):
        norm = wide.div(sf.reindex(wide.index), axis=0)
        b, t = norm[grp == "baseline"].mean(), norm[grp == "treated"].mean()
        return float(np.median(np.log2((t + 0.5) / (b + 0.5))))

    m_spike, m_mor = median_lfc(sf_spike), median_lfc(sf_mor)
    return {"median_log2fc_spikein": m_spike, "median_log2fc_median_of_ratios": m_mor,
            "shift_removed_by_self_normalization": m_spike - m_mor, "n_genes": int(wide.shape[1])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--min-spike-reads", type=float, default=5000)
    ap.add_argument("--max-cv", type=float, default=0.25)
    args = ap.parse_args()

    apply_style()
    figdir, tabdir = common.script_output_dirs(args.outdir, "spikein_qc")
    manifest = common.load_datasets_manifest(args.manifest_dir) if args.manifest_dir else None
    datasets = args.dataset or common.discover_dataset_dirs(args.results_dir)

    per_sample, per_group, shifts = [], [], []
    for ds in datasets:
        try:
            reads = common.load_replicate_spikein_reads(args.results_dir, ds, honor_manifest=False)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {ds}: {type(e).__name__}: {e}")
            continue
        reads["dataset"] = ds
        reads["spike_fraction"] = reads["spike_reads"] / (reads["spike_reads"] + reads["main_reads"]).replace(0, np.nan)
        mrow = common.manifest_row(manifest, ds)
        organism = mrow["organism"] if mrow is not None else common.infer_organism(ds)
        reads["organism"] = organism
        has_spike = bool((reads["spike_reads"] > 0).any())
        reads["status"] = "ok" if has_spike else "no_spikein"
        per_sample.append(reads)
        if not has_spike:
            print(f"[info] {ds}: no spike-in reads -- reported as no_spikein")
            continue
        for (cond, tp), g in reads.groupby(["condition", "timepoint"]):
            frac = g["spike_fraction"].to_numpy()
            cv = float(np.std(frac, ddof=1) / np.mean(frac)) if len(frac) > 1 and np.mean(frac) > 0 else np.nan
            flags = []
            if (g["spike_reads"] < args.min_spike_reads).any():
                flags.append("LOW_SPIKE")
            if not np.isnan(cv) and cv > args.max_cv:
                flags.append("HIGH_CV")
            per_group.append({"dataset": ds, "organism": organism, "condition": cond, "timepoint": tp,
                              "n_reps": len(g), "mean_spike_fraction": float(np.mean(frac)),
                              "min_spike_reads": float(g["spike_reads"].min()), "cv_spike_fraction": cv,
                              "flags": ";".join(flags) or "ok"})
        # arm-aware baseline/treated labels
        arms = [(DEFAULT_BASE, DEFAULT_TREAT)]
        if manifest is not None and ds in set(manifest["dataset_dir"]):
            rows = manifest[manifest["dataset_dir"] == ds]
            arms = [(str(r["baseline_condition"]), str(r["treated_condition"])) for _, r in rows.iterrows()]
        try:
            counts_df = common.load_replicate_counts(args.results_dir, ds)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {ds}: counts unavailable for contrast shift ({e})")
            continue
        for b, t in arms:
            for tp in sorted(counts_df.loc[counts_df["condition"] == t, "timepoint"].unique()):
                r = contrast_shift(args.results_dir, ds, b, t, tp, counts_df)
                if r:
                    r.update({"dataset": ds, "organism": organism, "baseline_condition": b,
                              "treated_condition": t, "treated_timepoint_min": tp})
                    shifts.append(r)

    if not per_sample:
        print("[done] nothing to report")
        return
    ps = pd.concat(per_sample, ignore_index=True)
    common.atomic_write_csv(ps, tabdir / "spikein_qc_per_sample.tsv", sep="\t")
    pg = pd.DataFrame(per_group)
    sh = pd.DataFrame(shifts)
    if len(pg):
        common.atomic_write_csv(pg, tabdir / "spikein_qc_per_group.tsv", sep="\t")
        bad = pg[pg["flags"] != "ok"]
        print(f"[info] {len(pg)} condition groups checked, {len(bad)} flagged")
        if len(bad):
            print(bad[["dataset", "condition", "timepoint", "n_reps", "cv_spike_fraction", "flags"]].to_string(index=False))
    if len(sh):
        common.atomic_write_csv(sh, tabdir / "spikein_qc_contrast_shift.tsv", sep="\t")
        print(sh[["dataset", "treated_timepoint_min", "median_log2fc_spikein",
                  "median_log2fc_median_of_ratios", "shift_removed_by_self_normalization"]].round(3).to_string(index=False))

    ok = ps[ps["status"] == "ok"]
    if len(ok):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        order = list(dict.fromkeys(ok["dataset"]))
        rng = np.random.default_rng(0)
        ax = axes[0]
        for i, ds in enumerate(order):
            g = ok[ok["dataset"] == ds]
            ax.scatter(np.full(len(g), i) + rng.uniform(-0.15, 0.15, len(g)), g["spike_fraction"], s=14,
                       color=organism_color(g["organism"].iloc[0]), alpha=0.8)
        ax.set_yscale("log")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([dataset_style(d)["label"] for d in order], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("spike fraction = spike / (spike + main)")
        ax.set_title("Spike-in fraction per sample", fontsize=9)
        ax = axes[1]
        if len(sh):
            for _, r in sh.iterrows():
                ax.scatter(r["median_log2fc_median_of_ratios"], r["median_log2fc_spikein"],
                           color=organism_color(r["organism"]), s=40, edgecolor="black", linewidths=0.5)
            lim = float(np.nanmax(np.abs(sh[["median_log2fc_spikein", "median_log2fc_median_of_ratios"]].to_numpy()))) * 1.1 + 0.05
            ax.plot([-lim, lim], [-lim, lim], "k:", lw=0.6)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        ax.set_xlabel("median log2FC, DESeq2 median-of-ratios")
        ax.set_ylabel("median log2FC, spike-in size factors")
        ax.set_title("Distance from diagonal = global shift that\nself-normalization removes", fontsize=9)
        fig.suptitle(wrap_title("Spike-in QC"), fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        savefig(fig, figdir / "spikein_qc.png")
        plt.close(fig)
    print(f"Done. Tables in {tabdir}")


if __name__ == "__main__":
    main()
