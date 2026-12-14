#!/usr/bin/env python3
"""gene_end_normalization.py -- DESeq2 with gene-end size factors, as an alternative to spike-in normalization.

For datasets without a usable spike-in (GSE89230: dm6 fraction about 0.02%, scales with depth) or with a spike-in that varies
too much between replicates (dog: 4-7x within a condition). Pol II at the 3' end of genes is assumed unchanged by the stress
(Vihervaara 2017), so the raw 3' reads in a window ending at each gene's TES give a per-sample scale. The window is that of
TrackTx module 08 (gene_end_method=tes_window, 500 bp, at least 10 reads), computed per replicate from the replicate BAMs on one
gene set shared by all samples of a dataset (genes with at least that many reads in every sample).
size_factor_i = total_i / geomean(totals in the contrast).

dual_normalization_robustness.tsv puts, for every contrast, the normalization of differential_expression.py (spike-in or median
of ratios) next to this one: significant up and down, median log2FC, rank agreement of the per-gene log2FC, overlap of the
significant sets, and the median log2FC of the chaperone panel under each normalization (`hsp_direction_kept`: positive under both).
The pausing change is a within-sample TSS/body ratio and does not depend on the size factor.

Two passes: `--method tes_window` (default, every dataset) and `--method long_gene` (the gene-end window of Vihervaara 2017 and
Himanen 2025, TSS + offset to TES - tail, genes longer than MIN_LEN) for datasets with enough long genes (human, dog, mouse;
Drosophila and Arabidopsis have too few).
Outputs (tables/cross_species/gene_end_normalization/, suffix `.long_gene` for the second pass)
  gene_end_totals.tsv                per-sample window totals
  gene_end_de_all_contrasts.tsv      DESeq2 table, normalization="gene_end"
  gene_end_vs_spikein.tsv            per contrast: n significant up and down and median log2FC, gene end against the main table
  dual_normalization_robustness.tsv  one row per contrast, both normalizations
Needs bedtools. Default datasets: every dataset of the differential expression table except the hg19 rerun of the celastrol data.
"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common  # noqa: E402
from style import apply_style, savefig  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "de01", Path(__file__).resolve().parents[1] / "2_expression" / "differential_expression.py")
de01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de01)

_spec7 = importlib.util.spec_from_file_location(
    "hsp07", Path(__file__).resolve().parents[1] / "3_pausing" / "hsp_pausing.py")
hsp07 = importlib.util.module_from_spec(_spec7)
_spec7.loader.exec_module(hsp07)

WINDOW, MIN_READS = 500, 10
# long_gene = module 08 gene_end_method=long_gene (Himanen 2025 / Vihervaara 2017): TSS+offset to TES-tail, genes > MIN_LEN
METHOD, TSS_OFFSET, TAIL, MIN_LEN = "tes_window", 100000, 500, 150000


def SFX():
    return "" if METHOD == "tes_window" else "." + METHOD


def tes_windows(results_dir, ds, outdir):
    gfile = next((Path(results_dir) / ds / "00_references").glob("*/*.genes.tsv"))
    g = pd.read_csv(gfile, sep="\t")
    plus = g["strand"] == "+"
    if METHOD == "long_gene":
        g = g[g["end"] - g["start"] + 1 >= MIN_LEN]
        plus = g["strand"] == "+"
        lo = np.where(plus, g["tss"] - 1 + TSS_OFFSET, g["tes"] - 1 + TAIL)
        hi = np.where(plus, g["tes"] - TAIL, g["tss"] - TSS_OFFSET)
    else:
        lo = np.where(plus, g["tes"] - WINDOW, g["tes"] - 1).clip(min=0)
        hi = np.where(plus, g["tes"], g["tes"] - 1 + WINDOW)
    w = pd.DataFrame({"chr": g["chr"], "lo": lo, "hi": hi, "gene_id": g["gene_id"],
                      "z": 0, "strand": g["strand"]})
    w = w[w.hi > w.lo]
    paths = {}
    for s, tag in (("+", "pos"), ("-", "neg")):
        p = outdir / f"{ds}.{METHOD}_windows.{tag}.bed"
        w[w.strand == s].to_csv(p, sep="\t", header=False, index=False)
        subprocess.run(f"LC_ALL=C sort -k1,1 -k2,2n {p} -o {p}", shell=True, check=True)  # bedtools map needs C-locale sort
        paths[s] = p
    return paths


def window_counts(bam, wins):
    """Raw 3' reads per TES window for one BAM (same genomecov call as module 06)."""
    tot = {}
    for s, wbed in wins.items():
        cmd = (f"bedtools genomecov -ibam {bam} -3 -strand {s} -bg | LC_ALL=C sort -k1,1 -k2,2n | "
               f"bedtools map -a {wbed} -b - -c 4 -o sum -null 0")
        out = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True,
                             executable="/bin/bash").stdout
        for line in out.splitlines():
            f = line.split("\t")
            tot[f[3]] = abs(float(f[6]))
    return pd.Series(tot)


def sample_totals(results_dir, ds, outdir):
    cache = outdir / (f"{ds}.window_counts.tsv" if METHOD == "tes_window" else f"{ds}.window_counts.{METHOD}.tsv")
    meta = pd.read_csv(Path(results_dir) / ds / "08b_pol_metrics_per_replicate" /
                       "pol_gene_metrics_per_replicate.tsv", sep="\t")[
        ["sample_id", "condition", "timepoint", "replicate"]].drop_duplicates()
    bams = {sid: Path(results_dir) / ds / "02_alignments" / sid / f"{sid}.bam" for sid in meta["sample_id"]}
    if common.is_fresh(cache, *bams.values(), next((Path(results_dir) / ds / "00_references").glob("*/*.genes.tsv"))):
        mat = pd.read_csv(cache, sep="\t", index_col=0)
    else:
        wins = tes_windows(results_dir, ds, outdir)
        cols = {}
        for sid in meta["sample_id"]:
            bam = bams[sid]
            print(f"[info] {ds}: window counts for {sid}", flush=True)
            cols[sid] = window_counts(bam, wins)
        mat = pd.DataFrame(cols)
        mat.to_csv(cache, sep="\t")
    used = (mat >= MIN_READS).all(axis=1)
    meta["window_total"] = meta["sample_id"].map(mat[used].sum())
    meta["n_genes_used"] = int(used.sum())
    return meta


def robustness_table(spike, gene_end, panels, thr=0.05):
    """One row per (dataset, arm, timepoint): the two normalizations side by side.
    spike / gene_end: DESeq2 tables with gene_id, gene_name, log2FoldChange, padj, dataset,
    arm_label, treated_timepoint_min. panels: {dataset: set of upper-case gene symbols}."""
    keys = ["dataset", "arm_label", "treated_timepoint_min"]
    spike = spike.assign(arm_label=spike["arm_label"].fillna(""))
    gene_end = gene_end.assign(arm_label=gene_end["arm_label"].fillna(""))
    rows = []
    for key, b in gene_end.groupby(keys):
        a = spike[(spike[keys[0]] == key[0]) & (spike[keys[1]] == key[1]) & (spike[keys[2]] == key[2])]
        if a.empty:
            continue
        m = a.merge(b, on="gene_id", suffixes=("_a", "_b")).dropna(subset=["log2FoldChange_a", "log2FoldChange_b"])
        sig_a = set(a.loc[common.response_sig(a), "gene_id"])
        sig_b = set(b.loc[common.response_sig(b), "gene_id"])
        panel = panels.get(key[0], set())
        pa = a[a["gene_name"].str.upper().isin(panel)] if panel else a.iloc[0:0]
        pb = b[b["gene_name"].str.upper().isin(panel)] if panel else b.iloc[0:0]
        pa_med = float(pa["log2FoldChange"].median()) if len(pa) else np.nan
        pb_med = float(pb["log2FoldChange"].median()) if len(pb) else np.nan
        rows.append({
            "dataset": key[0], "arm_label": key[1], "timepoint_min": key[2],
            "normalization_a": a["normalization"].iloc[0], "normalization_b": b["normalization"].iloc[0],
            "n_genes_both": len(m),
            "rho_log2fc_between_normalizations": float(spearmanr(m["log2FoldChange_a"], m["log2FoldChange_b"])[0]) if len(m) > 2 else np.nan,
            "n_sig_up_a": common.response_counts(a)[0],
            "n_sig_down_a": common.response_counts(a)[1],
            "n_sig_up_b": common.response_counts(b)[0],
            "n_sig_down_b": common.response_counts(b)[1],
            "sig_jaccard": len(sig_a & sig_b) / len(sig_a | sig_b) if (sig_a | sig_b) else np.nan,
            "median_log2fc_a": float(a["log2FoldChange"].median()), "median_log2fc_b": float(b["log2FoldChange"].median()),
            "global_shift_sign_kept": bool(np.sign(a["log2FoldChange"].median()) == np.sign(b["log2FoldChange"].median())),
            "hsp_panel_n": int(len(pa)), "hsp_median_log2fc_a": pa_med, "hsp_median_log2fc_b": pb_med,
            "hsp_direction_kept": bool(pa_med > 0 and pb_med > 0) if np.isfinite(pa_med) and np.isfinite(pb_med) else np.nan})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dataset", action="append",
                    help="default: every dataset whose rows in the differential expression table are not per-replicate spike-in")
    ap.add_argument("--padj-threshold", type=float, default=0.05)
    ap.add_argument("--method", choices=["tes_window", "long_gene"], default="tes_window")
    a = ap.parse_args()
    global METHOD
    METHOD = a.method

    _, tabdir = common.script_output_dirs(a.outdir, "gene_end_normalization")
    manifest = common.load_datasets_manifest(a.manifest_dir)
    ref = pd.read_csv(Path(a.outdir) / "tables/cross_species/differential_expression/"
                      "differential_expression_all_contrasts.tsv", sep="\t", low_memory=False)
    if not a.dataset:
        a.dataset = sorted(d for d in ref["dataset"].unique() if not d.endswith("_hg19"))
    totals, results = [], []
    for ds in a.dataset:
        organism = manifest.loc[manifest.dataset_dir == ds, "organism"].iloc[0]
        if not (Path(a.results_dir) / ds / "08b_pol_metrics_per_replicate" / "pol_gene_metrics_per_replicate.tsv").exists():
            print(f"[skip] {ds}: no per-replicate metrics (single-replicate baseline, no contrast)")
            continue
        meta = sample_totals(a.results_dir, ds, tabdir)
        meta["dataset"] = ds
        totals.append(meta)
        # lane-split samples: sum totals per biological replicate
        rep = meta.groupby(["condition", "timepoint", "replicate"])["window_total"].sum()
        counts_df = common.load_replicate_counts(a.results_dir, ds)
        for arm, base, trt in de01.baseline_treated_labels(manifest, ds):
            keep = de01.compute_pooled_gene_filter(counts_df, base, trt, 10, 1.0)
            for tp in de01.enumerate_treated_timepoints(counts_df, trt):
                wide, md, names, _ = de01.build_contrast_inputs(counts_df, base, trt, tp, keep)
                if wide is None:
                    continue
                v = pd.Series({s: rep[(r.condition, r.timepoint, r.replicate)] for s, r in md.iterrows()})
                sf = v / np.exp(np.log(v).mean())
                print(f"[info] {ds} @ {tp}: gene-end size factors {sf.round(3).to_dict()}")
                res, _ = de01.run_deseq2_contrast(wide, md[["group"]], a.padj_threshold, size_factors=sf)
                res = res.reset_index().rename(columns={"index": "gene_id"})
                res["gene_name"] = res["gene_id"].map(names)
                res["dataset"], res["organism"], res["arm_label"] = ds, organism, arm
                res["treated_timepoint_min"], res["normalization"] = tp, ("gene_end" if METHOD == "tes_window" else "gene_end_" + METHOD)
                results.append(res)

    pd.concat(totals).to_csv(tabdir / f"gene_end_totals{SFX()}.tsv", sep="\t", index=False)
    if not results:
        return
    full = pd.concat(results, ignore_index=True)
    full.to_csv(tabdir / f"gene_end_de_all_contrasts{SFX()}.tsv", sep="\t", index=False)

    rows = []
    for tbl in (full, ref[ref.dataset.isin(a.dataset)]):
        tbl = tbl.assign(arm_label=tbl["arm_label"].fillna(""))
        for (ds, arm, tp), g in tbl.groupby(["dataset", "arm_label", "treated_timepoint_min"]):
            sig = g[common.response_sig(g)]     # response rule, not padj
            rows.append({"dataset": ds, "arm_label": arm, "timepoint": tp, "normalization": g["normalization"].iloc[0],
                         "n_tested": int(g.padj.notna().sum()),
                         "n_sig_up": int((sig.log2FoldChange > 0).sum()),
                         "n_sig_down": int((sig.log2FoldChange < 0).sum()),
                         "median_log2FC": round(float(g.log2FoldChange.median()), 3)})
    out = pd.DataFrame(rows).sort_values(["dataset", "arm_label", "timepoint", "normalization"])
    out.to_csv(tabdir / f"gene_end_vs_spikein{SFX()}.tsv", sep="\t", index=False)
    print(out.to_string(index=False))

    panels = {}
    for ds in a.dataset:
        try:
            organism = manifest.loc[manifest.dataset_dir == ds, "organism"].iloc[0]
            panels[ds] = {x.upper() for x in hsp07.gene_panel_for(ds, organism, a.manifest_dir)}
        except (ValueError, KeyError, IndexError, FileNotFoundError):
            panels[ds] = set()
    rob = robustness_table(ref[ref.dataset.isin(a.dataset)], full, panels, a.padj_threshold)
    rob.to_csv(tabdir / f"dual_normalization_robustness{SFX()}.tsv", sep="\t", index=False)
    if len(rob):
        kept = rob["hsp_direction_kept"].dropna()
        print(f"[robustness] chaperone-panel direction kept under both normalizations in {int(kept.sum())} of {len(kept)} "
              f"contrasts with a panel; global shift sign kept in {int(rob['global_shift_sign_kept'].sum())} of {len(rob)}")

    apply_style()
    figdir, _ = common.script_output_dirs(a.outdir, "gene_end_normalization")
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(out) + 1.6))
    for y, r in enumerate(out.itertuples()):
        ax.barh(y, r.n_sig_up, color="#D55E00")
        ax.barh(y, -r.n_sig_down, color="#0072B2")
        ax.text(r.n_sig_up + 80, y, f"{r.n_sig_down} down | {r.n_sig_up} up", va="center", ha="left", fontsize=6.5)
    ax.set_yticks(range(len(out)))
    ax.set_yticklabels([f"{r.dataset.split('_GSE')[0]}{(' ' + r.arm_label) if r.arm_label else ''} @{r.timepoint:g}  [{r.normalization}]"
                        for r in out.itertuples()],
                       fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlim(right=out.n_sig_up.max() + 2200)
    ax.set_xlabel(f"genes significant (padj < {a.padj_threshold:g}):  down (blue)  |  up (orange)")
    ax.set_title("Same replicates, different size factors: gene-end vs spike-in normalization", fontsize=9)
    savefig(fig, figdir / f"gene_end_vs_spikein{SFX()}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
