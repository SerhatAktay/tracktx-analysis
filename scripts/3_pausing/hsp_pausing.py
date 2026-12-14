#!/usr/bin/env python3
"""hsp_pausing.py -- DESeq2 volcano plus genome-wide and chaperone-panel pausing index, per dataset.

For every dataset of the heat-shock cohort (common.CROSS_SPECIES_COHORT, arm-aware) plus the celastrol dataset that has both a
DESeq2 contrast (differential_expression.py) and a curated chaperone/HSF-target gene panel. One figure per dataset: one volcano
panel per treated timepoint, and a panel with the genome-wide median pausing index and the median of the chaperone panel, baseline
through every treated timepoint, as log2(median PI / own baseline median) on one axis.

Gene panel: chaperone_ortholog_manifest.tsv, pooled over all groups of the dataset's organism (inducible HSP70, HSP40/DNAJB, HSP90, small HSP,
HSP110 for animals; the plant-specific rows for Arabidopsis), as one flat list because the line is a median over genes. The celastrol
dataset has its own 17-gene human panel (DATASET_PANELS) sized for its 6-point time course.

Conditions: the pausing index uses exactly the (baseline, treated) condition pair of the dataset's own DESeq2 rows, so the priming arm of
Arabidopsis does not enter.

Signal gate: a gene counts if it is not truncated and its summed body_count over replicates is at least --min-body-count, in every
condition and timepoint, so the median at baseline and under stress is over the same genes. HSP genes with about 0 baseline signal
drop out of the fixed panel; a warning fires when fewer than 3 panel genes remain, then read the per-gene table.
Datasets with one treated timepoint give a before/after comparison, not a trajectory.

Also written: tables/<dataset>/hsp_pausing/pausing_delta_<dataset>[_arm].tsv, per-gene log2(PI treated / PI baseline) (gate on that pair
only), the input of ortholog_conservation.py.

Inputs
  --results-dir     TrackTx results/ (read-only)
  --manifest-dir    folder with chaperone_ortholog_manifest.tsv and datasets_manifest.tsv (default: config/)
  --deseq2-table    differential_expression_all_contrasts.tsv (default: <outdir>/tables/cross_species/differential_expression/)
  --dataset         repeatable; default the cohort plus celastrol
  --outdir
  --padj-threshold  DESeq2 significance cutoff of the volcano panels (0.05)
  --top-label-n     genes labelled per volcano (default 6)
  --min-body-count  minimum summed gene-body reads over the replicates of a condition and timepoint (default 10)
Outputs
  figures/<dataset>/hsp_pausing/deseq2_volcano_hsp_pausing_combo_<dataset>.png
  tables/<dataset>/hsp_pausing/hsp_pausing_trajectory_<dataset>.tsv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from common import CROSS_SPECIES_COHORT
from style import apply_style, organism_color, dataset_style, savefig, volcano_panel, wrap_title, organism_scope_caveat

# Default datasets: the heat-shock cohort as (dataset_dir, arm_label) pairs, because a multi-arm dataset (mouse WT, HSF1KO, HSF2KO) needs
# its DESeq2 rows filtered to exactly one arm. The celastrol dataset (a chemical stressor, its own comparison axis) is added.
EXTRA_DATASETS = [("human_K562_GSE96869_celastrol", None)]
DEFAULT_DATASETS = [(ds, arm) for ds, arm, _organism in CROSS_SPECIES_COHORT] + EXTRA_DATASETS

# Dataset-specific gene panels that override the pooled organism panel: canonical human HSF1 targets (HSP70 family, HSP110, small HSP, HSP90
# paralogs, DNAJ and HOP/AHSA1/FKBP4 co-chaperones, HSPD1, SERPINH1), sized for the 6-point celastrol time course.
DATASET_PANELS = {
    "human_K562_GSE96869_celastrol": [
        "HSPA1A", "HSPA1B", "HSPA6", "HSPH1", "HSPB1", "HSP90AA1", "HSP90AB1", "HSPD1", "DNAJB1", "DNAJA1",
        "DNAJA4", "BAG3", "STIP1", "AHSA1", "FKBP4", "SERPINH1", "HSPA4L",
    ],
}


# ---------------------------------------------------------------------------
# Gene panel
# ---------------------------------------------------------------------------

def load_organism_gene_panel(manifest_dir, organism):
    path = Path(manifest_dir) / "chaperone_ortholog_manifest.tsv"
    df = pd.read_csv(path, sep="\t")
    rows = df[df["organism"] == organism]
    if rows.empty:
        raise ValueError(f"No chaperone_ortholog_manifest.tsv rows for organism={organism!r} "
                          f"-- this script only supports organisms with a curated panel there.")
    genes = []
    for syms in rows["gene_symbols"]:
        genes.extend(s.strip() for s in str(syms).split(";"))
    return sorted(set(genes))


def gene_panel_for(dataset_dir, organism, manifest_dir):
    """Dataset-specific panel if one is defined, else the pooled organism panel
    from chaperone_ortholog_manifest.tsv (ValueError if the organism has none)."""
    return sorted(set(DATASET_PANELS[dataset_dir])) if dataset_dir in DATASET_PANELS else \
        load_organism_gene_panel(manifest_dir, organism)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

load_pausing_table = common.load_pausing_table  # also runs the broken-reference-gene
# safety net (see common.py)


def gated_gene_timepoint_medians(table, gene_ids, min_body_count):
    """Median pausing index per (condition, timepoint), over the genes passing the gate (not truncated, summed body_count >=
    min_body_count) in every (condition, timepoint), so the median at baseline and under stress is over the same genes.

    Returns (DataFrame condition/timepoint/median_pi_len_norm/n_genes, {timepoint: [gene names used]} when gene_ids is given, else {}).
    """
    gated = common.pausing_gated_table(table, min_body_count)
    if gene_ids is not None:
        gated = gated[gated["gene_name"].isin(gene_ids)]
    groups = sorted({(c, t) for c, t in zip(gated["condition"], gated["timepoint"])}, key=lambda x: x[1])
    keep = common.fixed_gene_ids(gated, groups)
    rows, per_gene_used = [], {}
    for condition, tp in groups:
        g = gated[(gated["condition"] == condition) & (gated["timepoint"] == tp) & gated["pass_gate"]]
        g = g[g["gene_id"].isin(keep)]
        rows.append({"condition": condition, "timepoint": tp,
                     "median_pi_len_norm": float(g["pi_mean"].median()) if len(g) else np.nan,
                     "n_genes": len(g),
                     # Arabidopsis: PI is 0 for most genes, so the median is 0; this share is the readable number
                     "share_pi_above_0": float((g["pi_mean"] > 0).mean()) if len(g) else np.nan})
        if gene_ids is not None:
            per_gene_used[tp] = sorted(g["gene_name"].tolist())
    # explicit columns: rows is empty when no panel symbol matched the annotation
    return pd.DataFrame(rows, columns=["condition", "timepoint", "median_pi_len_norm", "n_genes", "share_pi_above_0"]).sort_values("timepoint"), per_gene_used


# ---------------------------------------------------------------------------
# Figure (pausing panel relabeled per-organism)
# ---------------------------------------------------------------------------

def plot_volcano_panel(ax, d, color, padj_threshold, top_label_n, tp):
    volcano_panel(ax, d, color, padj_threshold, top_label_n, tp)


def plot_pausing_panel(ax, genome_wide, hsp_group, n_panel_genes_max, organism, n_panel_total, baseline_condition):
    """Both series on one axis, each as log2(median PI / its own baseline median) over a fixed gene set."""
    def rel(d):
        base = d.loc[d["condition"] == baseline_condition, "median_pi_len_norm"]
        b = float(base.iloc[0]) if len(base) and base.iloc[0] > 0 else np.nan
        return np.log2(d["median_pi_len_norm"] / b)

    ax.plot(genome_wide["timepoint"], rel(genome_wide), color="#555555", marker="o", markersize=4,
            linewidth=1.4, label=f"Genome-wide (n={int(genome_wide['n_genes'].max())} genes)")
    ax.plot(hsp_group["timepoint"], rel(hsp_group), color=organism_color(organism), marker="s", markersize=4,
            linewidth=1.4, label=f"Chaperone/HSF panel (n={n_panel_genes_max}/{n_panel_total} pass gate everywhere)")
    ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
    for d, name, y in ((genome_wide, "genome-wide", 0.92), (hsp_group, "panel", 0.84)):
        base = d.loc[d["condition"] == baseline_condition, "median_pi_len_norm"]
        if len(base) and not base.iloc[0] > 0:  # median 0: the ratio is undefined, show the share of genes with pausing
            share = d.loc[d["condition"] == baseline_condition, "share_pi_above_0"].iloc[0]
            ax.text(0.02, y, f"{name}: baseline median PI = 0; {share:.0%} of genes have PI > 0", transform=ax.transAxes, fontsize=6.5)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("log2(median pausing index / baseline)\n(same genes at every timepoint)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), fontsize=6.5, frameon=False)


# ---------------------------------------------------------------------------

def process_dataset(dataset_dir, arm_label, deseq2_all, args, figdir, tabdir, manifest_dir):
    deseq2 = deseq2_all[deseq2_all["dataset"] == dataset_dir]
    deseq2 = deseq2[deseq2["arm_label"].fillna("") == (arm_label or "")]
    if deseq2.empty:
        print(f"[skip] {dataset_dir}{f' [{arm_label}]' if arm_label else ''}: no DESeq2 rows in "
              f"{args.deseq2_table} -- run differential_expression.py first")
        return
    organism = deseq2["organism"].iloc[0]
    caveat = organism_scope_caveat(organism)
    if caveat:
        print(f"[caveat] {dataset_dir}: {caveat}")
    treated_tps = sorted(deseq2["treated_timepoint_min"].unique())
    baseline_condition = deseq2["baseline_condition"].iloc[0]
    treated_condition = deseq2["treated_condition"].iloc[0]
    print(f"\n=== {dataset_dir} ({organism}): {baseline_condition} vs {treated_condition}, "
          f"{len(treated_tps)} treated timepoint(s): {treated_tps} ===")

    try:
        gene_panel = gene_panel_for(dataset_dir, organism, manifest_dir)
    except ValueError as e:
        print(f"[skip] {dataset_dir}: {e}")
        return
    print(f"[info] {organism} chaperone/HSF panel ({len(gene_panel)} genes, "
          f"{'dataset-specific panel' if dataset_dir in DATASET_PANELS else 'pooled across all chaperone_ortholog_manifest.tsv groups for this organism'}): {gene_panel}")

    pausing = load_pausing_table(args.results_dir, dataset_dir)
    n_before = len(pausing)
    pausing = pausing[pausing["condition"].isin([baseline_condition, treated_condition])]
    print(f"[info] restricted pausing table to conditions {{{baseline_condition!r}, {treated_condition!r}}} "
          f"({n_before} -> {len(pausing)} rows -- drops any other condition arm present, e.g. a priming/memory arm)")

    genome_wide, _ = gated_gene_timepoint_medians(pausing, gene_ids=None, min_body_count=args.min_body_count)
    hsp_group, per_gene_used = gated_gene_timepoint_medians(pausing, gene_ids=gene_panel,
                                                            min_body_count=args.min_body_count)
    if hsp_group.empty:
        print(f"[warn] {dataset_dir}: none of the {len(gene_panel)} panel symbols is in this dataset's gene_name column "
              f"(annotation symbol mismatch?) -- the panel trajectory is empty; the genome-wide tables are still written.")
    elif hsp_group["n_genes"].max() < 3:
        print(f"[warn] {dataset_dir}: only {int(hsp_group['n_genes'].max())} panel gene(s) pass the gate in EVERY "
              f"condition/timepoint (HSP genes have ~0 signal at baseline, so a fixed set is tiny) -- the panel "
              f"trajectory is a handful of genes; lower --min-body-count or read the per-gene delta table instead.")

    # Per-gene delta pausing index, gate applied to the (baseline, treated-tp) pair only -- the input to
    # ortholog_conservation.py and to any per-gene pausing figure.
    gated_all = common.pausing_gated_table(pausing, args.min_body_count)
    delta_frames = []
    for tp in treated_tps:
        d = common.pausing_delta(gated_all, baseline_condition, treated_condition, tp)
        d["treated_timepoint_min"] = tp
        d["in_hsp_panel"] = d["gene_name"].isin(gene_panel)
        delta_frames.append(d)
    delta = pd.concat(delta_frames, ignore_index=True)
    delta_path = tabdir / f"pausing_delta_{dataset_dir}{'_' + arm_label if arm_label else ''}.tsv"
    delta.to_csv(delta_path, sep="\t", index=False)
    print(f"[info] wrote {delta_path} ({len(delta)} gene x timepoint rows)")

    print(f"[info] genome-wide gated gene counts per timepoint:\n{genome_wide[['condition', 'timepoint', 'n_genes']].to_string(index=False)}")
    print(f"[info] chaperone/HSF panel ({len(gene_panel)} candidates) gated per timepoint:")
    for tp in sorted(per_gene_used):
        used = per_gene_used[tp]
        missing = sorted(set(gene_panel) - set(used))
        print(f"  {tp:g} min: {len(used)}/{len(gene_panel)} used -- {used}"
              + (f" (excluded: {missing})" if missing else ""))
    n_panel_genes_max = int(hsp_group["n_genes"].max()) if len(hsp_group) else 0

    trajectory = genome_wide.rename(columns={"median_pi_len_norm": "genome_wide_median_pi_len_norm",
                                              "n_genes": "genome_wide_n_genes",
                                              "share_pi_above_0": "genome_wide_share_pi_above_0"}).merge(
        hsp_group.rename(columns={"median_pi_len_norm": "hsp_panel_median_pi_len_norm",
                                   "n_genes": "hsp_panel_n_genes",
                                   "share_pi_above_0": "hsp_panel_share_pi_above_0"})[["timepoint", "hsp_panel_median_pi_len_norm", "hsp_panel_n_genes", "hsp_panel_share_pi_above_0"]],
        on="timepoint", how="outer",
    ).sort_values("timepoint")
    traj_suffix = f"_{arm_label}" if arm_label else ""
    traj_path = tabdir / f"hsp_pausing_trajectory_{dataset_dir}{traj_suffix}.tsv"
    trajectory.to_csv(traj_path, sep="\t", index=False)
    print(f"[info] wrote {traj_path}")

    color = organism_color(organism)
    fig = plt.figure(figsize=(3.4 * len(treated_tps) + 4.0, 3.8))
    gs = fig.add_gridspec(1, len(treated_tps) + 1, width_ratios=[1] * len(treated_tps) + [1.3])
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(treated_tps))]
    ax_pause = fig.add_subplot(gs[0, len(treated_tps)])

    for ax, tp in zip(axes, treated_tps):
        d = deseq2[deseq2["treated_timepoint_min"] == tp]
        plot_volcano_panel(ax, d, color, args.padj_threshold, args.top_label_n, tp)
    axes[0].set_ylabel("-log10 adjusted p-value")

    plot_pausing_panel(ax_pause, genome_wide, hsp_group, n_panel_genes_max, organism, len(gene_panel),
                       baseline_condition)

    label = dataset_style(dataset_dir).get("label", dataset_dir)
    if arm_label:
        label = f"{label} [{arm_label}]"
    if caveat:
        label = f"{label} (see organism-scope caveat)"
    fig.suptitle(wrap_title(f"{label} -- DESeq2 differential expression and Pol II pausing "
                             f"dynamics ({baseline_condition} vs {treated_condition})"), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    suffix = f"_{arm_label}" if arm_label else ""
    outpath = figdir / f"deseq2_volcano_hsp_pausing_combo_{dataset_dir}{suffix}.png"
    savefig(fig, outpath)
    plt.close(fig)
    print(f"[info] wrote {outpath}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", default=str(Path(__file__).resolve().parents[2] / "config"))
    ap.add_argument("--deseq2-table", default=None,
                     help="Path to differential_expression_all_contrasts.tsv "
                          "(default: <outdir>/tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv)")
    ap.add_argument("--dataset", action="append", default=None,
                     help=f"Repeatable dataset_dir name (single-arm only; for mouse's arms use "
                          f"the default cohort or edit DEFAULT_DATASETS). Default: {DEFAULT_DATASETS}")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--padj-threshold", type=float, default=0.05)
    ap.add_argument("--top-label-n", type=int, default=6)
    ap.add_argument("--min-body-count", type=float, default=10.0)
    args = ap.parse_args()

    apply_style()
    outdir = Path(args.outdir)

    deseq2_table = Path(args.deseq2_table) if args.deseq2_table else (
        outdir / "tables" / "cross_species" / "differential_expression" / "differential_expression_all_contrasts.tsv")
    deseq2_all = pd.read_csv(deseq2_table, sep="\t", low_memory=False)

    dataset_arm_pairs = [(ds, None) for ds in args.dataset] if args.dataset else DEFAULT_DATASETS
    for ds, arm_label in dataset_arm_pairs:
        tag = f"{ds} [{arm_label}]" if arm_label else ds
        try:
            figdir, tabdir = common.script_output_dirs(outdir, "hsp_pausing", ds)
            process_dataset(ds, arm_label, deseq2_all, args, figdir, tabdir, args.manifest_dir)
        except Exception as e:
            print(f"[ERROR] {tag}: unexpected failure ({type(e).__name__}: {e}) -- skipping, continuing with the rest.")

    print("\nDone.")


if __name__ == "__main__":
    main()
