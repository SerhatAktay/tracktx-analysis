#!/usr/bin/env python3
"""differential_expression.py -- genome-wide differential expression (DESeq2) of every dataset, on per-replicate counts.

DESeq2 (pydeseq2) is run on raw gene-body counts of each replicate, never on a condition-merged track, so conditions whose
replicates fail the TrackTx concordance check (no merged track) are handled like any other. Every dataset under
--results-dir with a baseline-versus-treated contrast and at least 2 replicates per group is run; datasets with fewer
replicates are skipped with a warning. Baseline and treated labels come from datasets_manifest.tsv, else "no_heat_shock" and
"heat_shock". Multi-arm datasets (mouse WT, HSF1KO, HSF2KO) get one contrast per arm plus the genotype x treatment interaction.

Inputs
  --results-dir      TrackTx results/ directory (read-only)
  --manifest-dir     folder with datasets_manifest.tsv (baseline and treated labels, organism, styling)
  --outdir
  --min-total-count  minimum summed raw gene-body count over all samples of the dataset for a gene to be tested (default 10)
  --min-total-cpm    depth-normalized companion, same pooling (default 1.0); both must pass
  --padj-threshold   adjusted p-value cutoff for "significant" (default 0.05)
  --top-n            up and down genes kept per contrast in the top-genes table (default 25; 8 labelled per volcano)
Outputs (tables/cross_species/differential_expression/)
  differential_expression_all_contrasts.tsv   DESeq2 results, every tested gene, every contrast
  differential_expression_top_genes.tsv       top-N significant up and down genes per contrast
  differential_expression_contrast_summary.tsv  per contrast: n tested, n significant up and down
  differential_expression_interaction.tsv     multi-arm datasets: Wald test of the genotype x treatment interaction (is the
                                              response in a KO arm different from the WT arm); this, not "significant in WT but
                                              not in KO", is the test of HSF dependence
  figures/<dataset_dir>/differential_expression/deseq2_volcano_<dataset>.png (one subplot per treated timepoint)
  figures/cross_species/differential_expression/deseq2_contrast_summary.png
Extra columns of the all-contrasts table
  spike_mode               "replicate" or "pooled" (common.deseq2_spikein_size_factors, mode="auto"), "none" for median_of_ratios rows
  normalization            "spikein" or "median_of_ratios"; median-of-ratios cannot see a genome-wide shift, so global-shift
                           read-outs use spikein rows only
  log2FoldChange_shrunk, lfcSE_shrunk   pydeseq2 lfc_shrink of the treated coefficient, for ranking, averaging and correlation;
                           log2FoldChange and padj stay the unshrunk Wald results
Needs pandas, numpy, matplotlib, pydeseq2 (versions in environment.yml). The fit is deterministic.
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, organism_color, dataset_style, savefig, volcano_panel, wrap_title

MIN_REPLICATES = 2
DEFAULT_BASELINE_CONDITION = "no_heat_shock"
DEFAULT_TREATED_CONDITION = "heat_shock"


# ---------------------------------------------------------------------------
# Contrast construction -- always per-replicate, never merged
# ---------------------------------------------------------------------------

def baseline_treated_labels(manifest_df, dataset_dir):
    """Returns a list of (arm_label, baseline_condition, treated_condition)
    tuples -- one per datasets_manifest.tsv row matching dataset_dir.

    Almost every dataset has exactly one matching row and arm_label == "":
    single-arm, callers should treat it as the one default contrast. A
    genotype/design-variable dataset (mouse_MEF_GSE183243's WT/HSF1KO/
    HSF2KO) has multiple rows sharing one dataset_dir, one per arm,
    distinguished by a non-empty arm_label, so each genotype's own
    heat-shock contrast is tested separately (needed for the mouse
    HSF1/HSF2-KO mechanistic figure).
    """
    if manifest_df is None or dataset_dir not in set(manifest_df.get("dataset_dir", [])):
        return [("", DEFAULT_BASELINE_CONDITION, DEFAULT_TREATED_CONDITION)]
    rows = manifest_df[manifest_df["dataset_dir"] == dataset_dir]
    out = []
    for _, row in rows.iterrows():
        baseline = row.get("baseline_condition", DEFAULT_BASELINE_CONDITION)
        treated = row.get("treated_condition", DEFAULT_TREATED_CONDITION)
        if pd.notna(baseline) and pd.notna(treated):
            arm = row.get("arm_label", "")
            arm = "" if pd.isna(arm) else str(arm)
            out.append((arm, str(baseline), str(treated)))
    return out or [("", DEFAULT_BASELINE_CONDITION, DEFAULT_TREATED_CONDITION)]


def enumerate_treated_timepoints(counts_df, treated_condition):
    return sorted(counts_df.loc[counts_df["condition"] == treated_condition, "timepoint"].unique())


def compute_pooled_gene_filter(counts_df, baseline_condition, treated_condition, min_total_count, min_total_cpm):
    """Gene-inclusion filter, computed once per dataset and pooled across every treated timepoint (not per contrast), so every
    timepoint tests the same gene set and a cross-timepoint trajectory is not confounded by a moving gene universe.

    Two thresholds, both required, for two different reasons:
      - min_total_count (raw reads, summed across every pooled sample):
        a floor against testing genes with essentially no data at all.
      - min_total_cpm (library-depth-normalized, each sample's total gene-body count as library size): datasets span about 3 orders
        of magnitude in depth, so a fixed raw-count floor is laxer for a deep library; CPM puts every dataset on the same relative footing.
    """
    sub = counts_df[
        (counts_df["condition"] == baseline_condition) | (counts_df["condition"] == treated_condition)
    ].copy()
    truncated_genes = set(sub.loc[sub["is_truncated"] == 1, "gene_id"])
    sub = sub[~sub["gene_id"].isin(truncated_genes)]
    sub["sample"] = sub["condition"] + "_" + sub["timepoint"].astype(str) + "_rep" + sub["replicate"].astype(str)

    wide = sub.pivot_table(index="sample", columns="gene_id", values="body_count", aggfunc="sum", fill_value=0)
    library_sizes = wide.sum(axis=1)
    cpm = wide.div(library_sizes.replace(0, np.nan), axis=0) * 1e6

    passes_count = wide.sum(axis=0) >= min_total_count
    passes_cpm = cpm.sum(axis=0) >= min_total_cpm
    return set(wide.columns[passes_count & passes_cpm])


def build_contrast_inputs(counts_df, baseline_condition, treated_condition, treated_timepoint, keep_genes):
    """
    Build a (samples x genes) raw body-count matrix and sample metadata for
    one baseline-vs-treated-timepoint contrast, using every biological
    replicate found in TrackTx's own per-replicate output -- regardless of
    whether those replicates merged cleanly. Returns (None, None, None,
    (n_baseline, n_treated)) if replication requirements aren't met.

    keep_genes: the dataset-level gene set from compute_pooled_gene_filter
    (called once per dataset, not per contrast -- see that function).
    """
    sub = counts_df[
        (counts_df["condition"] == baseline_condition)
        | ((counts_df["condition"] == treated_condition) & (counts_df["timepoint"] == treated_timepoint))
    ].copy()
    sub["group"] = np.where(sub["condition"] == baseline_condition, "baseline", "treated")
    sub["sample"] = sub["group"] + "_rep" + sub["replicate"].astype(str)

    n_baseline = sub.loc[sub["group"] == "baseline", "sample"].nunique()
    n_treated = sub.loc[sub["group"] == "treated", "sample"].nunique()
    if n_baseline < MIN_REPLICATES or n_treated < MIN_REPLICATES:
        return None, None, None, (n_baseline, n_treated)

    sub = sub[sub["gene_id"].isin(keep_genes)]

    wide = sub.pivot_table(index="sample", columns="gene_id", values="body_count", aggfunc="sum", fill_value=0)
    wide = wide.astype(int)

    metadata = sub.drop_duplicates("sample").set_index("sample")[
        ["group", "condition", "timepoint", "replicate"]
    ].loc[wide.index]
    gene_names = sub.drop_duplicates("gene_id").set_index("gene_id")["gene_name"]

    return wide, metadata, gene_names, (n_baseline, n_treated)


def run_deseq2_contrast(counts_wide, metadata, alpha, size_factors=None):
    """One baseline-vs-treated contrast through common.fit_deseq2 (see its
    docstring for the spike-in size-factor mechanics and the guard against
    pydeseq2 silently overwriting them). Returns (results_df, normalization)
    where normalization is "spikein" or "median_of_ratios" -- recorded per
    row downstream because median-of-ratios CANNOT see a genome-wide shift
    (it centers the median log2FC on 0 by construction), so any attenuation
    read-out must be restricted to spike-in-normalized rows (global_shift_intervals.py does).

    Also returns log2FoldChange_shrunk / lfcSE_shrunk (pydeseq2 lfc_shrink):
    use those, not the raw MLE, for ranking genes, averaging fold-changes or
    correlating across datasets -- at n=2 the MLE of low-count genes is noise.
    """
    return common.fit_deseq2(
        counts_wide, metadata, design="~group", contrast=["group", "treated", "baseline"],
        alpha=alpha, size_factors=size_factors, ref_levels={"group": "baseline"},
        shrink_coeff="group[T.treated]",
    )


def run_dataset(dataset_dir, organism, baseline_cond, treated_cond, results_dir,
                 min_total_count, min_total_cpm, padj_threshold):
    counts_df = common.load_replicate_counts(results_dir, dataset_dir)
    treated_tps = enumerate_treated_timepoints(counts_df, treated_cond)
    if not treated_tps:
        print(f"[warn] {dataset_dir}: no treated timepoints found for condition {treated_cond!r}, skipping")
        return []

    keep_genes = compute_pooled_gene_filter(counts_df, baseline_cond, treated_cond, min_total_count, min_total_cpm)

    results = []
    for tp in treated_tps:
        wide, metadata, gene_names, (n_b, n_t) = build_contrast_inputs(
            counts_df, baseline_cond, treated_cond, tp, keep_genes
        )
        if wide is None:
            print(f"[warn] {dataset_dir} @ {tp} min: only {n_b} baseline / {n_t} treated "
                  f"replicate(s) (<{MIN_REPLICATES} required) -- skipping DESeq2 for this contrast")
            continue

        if wide.shape[1] == 0:
            print(f"[skip] {dataset_dir} @ {tp} min: 0 genes survived the min-total-count filter "
                  f"(>=1 replicate group has essentially no signal against this gene catalog -- often a sign "
                  f"the wrong/empty gene catalog was used for this genome, not just low depth) -- skipping DESeq2")
            continue

        sample_index_map = {
            s: (r["condition"], r["timepoint"], r["replicate"]) for s, r in metadata.iterrows()
        }
        size_factors = common.deseq2_spikein_size_factors(results_dir, dataset_dir, sample_index_map)
        if size_factors is not None:
            print(f"[info] {dataset_dir} @ {tp} min: {wide.shape[1]} genes tested, "
                  f"{n_b} baseline / {n_t} treated replicates -- fitting DESeq2 with spike-in-derived "
                  f"size factors (not DESeq2's own default normalization -- see "
                  f"common.deseq2_spikein_size_factors docstring for why that matters for a "
                  f"genome-wide-attenuation phenotype)...")
        else:
            print(f"[info] {dataset_dir} @ {tp} min: {wide.shape[1]} genes tested, "
                  f"{n_b} baseline / {n_t} treated replicates -- no usable spike-in reads for this "
                  f"contrast (dataset has no spike-in genome, or an idxstats file is missing) -- "
                  f"falling back to DESeq2's own default median-of-ratios normalization...")
        res, normalization = run_deseq2_contrast(wide, metadata[["group"]], alpha=padj_threshold,
                                                 size_factors=size_factors)
        res = res.reset_index().rename(columns={"index": "gene_id"})
        res["normalization"] = normalization
        res["spike_mode"] = common.resolve_spike_mode(results_dir, dataset_dir) if normalization == "spikein" else "none"
        res["gene_name"] = res["gene_id"].map(gene_names)
        res["dataset"] = dataset_dir
        res["organism"] = organism
        res["baseline_condition"] = baseline_cond
        res["treated_condition"] = treated_cond
        res["treated_timepoint_min"] = tp
        res["n_baseline_reps"] = n_b
        res["n_treated_reps"] = n_t
        results.append(res)
    return results


# ---------------------------------------------------------------------------
# Genotype x treatment interaction (multi-arm datasets, e.g. mouse WT/HSF1KO/HSF2KO)
# ---------------------------------------------------------------------------

def run_interaction_dataset(dataset_dir, organism, arms, results_dir, min_total_count, min_total_cpm,
                            padj_threshold):
    """Formal test of "is the heat-shock response different in arm X than in
    the reference arm?" -- design ~ genotype + treatment + genotype:treatment,
    Wald test on the interaction coefficient:
        log2FC_interaction = (heat effect in test arm) - (heat effect in reference arm)

    Running each arm's heat-shock contrast separately and comparing
    "significant in WT, not significant in KO" is NOT a test of dependence
    (the difference between significant and non-significant is not itself
    significant, and at n=2 a null in the KO arm mostly reflects power).
    The reference arm is the arm labelled "WT" (else the first arm listed).
    """
    counts_df = common.load_replicate_counts(results_dir, dataset_dir)
    ref = next((a for a in arms if a[0].upper() == "WT"), arms[0])
    ref_label, ref_b, ref_t = ref
    out = []
    for test_label, test_b, test_t in arms:
        if test_label == ref_label:
            continue
        keep = compute_pooled_gene_filter(counts_df, ref_b, ref_t, min_total_count, min_total_cpm) \
            & compute_pooled_gene_filter(counts_df, test_b, test_t, min_total_count, min_total_cpm)
        for tp in enumerate_treated_timepoints(counts_df, ref_t):
            cond_role = {ref_b: ("ref", "baseline"), test_b: ("test", "baseline"),
                         ref_t: ("ref", "treated"), test_t: ("test", "treated")}
            sub = counts_df[counts_df["condition"].isin(cond_role) &
                            (counts_df["condition"].isin([ref_b, test_b]) | (counts_df["timepoint"] == tp))].copy()
            sub = sub[sub["gene_id"].isin(keep)]
            sub["genotype"] = sub["condition"].map(lambda c: cond_role[c][0])
            sub["treatment"] = sub["condition"].map(lambda c: cond_role[c][1])
            sub["sample"] = sub["genotype"] + "_" + sub["treatment"] + "_rep" + sub["replicate"].astype(str)
            meta = sub.drop_duplicates("sample").set_index("sample")[["genotype", "treatment", "condition",
                                                                       "timepoint", "replicate"]]
            cell_n = meta.groupby(["genotype", "treatment"]).size()
            if len(cell_n) < 4 or cell_n.min() < MIN_REPLICATES:
                print(f"[warn] {dataset_dir} interaction {test_label} vs {ref_label} @ {tp}: a design cell has "
                      f"<{MIN_REPLICATES} replicates ({cell_n.to_dict()}) -- skipping")
                continue
            wide = sub.pivot_table(index="sample", columns="gene_id", values="body_count",
                                   aggfunc="sum", fill_value=0).astype(int)
            meta = meta.loc[wide.index]
            gene_names = sub.drop_duplicates("gene_id").set_index("gene_id")["gene_name"]
            smap = {smp: (r["condition"], r["timepoint"], r["replicate"]) for smp, r in meta.iterrows()}
            sf = common.deseq2_spikein_size_factors(results_dir, dataset_dir, smap)
            res, norm = common.fit_deseq2(
                wide, meta[["genotype", "treatment"]], design="~genotype + treatment + genotype:treatment",
                contrast=lambda cols: [1.0 if (":" in c and "genotype" in c and "treatment" in c) else 0.0 for c in cols],
                alpha=padj_threshold, size_factors=sf, ref_levels={"genotype": "ref", "treatment": "baseline"},
                shrink_coeff="genotype[T.test]:treatment[T.treated]",
            )
            res = res.reset_index().rename(columns={"index": "gene_id"})
            res["gene_name"] = res["gene_id"].map(gene_names)
            res["dataset"] = dataset_dir
            res["organism"] = organism
            res["reference_arm"] = ref_label
            res["test_arm"] = test_label
            res["treated_timepoint_min"] = tp
            res["normalization"] = norm
            res["n_reps_per_cell"] = int(cell_n.min())
            out.append(res)
            print(f"[ok] {dataset_dir} interaction {test_label} vs {ref_label} @ {tp:g} min ({norm}): "
                  f"{int((res['padj'] < padj_threshold).sum())} genes with padj<{padj_threshold} "
                  f"of {res['padj'].notna().sum()} tested")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_volcano(dataset_results, dataset_label, organism, padj_threshold, top_label_n, outpath):
    dataset_results = dataset_results.assign(arm_label=dataset_results["arm_label"].fillna("").astype(str))
    # one panel per arm and timepoint (arms pooled in one panel mixed genotypes)
    panels = sorted(dataset_results.groupby(["arm_label", "treated_timepoint_min"]).groups)
    fig, axes = plt.subplots(1, len(panels), figsize=(max(3.4 * len(panels), 3.8), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    color = organism_color(organism)
    for ax, (arm, tp) in zip(axes, panels):
        d = dataset_results[(dataset_results["arm_label"] == arm) & (dataset_results["treated_timepoint_min"] == tp)]
        volcano_panel(ax, d, color, padj_threshold, top_label_n, f"{arm + ', ' if arm else ''}{tp:g} min")
    axes[0].set_ylabel("-log10 adjusted p-value")
    fig.suptitle(wrap_title(f"{dataset_label} -- differential expression vs. baseline"), fontsize=9.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, outpath)
    plt.close(fig)


def plot_contrast_summary(summary_df, outpath):
    # primed Arabidopsis arm is a second shock after priming, not a heat-shock-versus-baseline contrast: table only
    summary_df = summary_df[summary_df["arm_label"].fillna("") != "primed"].copy()
    summary_df["label"] = summary_df.apply(
        lambda r: f"{dataset_style(r['dataset']).get('label', r['dataset'])}{' ' + r['arm_label'] if r.get('arm_label') else ''}\n{r['treated_timepoint_min']:g} min",
        axis=1,
    )
    summary_df = summary_df.sort_values(["organism", "dataset", "arm_label", "treated_timepoint_min"])
    x = np.arange(len(summary_df))
    fig, ax = plt.subplots(figsize=(max(6.5, 0.7 * len(summary_df) + 2), 4.5))
    colors = [organism_color(o) for o in summary_df["organism"]]
    ax.bar(x, summary_df["n_significant_up"], color=colors, alpha=0.9, label="up", edgecolor="white", linewidth=0.4)
    ax.bar(x, -summary_df["n_significant_down"], color=colors, alpha=0.55, label="down", edgecolor="white",
           linewidth=0.4, hatch="//")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["label"], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("Significant genes (padj < threshold)\nup (solid) / down (hatched)")
    ax.set_title("Genome-wide differentially expressed genes per contrast (DESeq2; spike-in size factors where a spike-in exists, pooled or per replicate by dataset)")
    fig.subplots_adjust(bottom=0.38)
    savefig(fig, outpath)
    plt.close(fig)


def write_summaries(full_table, padj_threshold, top_n, tabdir, figdir):
    """Top genes, per-contrast summary table and bar plot. One contrast = dataset x arm x timepoint
    (grouping without arm_label summed the arms of the mouse and Arabidopsis datasets)."""
    full_table = full_table.assign(arm_label=full_table["arm_label"].fillna("").astype(str))
    top_rows = []
    summary_rows = []
    for (ds, arm, tp), g in full_table.groupby(["dataset", "arm_label", "treated_timepoint_min"]):
        sig = g[g["padj"] < padj_threshold].copy()
        sig_up = sig[sig["log2FoldChange"] > 0].sort_values(
            ["padj", "log2FoldChange"], ascending=[True, False]).head(top_n)
        sig_down = sig[sig["log2FoldChange"] < 0].sort_values(
            ["padj", "log2FoldChange"], ascending=[True, True]).head(top_n)
        top_rows.append(pd.concat([sig_up, sig_down]))
        row0 = g.iloc[0]
        summary_rows.append({
            "dataset": ds, "arm_label": arm, "organism": row0["organism"],
            "baseline_condition": row0["baseline_condition"], "treated_condition": row0["treated_condition"],
            "treated_timepoint_min": tp,
            "n_genes_tested": int(g["padj"].notna().sum()),
            "n_significant_up": int((sig["log2FoldChange"] > 0).sum()),
            "n_significant_down": int((sig["log2FoldChange"] < 0).sum()),
            "n_baseline_reps": int(row0["n_baseline_reps"]), "n_treated_reps": int(row0["n_treated_reps"]),
        })

    top_table = pd.concat(top_rows, ignore_index=True) if top_rows else pd.DataFrame()
    top_table.to_csv(tabdir / "differential_expression_top_genes.tsv", sep="\t", index=False)
    print(f"Wrote {len(top_table)} rows to {tabdir / 'differential_expression_top_genes.tsv'}")

    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv(tabdir / "differential_expression_contrast_summary.tsv", sep="\t", index=False)
    plot_contrast_summary(summary_table, figdir / "deseq2_contrast_summary.png")
    print(f"Wrote {len(summary_table)} rows to {tabdir / 'differential_expression_contrast_summary.tsv'}")


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True, help="Path to TrackTx results/ directory (read-only)")
    ap.add_argument("--manifest-dir", default=None, help="Path to datasets_manifest.tsv (optional)")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"), help="Output directory")
    ap.add_argument("--dataset", action="append", default=None,
                     help="Repeatable dataset_dir name; omit to auto-discover and run all")
    ap.add_argument("--min-total-count", type=int, default=10)
    ap.add_argument("--min-total-cpm", type=float, default=1.0,
                     help="Depth-normalized companion to --min-total-count (summed CPM, each "
                          "sample's own total gene-body count as its library size) -- both "
                          "thresholds must pass. This cohort spans ~3 orders of magnitude in "
                          "sequencing depth, so a fixed raw-count floor alone is a much laxer "
                          "bar for a deep library than a shallow one.")
    ap.add_argument("--padj-threshold", type=float, default=0.05)
    ap.add_argument("--top-n", type=int, default=25, help="Rows kept per contrast in the top-genes table")
    ap.add_argument("--top-label-n", type=int, default=6, help="Genes labeled per volcano panel")
    args = ap.parse_args()

    apply_style()
    outdir = Path(args.outdir)
    figdir, tabdir = common.script_output_dirs(outdir, "differential_expression")

    manifest_df = common.load_datasets_manifest(args.manifest_dir) if args.manifest_dir else None

    if args.dataset:
        candidate_dirs = args.dataset
    else:
        candidate_dirs = common.discover_dataset_dirs(Path(args.results_dir))
        print(f"[info] auto-discovered {len(candidate_dirs)} full-report dataset(s): {candidate_dirs}")

    all_results = []
    multi_arm = {}
    for ds in candidate_dirs:
        organism = None
        if manifest_df is not None and ds in set(manifest_df.get("dataset_dir", [])):
            # .loc[dataset_dir] alone breaks (returns a DataFrame, not a row) once a
            # dataset has multiple manifest rows (multi-arm, e.g. mouse) -- mask + unique instead.
            org_vals = manifest_df.loc[manifest_df["dataset_dir"] == ds, "organism"].dropna().unique()
            organism = org_vals[0] if len(org_vals) else None
        if organism is None or pd.isna(organism):
            organism = common.infer_organism(ds)

        arms = baseline_treated_labels(manifest_df, ds)
        if len(arms) > 1:
            multi_arm[ds] = (organism, arms)
        for arm_label, baseline_cond, treated_cond in arms:
            tag = f"{ds} [{arm_label}]" if arm_label else ds
            print(f"\n=== {tag} ({organism}): {baseline_cond} vs {treated_cond} ===")
            try:
                results = run_dataset(ds, organism, baseline_cond, treated_cond, args.results_dir,
                                       args.min_total_count, args.min_total_cpm, args.padj_threshold)
            except FileNotFoundError as e:
                print(f"[skip] {tag}: {e}")
                continue
            except Exception as e:
                # A single dataset's data problem (e.g. a corrupted/empty gene catalog) must never take
                # down every other dataset's already-computed results -- report it loudly and move on.
                print(f"[ERROR] {tag}: unexpected failure ({type(e).__name__}: {e}) -- skipping this "
                      f"arm/dataset, continuing with the rest. Investigate before trusting any output for {tag}.")
                continue
            for r in results:
                r["arm_label"] = arm_label
            all_results.extend(results)

    if not all_results:
        print("\n[done] No dataset had a testable (>=2 replicates per group) contrast.")
        return

    full_table = pd.concat(all_results, ignore_index=True)
    full_table.to_csv(tabdir / "differential_expression_all_contrasts.tsv", sep="\t", index=False)
    print(f"\nWrote {len(full_table)} rows to {tabdir / 'differential_expression_all_contrasts.tsv'}")

    write_summaries(full_table, args.padj_threshold, args.top_n, tabdir, figdir)

    for ds, dataset_results in full_table.groupby("dataset"):
        organism = dataset_results["organism"].iloc[0]
        label = dataset_style(ds).get("label", ds)
        ds_figdir, _ = common.script_output_dirs(outdir, "differential_expression", ds)
        plot_volcano(
            dataset_results, label, organism, args.padj_threshold, args.top_label_n,
            ds_figdir / f"deseq2_volcano_{ds}.png",
        )

    inter_results = []
    for ds, (organism, arms) in multi_arm.items():
        try:
            inter_results.extend(run_interaction_dataset(
                ds, organism, arms, args.results_dir, args.min_total_count, args.min_total_cpm,
                args.padj_threshold))
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {ds}: interaction model failed ({type(e).__name__}: {e}) -- continuing.")
    if inter_results:
        inter_table = pd.concat(inter_results, ignore_index=True)
        inter_table.to_csv(tabdir / "differential_expression_interaction.tsv", sep="\t", index=False)
        print(f"Wrote {len(inter_table)} rows to {tabdir / 'differential_expression_interaction.tsv'}")

    print(f"\nDone. Figures in {figdir}, tables in {tabdir}")


if __name__ == "__main__":
    main()
