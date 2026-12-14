#!/usr/bin/env python3
"""
ortholog_scatter.py -- Chaperone/HSP ortholog induction across species.

Purpose
-------
Reads chaperone_ortholog_
manifest.tsv (the curated cross-species ortholog groups) and
differential_expression.py's already-computed DESeq2 output, and plots
each group's fold-change under heat shock, per organism, on a shared
x-axis of HSP "family" (HSP70/HSP40/HSP90/Small HSP/HSP110) so the
cross-species comparison is direct: does every organism's Hsp70 go up,
does Hsp90 respond less than Hsp70, etc.

ORTHOLOGY CAVEAT: every group plotted is an ortholog by common descent (see common.load_ortholog_manifest); bacterial chaperones are
functional analogs, not orthologs, so E. coli does not appear.

NORMALIZATION CAVEAT: arabidopsis has no spike-in (GRO-seq, CPM-only --
see datasets_manifest.tsv), while every other organism here is siCPM-
corrected. Plain CPM can't detect the genome-wide-scale shifts siCPM can,
so arabidopsis fold-changes are not on the same quantitative footing as
the rest. Marked with a triangle marker (vs. circle) and a caption note
on the figure, and a `normalization` column in the output table, rather
than silently plotted as a same-footing point.

Family grouping: several manifest group names are organism-specific labels
for the same underlying HSP family (e.g. "Inducible HSP70 (plant)" and
"Inducible HSP70" are both the HSP70 family) or deliberately kept SEPARATE
sub-groups the manifest itself documents as non-summable (drosophila's
"Hsp70 cluster" and "Hsp68" are both HSP70-family but plotted as two
distinct points, matching the manifest's own notes on why they aren't
pooled). A group with "no animal ortholog" (HSFA2, HSP101 -- both plant-
specific, per the manifest's own notes) falls into "Other (organism-
specific)" since it has no shared family bucket to compare against.

Multi-gene groups (e.g. human's "HSPA1A;HSPA1B"): plotted log2FoldChange is
the mean across the group's member genes found in that dataset's DESeq2
results (each already a properly-modeled per-gene estimate); the marker is
filled if the group's best (minimum) padj among its members is significant,
open otherwise -- a disclosed, simple aggregation choice, not a re-fit.

Inputs
------
--deseq2-table   Path to differential_expression_all_contrasts.tsv.
--manifest-dir   Path to chaperone_ortholog_manifest.tsv.
--recount-table  multimapper_recount.py's recount_group_induction.tsv (default: under
                 --outdir if it exists). A group that differential_expression.py lost to the MAPQ filter (no member
                 found, or fewer members than the manifest lists, e.g. HSPA1A/HSPA1B, HSPB1)
                 takes its fold change from this recount (fractional multimapper assignment,
                 no p-value, drawn as a diamond); every other group stays on the DESeq2 table.
--outdir         Output directory.
--padj-threshold Significance cutoff for filled-vs-open marker (default 0.05).

Outputs
-------
figures/cross_species/ortholog_scatter/ortholog_induction_scatter.png
tables/cross_species/ortholog_scatter/ortholog_induction_summary.tsv -- one row per
  (dataset, group) plotted: family, group, organism, mean_log2fc, best_padj,
  n_genes_matched, gene_names_matched.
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
from style import apply_style, organism_color, organism_label, wrap_title, savefig

FAMILY_ORDER = ["HSP70", "HSP40", "HSP90", "Small HSP", "HSP110", "Other (organism-specific)"]


def family_of(group_name):
    g = group_name.lower()
    if "hsp70" in g or "hsp68" in g:
        return "HSP70"
    if "hsp40" in g or "dnajb" in g:
        return "HSP40"
    if "hsp90" in g:
        return "HSP90"
    if "small hsp" in g:
        return "Small HSP"
    if "hsp110" in g or "hsph1" in g:
        return "HSP110"
    return "Other (organism-specific)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deseq2-table", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--recount-table", default=None)
    ap.add_argument("--padj-threshold", type=float, default=0.05)
    args = ap.parse_args()

    apply_style()
    figdir, tabdir = common.script_output_dirs(args.outdir, "ortholog_scatter")

    deseq_df = pd.read_csv(args.deseq2_table, sep="\t", low_memory=False)
    deseq_df["arm_label"] = deseq_df["arm_label"].fillna("")
    ortho_df = common.load_ortholog_manifest(args.manifest_dir)
    rc_path = Path(args.recount_table) if args.recount_table else \
        Path(args.outdir) / "tables/cross_species/multimapper_recount/recount_group_induction.tsv"
    recount = pd.read_csv(rc_path, sep="\t") if rc_path.exists() else pd.DataFrame()
    if len(recount):
        recount["arm_label"] = recount["arm_label"].fillna("")
        print(f"[info] multimapper recount table: {rc_path}")

    rows = []
    for dataset_dir, arm_label, organism in CROSS_SPECIES_COHORT:
        sub = deseq_df[deseq_df["dataset"] == dataset_dir]
        sub = sub[sub["arm_label"] == (arm_label or "")]
        if sub.empty:
            print(f"[skip] {dataset_dir}: no DESeq2 rows")
            continue
        treated_tp = sub["treated_timepoint_min"].max()
        tp_sub = sub[sub["treated_timepoint_min"] == treated_tp]

        org_groups = ortho_df[ortho_df["organism"] == organism]
        for _, grow in org_groups.iterrows():
            matched = tp_sub[tp_sub["gene_name"].isin(grow["gene_symbols"])]
            rc = recount[(recount["dataset"] == dataset_dir) & (recount["arm_label"] == (arm_label or "")) &
                         (recount["group"] == grow["group"]) &
                         (recount["treated_timepoint_min"] == treated_tp)] if len(recount) else recount
            if len(rc) and len(matched) < len(grow["gene_symbols"]):
                rows.append({
                    "dataset_dir": dataset_dir, "arm_label": arm_label or "", "organism": organism,
                    "family": family_of(grow["group"]), "group": grow["group"],
                    "treated_timepoint_min": treated_tp,
                    "mean_log2fc": rc["log2FoldChange"].iloc[0], "best_padj": np.nan,
                    "n_genes_matched": len(matched), "gene_names_matched": rc["symbols_found"].iloc[0],
                    "normalization": "CPM" if organism == "arabidopsis" else "siCPM", "source": "multimapper_recount"})
                continue
            if matched.empty:
                print(f"[warn] {dataset_dir}/{organism}: no DESeq2 rows matched group "
                      f"{grow['group']!r} genes {grow['gene_symbols']}")
                continue
            rows.append({
                "dataset_dir": dataset_dir, "arm_label": arm_label or "", "organism": organism,
                "family": family_of(grow["group"]), "group": grow["group"],
                "treated_timepoint_min": treated_tp,
                "mean_log2fc": matched["log2FoldChange"].mean(),
                "best_padj": matched["padj"].min(),
                "n_genes_matched": len(matched),
                "gene_names_matched": ";".join(sorted(matched["gene_name"])),
                "normalization": "CPM" if organism == "arabidopsis" else "siCPM", "source": "01_deseq2",
            })

    if not rows:
        print("[done] No ortholog group matched any DESeq2 output.")
        return

    summary_df = pd.DataFrame(rows)
    common.atomic_write_csv(summary_df, tabdir / "ortholog_induction_summary.tsv", sep="\t")
    print(f"Wrote {len(summary_df)} rows to {tabdir / 'ortholog_induction_summary.tsv'}")

    families_present = [f for f in FAMILY_ORDER if f in set(summary_df["family"])]
    x_pos = {f: i for i, f in enumerate(families_present)}

    fig, ax = plt.subplots(figsize=(1.6 * len(families_present) + 2, 4.5))
    rng = np.random.default_rng(0)
    organisms_seen = []
    for (organism, dataset_dir, arm_label), g in summary_df.groupby(["organism", "dataset_dir", "arm_label"]):
        color = organism_color(organism)
        marker = "^" if organism == "arabidopsis" else "o"
        jitter = rng.uniform(-0.15, 0.15, size=len(g))
        xs = np.array([x_pos[f] for f in g["family"]]) + jitter
        is_rc = (g["source"] == "multimapper_recount").to_numpy()
        sig = (g["best_padj"] < args.padj_threshold) & ~is_rc
        ax.scatter(xs[sig.values], g.loc[sig, "mean_log2fc"], color=color, s=55, edgecolor="black",
                   linewidths=0.6, zorder=3, marker=marker)
        ax.scatter(xs[~sig.values & ~is_rc], g.loc[~sig & ~is_rc, "mean_log2fc"], facecolor="none", edgecolor=color,
                   s=55, linewidths=1.3, zorder=3, marker=marker)
        ax.scatter(xs[is_rc], g.loc[is_rc, "mean_log2fc"], color=color, s=50, edgecolor="black",
                   linewidths=0.8, zorder=4, marker="D")
        label = f"{organism_label(organism)}" + (f" [{arm_label}]" if arm_label else "")
        if label not in organisms_seen:
            ax.scatter([], [], color=color, s=55, edgecolor="black", linewidths=0.6, label=label, marker=marker)
            organisms_seen.append(label)

    ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_xticks(range(len(families_present)))
    ax.set_xticklabels(families_present, rotation=20, ha="right")
    ax.set_ylabel("log2 fold change (heat shock vs. baseline)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5,
              title="filled = padj<%.2g" % args.padj_threshold, title_fontsize=7.5)
    fig.suptitle(wrap_title("Chaperone/HSP ortholog induction across species"), fontsize=10)
    if "arabidopsis" in summary_df["organism"].values:
        fig.text(0.01, 0.01, "△ Arabidopsis: CPM-normalized (no spike-in) -- "
                 "not magnitude-matched to the spike-in-normalized organisms; compare direction, not scale.",
                 fontsize=6.5, ha="left", va="bottom", style="italic")
    if (summary_df["source"] == "multimapper_recount").any():
        note = ("\u25c6 HSP70 / HSPB1 groups: fold change from the multimapper-aware recount (fractional 1/NH assignment), "
                "no p-value; the unique-read counts of these tandem paralogs are 0.")
    else:
        note = ("Mammalian HSP70 (HSPA1A/B, Hspa1a/b) and HSPB1 are absent: near-identical tandem paralogs multimap "
                "and are dropped by the MAPQ >= 10 filter (see the multimapper-aware recount).")
    fig.text(0.01, 0.045, note, fontsize=6.5, ha="left", va="bottom", style="italic")
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    savefig(fig, figdir / "ortholog_induction_scatter.png")
    plt.close(fig)
    print(f"[info] wrote ortholog_induction_scatter.png ({len(families_present)} families, "
          f"{summary_df['organism'].nunique()} organisms)")


if __name__ == "__main__":
    main()
