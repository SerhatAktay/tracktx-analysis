#!/usr/bin/env python3
"""thermal_vs_chemical.py -- heat shock against the chemical HSF1 activator celastrol, in the same cell line.

Compares the DESeq2 results of human_K562_GSE89230_2017 (42 C, 30 min heat shock) with human_K562_GSE96869_celastrol (celastrol time
course): genes tested in both are joined by gene_id, log2FoldChange(heat) is plotted against log2FoldChange(celastrol), and the
Spearman correlation (rank based, robust to the different dynamic range of a chemical and a physical stressor) is reported. Genes
concordant between the stressors (same sign, both or either significant) and genes significant in one only or with opposite sign
are labelled.

Inputs: --deseq2-table, --thermal-dataset (default human_K562_GSE89230_2017), --celastrol-dataset (default human_K562_GSE96869_celastrol),
--celastrol-timepoint (treated_timepoint_min; default 160, the longest), --padj-threshold (default 0.05), --outdir
Outputs: figures/cross_species/thermal_vs_chemical/thermal_vs_celastrol_scatter.png,
  tables/cross_species/thermal_vs_chemical/thermal_vs_celastrol_joined.tsv (one row per gene tested in both, with both log2FC/padj and a concordance label)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, organism_color, wrap_title, savefig


def concordance_label(row, padj_threshold):
    heat_sig = row["padj_heat"] < padj_threshold
    celastrol_sig = row["padj_celastrol"] < padj_threshold
    same_sign = np.sign(row["log2FoldChange_heat"]) == np.sign(row["log2FoldChange_celastrol"])
    if heat_sig and celastrol_sig:
        return "concordant" if same_sign else "discordant (both significant, opposite sign)"
    if heat_sig and not celastrol_sig:
        return "heat-only"
    if celastrol_sig and not heat_sig:
        return "celastrol-only"
    return "neither significant"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deseq2-table", required=True)
    ap.add_argument("--thermal-dataset", default="human_K562_GSE89230_2017")
    ap.add_argument("--celastrol-dataset", default="human_K562_GSE96869_celastrol")
    ap.add_argument("--celastrol-timepoint", type=float, default=160.0)
    ap.add_argument("--padj-threshold", type=float, default=0.05)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    args = ap.parse_args()

    apply_style()
    figdir, tabdir = common.script_output_dirs(args.outdir, "thermal_vs_chemical")

    df = pd.read_csv(args.deseq2_table, sep="\t", low_memory=False)
    df["arm_label"] = df["arm_label"].fillna("")

    heat = df[(df["dataset"] == args.thermal_dataset) & (df["arm_label"] == "")]
    if heat.empty:
        print(f"[done] No DESeq2 rows for thermal dataset {args.thermal_dataset!r}.")
        return
    heat_tp = heat["treated_timepoint_min"].max()
    heat = heat[heat["treated_timepoint_min"] == heat_tp]

    celastrol = df[(df["dataset"] == args.celastrol_dataset) & (df["arm_label"] == "")]
    celastrol = celastrol[celastrol["treated_timepoint_min"] == args.celastrol_timepoint]
    if celastrol.empty:
        print(f"[done] No DESeq2 rows for {args.celastrol_dataset!r} @ {args.celastrol_timepoint} min.")
        return

    joined = heat[["gene_id", "gene_name", "log2FoldChange", "padj"]].merge(
        celastrol[["gene_id", "log2FoldChange", "padj"]],
        on="gene_id", suffixes=("_heat", "_celastrol"),
    ).dropna(subset=["padj_heat", "padj_celastrol"])
    if joined.empty:
        print("[done] No gene_id overlap between the two DESeq2 result tables.")
        return

    joined["concordance"] = joined.apply(concordance_label, axis=1, padj_threshold=args.padj_threshold)
    rho, pval = spearmanr(joined["log2FoldChange_heat"], joined["log2FoldChange_celastrol"])

    common.atomic_write_csv(joined, tabdir / "thermal_vs_celastrol_joined.tsv", sep="\t")
    print(f"[ok] {len(joined)} genes tested in both {args.thermal_dataset} @ {heat_tp:g} min and "
          f"{args.celastrol_dataset} @ {args.celastrol_timepoint:g} min")
    print(f"[info] Spearman rho={rho:.3f} (p={pval:.2e})")
    print(joined["concordance"].value_counts().to_string())

    color_map = {
        "concordant": organism_color("human"),
        "discordant (both significant, opposite sign)": "#D55E00",
        "heat-only": "#999999",
        "celastrol-only": "#56B4E9",
        "neither significant": "#DDDDDD",
    }
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, g in joined.groupby("concordance"):
        ax.scatter(g["log2FoldChange_heat"], g["log2FoldChange_celastrol"], s=8,
                   color=color_map.get(label, "#000000"),
                   alpha=0.35 if label == "neither significant" else 0.75,
                   label=f"{label} (n={len(g)})", linewidths=0)
    lim = max(joined["log2FoldChange_heat"].abs().max(), joined["log2FoldChange_celastrol"].abs().max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="black", linewidth=0.5, linestyle=":")
    ax.axhline(0, color="black", linewidth=0.4)
    ax.axvline(0, color="black", linewidth=0.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(f"log2FC, heat shock ({heat_tp:g} min)")
    ax.set_ylabel(f"log2FC, celastrol ({args.celastrol_timepoint:g} min)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.5)
    ax.set_title(f"Spearman rho={rho:.3f} (p={pval:.2e}, n={len(joined)})", fontsize=8.5)
    fig.suptitle(wrap_title("Thermal vs. chemical (celastrol) HSF1-activation signature, human K562"),
                 fontsize=10)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.85))
    savefig(fig, figdir / "thermal_vs_celastrol_scatter.png")
    plt.close(fig)
    print(f"[info] wrote thermal_vs_celastrol_scatter.png")


if __name__ == "__main__":
    main()
