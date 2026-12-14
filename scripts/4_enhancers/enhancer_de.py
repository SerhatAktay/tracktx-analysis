#!/usr/bin/env python3
"""
enhancer_de.py -- enhancer differential expression with replicates and a real test.

Comparing per-condition enhancer catalogs cannot test significance, and "gained >> lost" is confounded with calling sensitivity (a deeper library
calls more regions). This script quantifies one fixed region set in every replicate:

  1. Build one union region set: every enhancer region called in the baseline or the stressed catalog (eclusters_catalog.py output), overlapping
     intervals merged. Each union region is tagged baseline_only / stressed_only / both by the catalog(s) it overlaps.
  2. Count reads per union region in each replicate BAM (bedtools multicov; lane-split samples of one replicate are summed).
  3. DESeq2 baseline against treated with the same spike-in size factors as differential_expression.py (labelled median-of-ratios fallback for
     datasets without spike-in), Wald test and shrunk LFC. Calling depth does not matter: every replicate is quantified over the same regions.
  4. Cross-check: among stressed_only ("gained") and baseline_only ("lost") regions, the fraction significantly up or down. The treated/baseline
     depth ratio is reported so a depth-driven "gain" is visible.
  5. One enhancer-calling rule across species. The union region sets are not comparable between datasets (420,775 regions in human GSE89230
     against 39,570 in dog and 3,312 in fly): the calling threshold, genome size and depth differ. For each --regions-per-mb value k (default 5
     and 20) the union set is cut to the k x genome-size-in-Mb regions with the highest pooled count over all samples of the contrast (baseline
     and treated together, so the ranking cannot favour either direction), and the same DESeq2 test is rerun on that fixed-density set. Rule
     "all" is the full union set. Every rule is also run with DESeq2's median-of-ratios size factors when the primary ones come from a spike-in
     (norm_variant "median_of_ratios" against "primary"). enhancer_direction_stability.tsv says whether the direction class (gain: up:down >= 2,
     loss: <= 0.5, else mixed) is the same under every rule and normalization; only a stable direction is a result. Genome size is the sum of
     the @SQ lengths of the first replicate BAM.

Simplifications:
  * multicov counts alignments overlapping a region on EITHER strand and
    uses whole-read overlap, not the 3' end position. Fine for a
    bidirectional eRNA region-level count; not a nucleotide-resolution
    analysis.
  * Regions are not tested for overlap with annotated gene bodies here (the
    catalogs already exclude what eclusters_catalog.py excludes).

Inputs
------
--results-dir   TrackTx results/ (BAMs under 02_alignments/<sample>/<sample>.bam)
--manifest-dir  datasets_manifest.tsv (baseline/treated labels)
--catalog-dir   tables/ root with <ds>/eclusters_catalog/<ds>__{baseline,stressed}.tsv
--outdir, --dataset (repeatable, default: every dataset with both catalogs),
--min-count (default 10 total reads across samples), --padj-threshold,
--regions-per-mb (repeatable, default 5 20): fixed-density rules, see point 5.

Outputs
-------
tables/<ds>/enhancer_de/enhancer_de_replicate_<ds>.tsv
tables/cross_species/enhancer_de/enhancer_de_replicate_summary.tsv
tables/cross_species/enhancer_de/enhancer_direction_stability.tsv
figures/<ds>/enhancer_de/enhancer_de_replicate_volcano_<ds>.png
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, dataset_style, organism_color, savefig, volcano_panel, wrap_title

MIN_REPLICATES = 2


def union_regions(baseline_df, stressed_df):
    """Merge baseline+stressed intervals per chromosome; tag by origin."""
    b = baseline_df[["chrom", "start", "end"]].assign(src="baseline")
    s = stressed_df[["chrom", "start", "end"]].assign(src="stressed")
    allr = pd.concat([b, s], ignore_index=True).sort_values(["chrom", "start", "end"])
    rows = []
    for chrom, g in allr.groupby("chrom", sort=False):
        cur_s = cur_e = None
        srcs = set()
        for st, en, src in zip(g["start"], g["end"], g["src"]):
            if cur_s is None or st > cur_e:
                if cur_s is not None:
                    rows.append((chrom, cur_s, cur_e, srcs))
                cur_s, cur_e, srcs = st, en, {src}
            else:
                cur_e = max(cur_e, en)
                srcs.add(src)
        if cur_s is not None:
            rows.append((chrom, cur_s, cur_e, srcs))
    u = pd.DataFrame(rows, columns=["chrom", "start", "end", "srcs"])
    u["region_id"] = [f"u{i}" for i in range(len(u))]
    u["origin"] = u["srcs"].map(lambda s: "both" if len(s) == 2 else f"{next(iter(s))}_only")
    return u.drop(columns="srcs")


def multicov(bams, regions):
    for bam in bams:
        bai = Path(str(bam) + ".bai")
        # a re-run replaces the BAM but leaves the old index, which silently gives zero counts
        if not bai.exists() or bai.stat().st_mtime < Path(bam).stat().st_mtime:
            subprocess.run(["samtools", "index", str(bam)], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        bed = Path(tmp) / "regions.bed"
        regions[["chrom", "start", "end"]].to_csv(bed, sep="\t", header=False, index=False)
        out = subprocess.run(["bedtools", "multicov", "-bams", *map(str, bams), "-bed", str(bed)],
                             capture_output=True, text=True, check=True).stdout
    rows = [line.split("\t")[3:] for line in out.strip().splitlines()]
    return np.array(rows, dtype=int)


def genome_mb(bam):
    """Sum of the @SQ lengths of a BAM header, in Mb."""
    hdr = subprocess.run(["samtools", "view", "-H", str(bam)], capture_output=True, text=True, check=True).stdout
    return sum(int(f[3:]) for line in hdr.splitlines() if line.startswith("@SQ") for f in line.split("\t") if f.startswith("LN:")) / 1e6


def select_top_density(wide, mb, k):
    """Columns (regions) of the samples x regions count matrix with the k x mb highest pooled count."""
    n = max(int(round(k * mb)), 1)
    return wide.sum(axis=0).sort_values(ascending=False, kind="mergesort").index[:n]


def direction_class(n_up, n_down, ratio=2.0):
    """gain: up:down >= ratio; loss: down:up >= ratio; else mixed (None when nothing is significant)."""
    if n_up + n_down == 0:
        return "none"
    if n_up >= ratio * n_down:
        return "gain"
    if n_down >= ratio * n_up:
        return "loss"
    return "mixed"


def run_dataset(ds, organism, base_cond, treat_cond, results_dir, catalog_dir, min_count, alpha, regions_per_mb=()):
    cdir = Path(catalog_dir) / ds / "eclusters_catalog"
    b_path, s_path = cdir / f"{ds}__baseline.tsv", cdir / f"{ds}__stressed.tsv"
    if not (b_path.exists() and s_path.exists()):
        print(f"[skip] {ds}: missing baseline/stressed catalog")
        return None
    union = union_regions(pd.read_csv(b_path, sep="\t", dtype={"chrom": str}),
                          pd.read_csv(s_path, sep="\t", dtype={"chrom": str}))
    meta = pd.read_csv(Path(results_dir) / ds / "08b_pol_metrics_per_replicate" / "pol_gene_metrics_per_replicate.tsv",
                       sep="\t", usecols=["sample_id", "condition", "timepoint", "replicate"]).drop_duplicates()
    out = []
    for tp in sorted(meta.loc[meta["condition"] == treat_cond, "timepoint"].unique()):
        sel = meta[(meta["condition"] == base_cond) | ((meta["condition"] == treat_cond) & (meta["timepoint"] == tp))].copy()
        sel["group"] = np.where(sel["condition"] == base_cond, "baseline", "treated")
        sel["sample"] = sel["group"] + "_rep" + sel["replicate"].astype(str)
        if sel.groupby("group")["sample"].nunique().min() < MIN_REPLICATES:
            print(f"[warn] {ds} @ {tp}: <{MIN_REPLICATES} replicates in a group -- skipped")
            continue
        bams = [Path(results_dir) / ds / "02_alignments" / sid / f"{sid}.bam" for sid in sel["sample_id"]]
        missing = [str(b) for b in bams if not b.exists()]
        if missing:
            print(f"[warn] {ds} @ {tp}: missing BAM(s) {missing[:2]}... -- skipped")
            continue
        raw = multicov(bams, union)                                   # regions x BAMs
        cnt = pd.DataFrame(raw.T, index=sel["sample_id"].to_numpy(), columns=union["region_id"])
        wide = cnt.groupby(sel.set_index("sample_id")["sample"]).sum()   # sum lane-split BAMs per replicate
        keep = wide.columns[wide.sum(axis=0) >= min_count]
        wide = wide[keep]
        md = sel.drop_duplicates("sample").set_index("sample").loc[wide.index]
        smap = {s: (r["condition"], r["timepoint"], r["replicate"]) for s, r in md.iterrows()}
        sf = common.deseq2_spikein_size_factors(results_dir, ds, smap)
        mb = genome_mb(bams[0]) if regions_per_mb else None
        libsize = wide.sum(axis=1)
        depth_ratio = float(libsize[md["group"] == "treated"].mean() / libsize[md["group"] == "baseline"].mean())
        rules = [("all", wide.columns)] + [(f"top{k:g}_per_mb", select_top_density(wide, mb, k)) for k in regions_per_mb]
        variants = [("primary", sf)] + ([("median_of_ratios", None)] if sf is not None else [])
        for rule, cols in rules:
            for variant, factors in variants:
                res, norm = common.fit_deseq2(wide[cols], md[["group"]], design="~group", contrast=["group", "treated", "baseline"],
                                              alpha=alpha, size_factors=factors, ref_levels={"group": "baseline"},
                                              shrink_coeff="group[T.treated]")
                res = res.reset_index().rename(columns={"index": "region_id"}).merge(union, on="region_id")
                res["gene_name"] = res["region_id"]                  # volcano_panel labels by gene_name
                res["dataset"], res["organism"], res["treated_timepoint_min"] = ds, organism, tp
                res["normalization"], res["rule"], res["norm_variant"] = norm, rule, variant
                res["n_baseline_reps"] = int((md["group"] == "baseline").sum())
                res["n_treated_reps"] = int((md["group"] == "treated").sum())
                res["depth_ratio_treated_over_baseline"] = depth_ratio
                out.append(res)
                sig = res["padj"] < alpha
                print(f"[ok] {ds} @ {tp:g} min, rule {rule}, {variant} ({norm}): {res['padj'].notna().sum()}/{len(cols)} regions tested, "
                      f"{int((sig & (res['log2FoldChange'] > 0)).sum())} up / {int((sig & (res['log2FoldChange'] < 0)).sum())} down")
    return pd.concat(out, ignore_index=True) if out else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--catalog-dir", required=True)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--padj-threshold", type=float, default=0.05)
    ap.add_argument("--regions-per-mb", type=float, action="append", default=None)
    args = ap.parse_args()
    rules_k = args.regions_per_mb if args.regions_per_mb is not None else [5.0, 20.0]

    apply_style()
    manifest = common.load_datasets_manifest(args.manifest_dir)
    if args.dataset:
        datasets = args.dataset
    else:
        cd = Path(args.catalog_dir)
        datasets = sorted({re.sub(r"__baseline\.tsv$", "", p.name) for p in cd.glob("*/eclusters_catalog/*__baseline.tsv")
                           if (p.parent / p.name.replace("__baseline", "__stressed")).exists()})
        print(f"[info] auto-discovered {len(datasets)} dataset(s): {datasets}")

    summary = []
    for ds in datasets:
        rows = manifest[manifest["dataset_dir"] == ds]
        if rows.empty:
            print(f"[skip] {ds}: no manifest row")
            continue
        # enhancer catalogs are per dataset (WT arm for genotype datasets): use the first arm row
        r = rows.iloc[0]
        try:
            res = run_dataset(ds, r["organism"], str(r["baseline_condition"]), str(r["treated_condition"]),
                              args.results_dir, args.catalog_dir, args.min_count, args.padj_threshold, rules_k)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] {ds}: {type(e).__name__}: {e} -- continuing")
            continue
        if res is None:
            continue
        figdir, tabdir = common.script_output_dirs(args.outdir, "enhancer_de", ds)
        res.to_csv(tabdir / f"enhancer_de_replicate_{ds}.tsv", sep="\t", index=False)
        main_res = res[(res["rule"] == "all") & (res["norm_variant"] == "primary")]
        tps = sorted(main_res["treated_timepoint_min"].unique())
        fig, axes = plt.subplots(1, len(tps), figsize=(max(3.4 * len(tps), 3.8), 3.6), sharey=True, squeeze=False)
        for ax, tp in zip(axes[0], tps):
            volcano_panel(ax, main_res[main_res["treated_timepoint_min"] == tp], organism_color(r["organism"]),
                          args.padj_threshold, 0, tp)
        axes[0][0].set_ylabel("-log10 adjusted p-value")
        fig.suptitle(wrap_title(f"{dataset_style(ds)['label']} -- enhancer regions, per-replicate DESeq2 over the union region set"), fontsize=9.5)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        savefig(fig, figdir / f"enhancer_de_replicate_volcano_{ds}.png")
        plt.close(fig)
        for (tp, rule, variant), g in res.groupby(["treated_timepoint_min", "rule", "norm_variant"]):
            sig = g["padj"] < args.padj_threshold
            row = {"dataset": ds, "organism": r["organism"], "treated_timepoint_min": tp, "rule": rule, "norm_variant": variant,
                   "n_union_regions": len(g), "n_tested": int(g["padj"].notna().sum()),
                   "n_sig_up": int((sig & (g["log2FoldChange"] > 0)).sum()),
                   "n_sig_down": int((sig & (g["log2FoldChange"] < 0)).sum()),
                   "median_log2fc": float(g["log2FoldChange"].median()),
                   "depth_ratio_treated_over_baseline": g["depth_ratio_treated_over_baseline"].iloc[0],
                   "normalization": g["normalization"].iloc[0]}
            for origin in ("stressed_only", "baseline_only", "both"):
                o = g[g["origin"] == origin]
                row[f"{origin}_n"] = len(o)
                row[f"{origin}_frac_sig_up"] = float(((o["padj"] < args.padj_threshold) & (o["log2FoldChange"] > 0)).mean()) if len(o) else np.nan
                row[f"{origin}_frac_sig_down"] = float(((o["padj"] < args.padj_threshold) & (o["log2FoldChange"] < 0)).mean()) if len(o) else np.nan
            row["direction_class"] = direction_class(row["n_sig_up"], row["n_sig_down"])
            summary.append(row)

    if summary:
        _, tabdir = common.script_output_dirs(args.outdir, "enhancer_de")
        sm = pd.DataFrame(summary)
        common.atomic_write_csv(sm, tabdir / "enhancer_de_replicate_summary.tsv", sep="\t")
        print(f"Wrote {len(sm)} rows to {tabdir / 'enhancer_de_replicate_summary.tsv'}")
        stab = sm.groupby(["dataset", "organism", "treated_timepoint_min"]).agg(
            n_rule_norm_combinations=("rule", "size"), classes=("direction_class", lambda x: ";".join(sorted(set(x)))),
            direction_stable=("direction_class", lambda x: x.nunique() == 1 and x.iloc[0] != "none")).reset_index()
        common.atomic_write_csv(stab, tabdir / "enhancer_direction_stability.tsv", sep="\t")
        print(stab.to_string(index=False))
    else:
        print("[done] nothing testable")


if __name__ == "__main__":
    main()
