#!/usr/bin/env python3
"""
multimapper_recount.py -- Recount the chaperone groups that the MAPQ >= 10
filter loses (HSPA1A/HSPA1B, Hspa1a/b, HSPB1 ...) from the all-alignments BAMs
with fractional multimapper assignment.

Why
---
HSPA1A and HSPA1B are near-identical tandem paralogs; their reads multimap, the
pipeline's unique-read counts are 0 for them, so the HSP70 panel would be missing from the cross-species figures. The all-alignments
BAM (`<sample>_allMap.bam`, bowtie2 -k with NH tags) keeps every hit.

Method
------
For every gene of every chaperone group in chaperone_ortholog_manifest.tsv (for
the dataset's organism), count the 3' ends of reads inside the whole gene (not
the pipeline's body-only window): sense strand only, mate 1 only for paired-end
libraries, each alignment weighted 1 / NH (NH = number of reported alignments of
the read; 1 when the tag is missing). A group is the sum of its member genes, so
a read shared by two identical paralogs adds its full weight to the group and
the split between the paralogs is not interpreted. `nh1_count` (reads with NH == 1
only) is reported next to it as the unique-read view. Per contrast, counts are
divided by the size factors of differential_expression.py (spike-in via common.deseq2_spikein_size_factors;
median-of-ratios on the pipeline's per-replicate body counts when the dataset
has no usable spike-in) and
    log2FC = log2( mean_treated[(count + 0.5) / sf] / mean_baseline[...] ),
with each replicate pair's own log2FC kept for a concordance check. There is no
dispersion model and no p-value here: with n = 2 this is a fold change with its
two replicate estimates, not a test. Fold changes are comparable to those of
differential_expression.py for unique genes by construction.

Caveats: the all-alignments BAMs are not UMI-deduplicated
the way the pipeline's tracks are, so a count here is a read count, not a molecule
count, and duplicates can differ between samples; mate-1-only counting for
paired-end data is inferred from the forward-forward alignment described in the
methods and must be checked against a unique gene (compare nh1_count with the body_count of
differential_expression.py for DNAJB1 or HSPH1 before trusting a dataset). BAMs are indexed in a
scratch folder (symlink + `samtools index` via pysam) so the pipeline's results
folder is never written to.

Inputs
------
--results-dir, --manifest-dir (chaperone_ortholog_manifest.tsv, datasets_manifest.tsv),
--outdir, --dataset (repeatable; default: every thermal / chemical dataset in the
manifest except the hg19 rerun).

Outputs
-------
tables/cross_species/multimapper_recount/recount_per_sample.tsv
tables/cross_species/multimapper_recount/recount_group_induction.tsv
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common

try:
    import pysam
except ImportError:  # the script then exits cleanly
    pysam = None

_spec = importlib.util.spec_from_file_location("de01", Path(__file__).resolve().parents[1] / "2_expression" / "differential_expression.py")
de01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de01)

PSEUDO = 0.5


def count_gene_3prime(bam_path, genes):
    """Fractional (1/NH) and unique (NH == 1) sense 3' end counts per gene.
    genes: DataFrame with gene_name, chr, start, end (1-based, inclusive), strand.
    Needs an indexed BAM. Returns DataFrame gene_name, frac_count, nh1_count."""
    rows = []
    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        refs = set(bam.references)
        for g in genes.itertuples():
            frac = nh1 = 0.0
            if g.chr in refs:
                for r in bam.fetch(g.chr, max(g.start - 1, 0), g.end):
                    if r.is_unmapped or (r.is_paired and r.is_read2):
                        continue
                    strand = "-" if r.is_reverse else "+"
                    if strand != g.strand:
                        continue
                    pos = r.reference_start if r.is_reverse else r.reference_end - 1
                    if not (g.start - 1 <= pos <= g.end - 1):
                        continue
                    nh = r.get_tag("NH") if r.has_tag("NH") else 1
                    frac += 1.0 / nh
                    nh1 += nh == 1
            rows.append({"gene_name": g.gene_name, "frac_count": frac, "nh1_count": nh1})
    return pd.DataFrame(rows)


def group_log2fc(counts, sf, base_samples, treat_samples):
    """log2 fold change of one group's counts (Series sample -> count), normalised by sf,
    plus each replicate pair's own log2 fold change."""
    norm = (counts + PSEUDO) / sf
    return float(np.log2(norm[treat_samples].mean() / norm[base_samples].mean())), \
        [float(np.log2(norm[t] / norm[b])) for b, t in zip(base_samples, treat_samples)]


def indexed_bam(src, scratch):
    """Symlink the BAM into scratch and index it there (cached)."""
    scratch.mkdir(parents=True, exist_ok=True)
    link = scratch / Path(src).name
    if not link.exists():
        link.symlink_to(Path(src).resolve())
    bai = scratch / (link.name + ".bai")
    if not bai.exists() or bai.stat().st_mtime < Path(src).stat().st_mtime:  # stale index after a re-run
        pysam.index(str(link))
    return link


def median_of_ratios(wide):
    """DESeq2-style size factors from a samples x genes count matrix (genes positive in all samples)."""
    w = wide.loc[:, (wide > 0).all(axis=0)]
    logs = np.log(w)
    return pd.Series(np.exp((logs - logs.mean(axis=0)).median(axis=1)), index=wide.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dataset", action="append", default=None)
    args = ap.parse_args()
    if pysam is None:
        print("[skip] pysam is not installed")
        return

    _, tabdir = common.script_output_dirs(args.outdir, "multimapper_recount")
    scratch = Path(args.outdir) / "tmp" / "multimapper_recount"
    manifest = common.load_datasets_manifest(args.manifest_dir)
    groups = common.load_ortholog_manifest(args.manifest_dir)
    datasets = args.dataset or sorted(d for d in manifest.loc[manifest["stressor_type"].isin(["thermal", "chemical"]), "dataset_dir"].unique()
                                      if not d.endswith("_hg19"))
    per_sample, induction = [], []
    for ds in datasets:
        organism = manifest.loc[manifest.dataset_dir == ds, "organism"].iloc[0]
        org_groups = groups[groups["organism"] == organism]
        if org_groups.empty:
            continue
        try:
            gfile = next((Path(args.results_dir) / ds / "00_references").glob("*/*.genes.tsv"))
            meta = pd.read_csv(Path(args.results_dir) / ds / "08b_pol_metrics_per_replicate" /
                               "pol_gene_metrics_per_replicate.tsv", sep="\t")[["sample_id", "condition", "timepoint", "replicate"]].drop_duplicates()
            counts_df = common.load_replicate_counts(args.results_dir, ds)
        except (StopIteration, FileNotFoundError) as e:
            print(f"[skip] {ds}: missing reference or per-replicate tables ({e})")
            continue
        gtab = pd.read_csv(gfile, sep="\t")
        member = {sym: g["group"] for _, g in org_groups.iterrows() for sym in g["gene_symbols"]}
        genes = gtab[gtab["gene_name"].isin(member)].drop_duplicates("gene_name")
        genes = genes.assign(start=genes["start"].astype(int), end=genes["end"].astype(int))
        print(f"[info] {ds}: {len(genes)} chaperone genes of {len(member)} listed symbols found in the annotation")
        frames = []
        for r in meta.itertuples():
            bam = Path(args.results_dir) / ds / "02_alignments" / r.sample_id / f"{r.sample_id}_allMap.bam"
            if not bam.exists():
                print(f"[warn] {ds}: {bam.name} missing")
                continue
            c = count_gene_3prime(indexed_bam(bam, scratch / ds), genes)
            c = c.assign(dataset=ds, sample_id=r.sample_id, condition=r.condition, timepoint=r.timepoint,
                         replicate=r.replicate, group=c["gene_name"].map(member))
            frames.append(c)
            print(f"[info] {ds}: counted {r.sample_id}", flush=True)
        if not frames:
            continue
        cs = pd.concat(frames, ignore_index=True)
        per_sample.append(cs)
        rep = cs.groupby(["group", "gene_name", "condition", "timepoint", "replicate"], as_index=False)[["frac_count", "nh1_count"]].sum()
        for arm, base, trt in de01.baseline_treated_labels(manifest, ds):
            for tp in de01.enumerate_treated_timepoints(counts_df, trt):
                sel = rep[(rep["condition"] == base) | ((rep["condition"] == trt) & (rep["timepoint"] == tp))]
                labels = {}
                for (cond, t, rp) in sel[["condition", "timepoint", "replicate"]].drop_duplicates().itertuples(index=False):
                    labels[("baseline" if cond == base else "treated") + f"_rep{rp}"] = (cond, t, rp)
                b_s = sorted(k for k in labels if k.startswith("baseline"))
                t_s = sorted(k for k in labels if k.startswith("treated"))
                if not b_s or not t_s:
                    continue
                sf = common.deseq2_spikein_size_factors(args.results_dir, ds, labels)
                src = "spikein"
                if sf is None:
                    cond_mask = (counts_df["condition"] == base) | ((counts_df["condition"] == trt) & (counts_df["timepoint"] == tp))
                    wide = counts_df[cond_mask].pivot_table(index=["condition", "timepoint", "replicate"], columns="gene_id",
                                                            values="body_count", aggfunc="sum", fill_value=0)
                    sf0 = median_of_ratios(wide)
                    sf = pd.Series({k: sf0.loc[v] for k, v in labels.items()})
                    src = "median_of_ratios"
                pairs = min(len(b_s), len(t_s))
                for grp, gg in sel.groupby("group"):
                    fr = gg.groupby(["condition", "timepoint", "replicate"])[["frac_count", "nh1_count"]].sum()
                    out = {"dataset": ds, "arm_label": arm, "organism": organism, "group": grp,
                           "symbols_found": ";".join(sorted(gg["gene_name"].unique())), "treated_timepoint_min": tp,
                           "normalization": "allmap_fractional", "size_factor_source": src}
                    for col, key in (("frac_count", "log2FoldChange"), ("nh1_count", "log2FoldChange_nh1_only")):
                        series = pd.Series({k: fr[col].get(v, 0.0) for k, v in labels.items()})
                        lfc, per = group_log2fc(series, sf, b_s[:pairs], t_s[:pairs])
                        out[key] = lfc
                        if col == "frac_count":
                            out["replicate_log2fc"] = ";".join(f"{x:.2f}" for x in per)
                            out["mean_frac_count_baseline"] = float(series[b_s].mean())
                            out["mean_frac_count_treated"] = float(series[t_s].mean())
                    induction.append(out)
    if not per_sample:
        print("[done] nothing recounted")
        return
    common.atomic_write_csv(pd.concat(per_sample, ignore_index=True), tabdir / "recount_per_sample.tsv", sep="\t")
    ind = pd.DataFrame(induction)
    common.atomic_write_csv(ind, tabdir / "recount_group_induction.tsv", sep="\t")
    print(ind[["dataset", "arm_label", "group", "treated_timepoint_min", "log2FoldChange", "log2FoldChange_nh1_only"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
