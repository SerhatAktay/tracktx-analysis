"""
eclusters_common.py -- Shared helpers for the eCluster (enhancer-cluster)
analysis scripts (eclusters_catalog.py, enhancer_de.py).

Purpose
-------
The enhancer catalog behind the enhancer analyses. The cluster rule itself is in
eclusters_published.py (the published eClusterer procedure).

The catalog starts from: TrackTx's own "Enhancers"
functional-region calls (07_functional_regions/<sample>/functional_regions.
bed, itemRgb 115,212,122 -- divergent-transcription regions not overlapping
a promoter), with signal independently re-quantified from the raw
(unnormalized) 3' bigWig tracks, because functional_regions.bed's own
score/name columns do not carry usable per-region signal (the "name"
column is not proportional to the category signal total in
functional_regions_summary.tsv, and "score" is always 0).

Inputs
------
- results_dir : TrackTx results/ directory (read-only source of truth).
- dataset_dir : one results/<dataset_dir> folder name.
- condition / timepoint : as recorded in datasets_manifest.tsv
  (baseline_condition/treated_condition, usable_timepoints).

Outputs
-------
None directly -- provides functions imported by the numbered scripts.

Notes
-----
No hardcoded local paths, no organism-specific branches: which sample(s)
make up a given condition is resolved generically from each dataset's own
11_reports/cohort/global_summary.tsv (condition/timepoint columns), the
this is what lets a
condition with only discordant per-replicate tracks (no merged track,
e.g. dog heat_shock@30, drosophila heat_shock@20) be handled the same way
as a condition with one merged track, rather than assuming one sample per
condition.

Replicate-union policy: when a condition has 2+ contributing sample_ids and
no merged track exists (i.e. TrackTx's own replicate-concordance check
failed to merge them), the
enhancer catalog for that condition is the UNION of both replicates' own
divergent-transcription/enhancer calls (interval-merged), with signal
RE-QUANTIFIED from each replicate's own raw 3' bigWig at the union
region's true coordinates and summed after per-replicate siCPM
correction -- not an intersection and not a single representative
replicate. This keeps every candidate region either replicate found,
at the cost of extra bigWig re-extraction.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import common

ENHANCER_ITEMRGB = "115,212,122"

# ---------------------------------------------------------------------------
# Chromosome/contig exclusion
# ---------------------------------------------------------------------------

_EXCLUDE_CHROM_PATTERNS = re.compile(
    r"(^chrm$|^chrmt$|^mt$|^m$|^pt$|^chrpt$|chloroplast|plastid|mito"
    r"|_random$|_alt$|^un|scaffold|contig|^chrun)",
    re.IGNORECASE,
)


def is_excluded_chrom(chrom):
    """True for mitochondrial/plastid/scaffold/unplaced contigs that should
    never contribute to enhancer stitching or cluster calling -- a generic
    name-pattern heuristic (organism-agnostic), not a per-organism list.
    Organelle contigs carry extreme, artifactual copy-number-driven signal
    that has no bearing on nuclear enhancer biology, so they are excluded
    outright rather than left to dominate a cluster's ranking.
    """
    return bool(_EXCLUDE_CHROM_PATTERNS.search(str(chrom).strip()))


# ---------------------------------------------------------------------------
# Resolving which sample(s) make up one condition
# ---------------------------------------------------------------------------

def resolve_condition_samples(results_dir, dataset_dir, condition, timepoint, tol=1e-6):
    """Return the list of sample_id values in this dataset's own
    11_reports/cohort/global_summary.tsv matching (condition, timepoint).

    Generic by construction: returns 1 sample_id for a normal
    condition-merged track, 2+ for a condition TrackTx could not merge
    (failed replicate concordance), with no organism- or
    dataset-specific branching.
    """
    summary_df = common.load_global_summary(results_dir, dataset_dir)
    cond_norm = str(condition).strip().lower()
    summary_df["_condition_norm"] = summary_df["condition"].astype(str).str.strip().str.lower()
    match = summary_df[
        (summary_df["_condition_norm"] == cond_norm)
        & (np.isclose(summary_df["timepoint"].astype(float), float(timepoint), atol=tol))
    ]
    if match.empty:
        raise ValueError(
            f"resolve_condition_samples: no sample_id in {dataset_dir}'s "
            f"global_summary.tsv matches condition={condition!r}, "
            f"timepoint={timepoint!r}"
        )
    return sorted(match["sample_id"].tolist())


# ---------------------------------------------------------------------------
# Loading raw enhancer intervals from functional_regions.bed
# ---------------------------------------------------------------------------

def load_raw_enhancer_intervals(results_dir, dataset_dir, sample_id):
    """Return a DataFrame (chrom, start, end) of this sample's own
    itemRgb==115,212,122 ("Enhancers") entries from
    07_functional_regions/<sample_id>/functional_regions.bed, after
    excluded-contig filtering. No signal/name columns are trusted from
    this file (see module docstring) -- coordinates only.
    """
    path = (
        Path(results_dir) / dataset_dir / "07_functional_regions" / sample_id
        / "functional_regions.bed"
    )
    if not path.exists():
        raise FileNotFoundError(f"Expected functional_regions.bed not found: {path}")
    df = pd.read_csv(
        path, sep="\t", header=None, skiprows=1,
        names=["chrom", "start", "end", "name", "score", "strand",
               "thickStart", "thickEnd", "itemRgb"],
        dtype={"chrom": str, "name": str},
    )
    df = df[df["itemRgb"] == ENHANCER_ITEMRGB][["chrom", "start", "end"]].copy()
    df = df[~df["chrom"].apply(is_excluded_chrom)]
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    return df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)


def merge_intervals(df):
    """Collapse overlapping/touching (chrom, start, end) intervals into
    non-overlapping merged intervals (bedtools-merge equivalent, pure
    Python -- no bedtools dependency). Input need not be pre-sorted.
    """
    if df.empty:
        return df.copy()
    out_rows = []
    for chrom, sub in df.sort_values(["chrom", "start", "end"]).groupby("chrom", sort=False):
        cur_start, cur_end = None, None
        for start, end in sub[["start", "end"]].itertuples(index=False):
            if cur_start is None:
                cur_start, cur_end = start, end
            elif start <= cur_end:
                cur_end = max(cur_end, end)
            else:
                out_rows.append((chrom, cur_start, cur_end))
                cur_start, cur_end = start, end
        out_rows.append((chrom, cur_start, cur_end))
    return pd.DataFrame(out_rows, columns=["chrom", "start", "end"])


def region_supported_by_replicate(union_df, replicate_intervals_df):
    """Boolean array (len == len(union_df)), True where a union-catalog
    region overlaps at least one of ONE replicate's own raw intervals.

    Building block for a union-vs-intersection sensitivity check: when a
    condition's replicates disagree badly enough to fail concordance QC
    (e.g. dog heat_shock@30, drosophila heat_shock@20 -- see
    eclusters_catalog.py's module docstring), the enhancer catalog
    for that condition is the UNION of every replicate's own calls. To
    check whether conclusions built on that union catalog are sensitive to
    this choice, call this function once per replicate against the same
    union_df, then AND the results together to get the subset that would
    also survive an intersection (every-replicate-agrees) requirement,
    without recomputing the catalog.

    union_df must already be merge_intervals()-sorted/non-overlapping per
    chromosome (true of anything merge_intervals() returns, e.g. the union
    catalog itself) -- this is what lets the per-chromosome sweep below run
    in O(n+m) instead of O(n*m).
    """
    rep_merged = merge_intervals(replicate_intervals_df[["chrom", "start", "end"]])
    flags = np.zeros(len(union_df), dtype=bool)
    for chrom, u_sub in union_df.groupby("chrom", sort=False):
        r_sub = rep_merged[rep_merged["chrom"] == chrom]
        if r_sub.empty:
            continue
        u_idx = u_sub.index.to_numpy()
        u_starts = u_sub["start"].to_numpy()
        u_ends = u_sub["end"].to_numpy()
        iv_starts = r_sub["start"].to_numpy()
        iv_ends = r_sub["end"].to_numpy()
        i = j = 0
        n, m = len(u_starts), len(iv_starts)
        while i < n and j < m:
            if iv_ends[j] <= u_starts[i]:
                j += 1
            elif u_ends[i] <= iv_starts[j]:
                i += 1
            else:
                flags[u_idx[i]] = True
                i += 1
    return flags


# ---------------------------------------------------------------------------
# Normalization: siCPM when a real spike-in exists, plain CPM otherwise
# ---------------------------------------------------------------------------

def get_normalization_factors(counts_df, baseline_condition, spikein_genome):
    """Return (factors: dict sample_id -> float, method: "sicpm" or "cpm").

    Several datasets in this cohort have no spike-in genome by original
    study design (datasets_manifest.tsv spikein_genome == "none", e.g.
    arabidopsis_GSE128698 -- Liu et al. 2021 GRO-seq, no spike-in used).
    common.compute_sicpm_factors() raises for those (correctly -- there is
    no valid siCPM to recover), so this wrapper falls back to plain
    library CPM (1e6 / main_reads) instead, and reports which method was
    used so downstream tables/figures can flag magnitude comparisons
    across such datasets as CPM-only, not on the same quantitative
    footing as siCPM-corrected ones (same convention already used
    elsewhere in this project's cross-species scripts for datasets
    without a spike-in).
    """
    if str(spikein_genome).strip().lower() not in ("none", "nan", ""):
        return common.compute_sicpm_factors(counts_df, baseline_condition), "sicpm"
    factors = {
        row["sample"]: (1_000_000.0 / row["main_reads"]) if row["main_reads"] else 0.0
        for _, row in counts_df.iterrows()
    }
    return factors, "cpm"


# ---------------------------------------------------------------------------
# Raw signal re-quantification from bigWig tracks
# ---------------------------------------------------------------------------

def _bigwig_path(results_dir, dataset_dir, sample_id, strand):
    suffix = "pos" if strand == "+" else "neg"
    return (
        Path(results_dir) / dataset_dir / "03_genome_tracks" / sample_id / "3p"
        / f"{sample_id}.3p.{suffix}.bw"
    )


def region_sums_from_bigwig(bw_path, regions_df):
    """Sum of raw (unnormalized) 3' signal in each (chrom, start, end)
    region, from one strand's bigWig track. Returns a float array aligned
    to regions_df's row order. Minus-strand tracks are conventionally
    signed negative for genome-browser display -- absolute value is taken
    so pos/neg contributions can be summed directly.

    Implementation: one sorted two-pointer sweep of bw.intervals(chrom) against the query regions
    (non-overlapping, sorted by start within a chromosome), O(intervals + regions) per chromosome.
    A per-region bw.stats() call is both slow and, without exact=True, inexact for larger regions
    (it uses the bigWig's zoom-level summaries).
    """
    import pyBigWig  # imported lazily -- only needed by this function

    bw = pyBigWig.open(str(bw_path))
    try:
        chrom_lengths = bw.chroms()
        out = np.zeros(len(regions_df), dtype=float)
        missing_chroms = set()

        for chrom, group in regions_df.groupby("chrom", sort=False):
            if chrom not in chrom_lengths:
                missing_chroms.add(chrom)
                continue
            idx = group.index.to_numpy()
            starts = group["start"].to_numpy()
            ends = np.minimum(group["end"].to_numpy(), chrom_lengths[chrom])
            order = np.argsort(starts)
            idx, starts, ends = idx[order], starts[order], ends[order]

            intervals = bw.intervals(chrom, 0, chrom_lengths[chrom]) or []
            n_iv = len(intervals)
            k = 0
            for qi in range(len(starts)):
                qs, qe = int(starts[qi]), int(ends[qi])
                if qe <= qs:
                    continue
                while k < n_iv and intervals[k][1] <= qs:
                    k += 1
                kk = k
                total = 0.0
                while kk < n_iv and intervals[kk][0] < qe:
                    total += abs(intervals[kk][2])
                    kk += 1
                out[idx[qi]] = total

        if missing_chroms:
            warnings.warn(
                f"region_sums_from_bigwig: {len(missing_chroms)} chrom name(s) "
                f"in the region table were not found in {bw_path.name} "
                f"(e.g. {sorted(missing_chroms)[:3]}) -- signal set to 0 for "
                f"those regions."
            )
        return out
    finally:
        bw.close()


def quantify_regions_for_sample(results_dir, dataset_dir, sample_id, regions_df):
    """Return (raw_pos, raw_neg) arrays: this ONE sample's own raw 3'
    signal in each region, strand-separated (needed both for the combined
    "activity" signal used everywhere, and for the Himanen method's
    per-strand eRNA_limit filter, which requires both strands to pass
    independently).
    """
    pos_bw = _bigwig_path(results_dir, dataset_dir, sample_id, "+")
    neg_bw = _bigwig_path(results_dir, dataset_dir, sample_id, "-")
    raw_pos = region_sums_from_bigwig(pos_bw, regions_df)
    raw_neg = region_sums_from_bigwig(neg_bw, regions_df)
    return raw_pos, raw_neg
