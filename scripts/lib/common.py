"""
common.py -- shared data-loading helpers of the analysis scripts.

Reads TrackTx pipeline output (`results/<dataset>/...`, never written to) and the manifests in `config/`
(datasets_manifest.tsv, chaperone_ortholog_manifest.tsv), recomputes spike-in normalization factors from
the read counts, runs the shared DESeq2 wrapper, and defines the response rule and the cohort.
Every path is passed in by the calling script (`--results-dir`, `--manifest-dir`).
"""

import json
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

# Response classes: the rule of Himanen et al. 2025 (Cell Rep), shared with scripts/lib/ana.py.
# induced = DESeq2 p < RESP_P_SIG and fold change > RESP_FC_UP; repressed = p < RESP_P_SIG and fold change < RESP_FC_DOWN
# (unadjusted p, as in the paper); unchanged = p > RESP_P_UNCH and RESP_FC_DOWN < fold change < RESP_FC_UP (ours; the paper has none).
RESP_P_SIG, RESP_P_UNCH, RESP_FC_UP, RESP_FC_DOWN = 0.05, 0.5, 1.25, 0.8


def response_class(pvalue, lfc):
    """numpy array of "induced" / "repressed" / "unchanged" / "excluded" for DESeq2 p-values and log2 fold changes."""
    p, l = np.asarray(pvalue, dtype=float), np.asarray(lfc, dtype=float)
    lo, hi = np.log2(RESP_FC_DOWN), np.log2(RESP_FC_UP)
    cls = np.full(p.shape, "excluded", dtype=object)
    cls[(p > RESP_P_UNCH) & (l > lo) & (l < hi)] = "unchanged"
    cls[(p < RESP_P_SIG) & (l > hi)] = "induced"
    cls[(p < RESP_P_SIG) & (l < lo)] = "repressed"
    return cls

def response_counts(df):
    """(n induced, n repressed) in a DESeq2 result table under the response rule (needs pvalue and log2FoldChange)."""
    cls = response_class(df["pvalue"], df["log2FoldChange"])
    return int((cls == "induced").sum()), int((cls == "repressed").sum())


def response_sig(df):
    """Boolean Series, True where the gene is induced or repressed under the response rule."""
    return pd.Series(np.isin(response_class(df["pvalue"], df["log2FoldChange"]), ["induced", "repressed"]), index=df.index)


# Heat-shock cross-species cohort: the dataset, arm and organism set of the cross-species analyses. Excludes the celastrol dataset (a
# chemical stressor, its own comparison: thermal_vs_chemical.py), cassava, maize and rice (no contrast), and mouse's HSF1KO and HSF2KO arms
# (WT is the mouse representative). Shared by the scripts so they agree on which dataset and arm counts as "the cross-species cohort".
# Each entry: (dataset_dir, arm_label or None, organism_key).
_COHORT_ORGANISM_ORDER = ["arabidopsis", "drosophila", "dog", "mouse", "human"]


def _cohort_from_manifest():
    """The heat-shock cohort, read from datasets_manifest.tsv instead of
    being typed here a second time: rows with include_in_cross_species == yes
    and stressor_type == thermal (chemical stressors such as celastrol are their
    own comparison axis and are analysed separately). A multi-arm dataset
    (mouse KO study) contributes only its reference arm, WT; the KO arms enter
    through the genotype-by-treatment interaction test of differential_expression.py. Ordered by organism
    (plants, insect, dog, mouse, human) and by manifest order within an
    organism, which is the order the figures use."""
    df = pd.read_csv(Path(__file__).resolve().parents[2] / "config" / "datasets_manifest.tsv", sep="\t", dtype=str).fillna("")
    keep = df[(df["include_in_cross_species"] == "yes") & (df["stressor_type"] == "thermal")]
    rows = [(r.dataset_dir, r.arm_label or None, r.organism) for r in keep.itertuples()
            if r.arm_label in ("", "WT")]
    rank = {o: i for i, o in enumerate(_COHORT_ORGANISM_ORDER)}
    return sorted(rows, key=lambda t: rank.get(t[2], len(rank)))


CROSS_SPECIES_COHORT = _cohort_from_manifest()

# Test hook: TRACKTX_COHORT_OVERRIDE='[["ds","arm-or-null","organism"], ...]' replaces the cohort
# (tests/test_synthetic.py runs the real scripts against a synthetic results tree this way).
if os.environ.get("TRACKTX_COHORT_OVERRIDE"):
    CROSS_SPECIES_COHORT = [tuple(x) for x in json.loads(os.environ["TRACKTX_COHORT_OVERRIDE"])]

# eCluster/enhancer-catalog-ready cohort (eclusters_catalog.py, eclusters_published.py): the cohort
# above. A dataset that cannot supply a trustworthy enhancer catalog is left out of the cohort by
# its include_in_cross_species flag in the manifest, not by a list here.
ECLUSTER_READY_DATASETS = list(dict.fromkeys(d for d, _, _ in CROSS_SPECIES_COHORT))


def _cohort_datasets(spikein):
    """Cohort datasets (manifest order) whose spike-in genome is set (spikein=True) or none (False)."""
    df = pd.read_csv(Path(__file__).resolve().parents[2] / "config" / "datasets_manifest.tsv", sep="\t", dtype=str).fillna("")
    has = ~df["spikein_genome"].isin(["", "none"])
    keep = df[(df["include_in_cross_species"] == "yes") & (has == spikein)]
    return list(dict.fromkeys(keep["dataset_dir"]))


SPIKEIN_DATASETS = _cohort_datasets(True)      # included datasets with a spike-in genome
NO_SPIKEIN_DATASETS = _cohort_datasets(False)  # included datasets without one (gene-end scaling applies)


# Left out of every analysis: the K562 time course (GSE154746) and the E. coli PRO-seq (PRJNA800038; its PRO-seq
# replicates are uncorrelated and its heat-shock genes do not respond, although the same study's RNA-seq shows a
# strong response). Neither has a manifest row; this set also hides their results/ folders from the scripts that
# scan results/ directly.
EXCLUDED_DATASETS = {"human_K562_GSE154746", "ecoli_PRJNA800038"}


def discover_dataset_dirs(results_dir):
    """Return a sorted list of subdirectory names under results_dir that
    look like real TrackTx dataset output (i.e. have a
    11_reports/cohort/global_summary.tsv), without requiring any manifest
    entry. Use this to auto-discover what's actually finished in results/
    right now, independent of whether datasets_manifest.tsv has been
    updated to match -- results/ is expected to keep changing as more
    datasets are processed.
    """
    results_dir = Path(results_dir)
    found = []
    for child in sorted(results_dir.iterdir()):
        if not child.is_dir() or child.name in EXCLUDED_DATASETS:
            continue
        if (child / "11_reports" / "cohort" / "global_summary.tsv").exists():
            found.append(child.name)
    return found


def is_fresh(output, *inputs):
    """True when `output` exists and no input is newer. An input is a file or a folder (every file below it counts, macOS ._ files do not).
    A missing input raises. Every reuse of an intermediate goes through this test, so a re-run of TrackTx invalidates what was built from it.
    A change of code or of parameters is not seen: delete the output folder after such a change."""
    output = Path(output)
    if not output.exists():
        return False
    t = output.stat().st_mtime
    for p in map(Path, inputs):
        files = (f for f in p.rglob("*") if f.is_file() and not f.name.startswith("._")) if p.is_dir() else [p]
        if any(f.stat().st_mtime > t for f in files):
            return False
    return True


def load_alignment_rates_summary(results_dir, dataset_dir):
    """Load 02_alignments/alignment_rates_summary.tsv (per-sample mapping statistics)."""
    path = Path(results_dir) / dataset_dir / "02_alignments" / "alignment_rates_summary.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Expected alignment_rates_summary.tsv not found: {path}")
    return pd.read_csv(path, sep="\t")


def load_runon_efficiency(results_dir, dataset_dir):
    """Load 12_cohort_qc/runon_efficiency.tsv if present: per-sample
    distal/proximal signal ratio plus a qualitative interpretation
    ("excellent"/...). A useful early pipeline-health signal even before
    region-calling/cohort-report stages have run. Returns None (not an
    error) if this dataset doesn't have it yet."""
    path = Path(results_dir) / dataset_dir / "12_cohort_qc" / "runon_efficiency.tsv"
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


def load_datasets_manifest(manifest_dir):
    path = Path(manifest_dir) / "datasets_manifest.tsv"
    df = pd.read_csv(path, sep="\t")
    return df


def manifest_row(manifest_df, dataset_dir):
    """Return the first manifest row for dataset_dir, or None if absent.

    Some dataset_dirs (e.g. mouse_MEF_GSE183243) have multiple manifest rows,
    one per genotype/arm -- plain `df.set_index("dataset_dir").loc[ds]` then
    returns a DataFrame instead of a Series and blows up any `.get()`/`pd.isna()`
    call downstream. Callers that only need dataset-level metadata (organism,
    baseline/treated labels used as a fallback default, spikein_genome, ...)
    should go through this rather than re-deriving the lookup themselves.
    """
    if manifest_df is None:
        return None
    matches = manifest_df.loc[manifest_df["dataset_dir"] == dataset_dir]
    return matches.iloc[0] if len(matches) else None


def load_ortholog_manifest(manifest_dir):
    """Load chaperone_ortholog_manifest.tsv -- the cross-species chaperone/
    HSF-target gene groups the pausing-trajectory and chaperone-induction figures are built on.

    Orthology caveat: every row currently in this file (human/dog/mouse/
    drosophila/arabidopsis) is a genuine 1:1 or small-paralog-family
    ortholog by common descent. There are no rows for organism == "ecoli":
    bacterial heat-shock chaperones (DnaK/DnaJ/GroEL/GroES/HtpG) are not
    phylogenetic orthologs of the eukaryotic HSP70/HSP40/HSP90/HSP60
    families here -- they are functional analogs from a deeply shared
    ancient origin, not a common-descent 1:1 match the way human HSPA1A and
    dog's collapsed HSP70 gene model are. A bacterial functional analog
    should not be plotted on the same "ortholog induction" axis as the rows
    already here unless clearly labeled as a functional analog, not an
    ortholog.
    """
    path = Path(manifest_dir) / "chaperone_ortholog_manifest.tsv"
    df = pd.read_csv(path, sep="\t")
    # gene_symbols is a ';'-separated list -> expand to a list column
    df["gene_symbols"] = df["gene_symbols"].apply(lambda s: [g.strip() for g in str(s).split(";")])
    return df


def load_counts_master(results_dir, dataset_dir):
    """Load 04_counts/counts_master.tsv (per-sample main/spike read counts)."""
    path = Path(results_dir) / dataset_dir / "04_counts" / "counts_master.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Expected counts_master.tsv not found: {path}")
    return pd.read_csv(path, sep="\t")


def compute_sicpm_factors(counts_df, baseline_condition):
    """
    Recompute the siCPM (spike-in-normalized CPM) scaling factor of every sample from counts_master.tsv, with
    the baseline condition as the normalization control. The pipeline's own factor is not used, so the result
    does not depend on the control label set at run time.

        siCPM_factor = (control_spike / sample_spike) * (1e6 / control_main)

    `control` is the row matching `baseline_condition` (lowest replicate number preferred, so a merged track
    wins over per-replicate rows). This is the formula of modules/08_normalize_coverage_tracks.nf.

    Only for datasets with a spike-in genome (`spikein_genome` in datasets_manifest.tsv).

    Returns
    -------
    dict: sample -> siCPM scaling factor (float). Samples with spike_reads == 0 map to 0.0.
    """
    df = counts_df.copy()
    df["condition_norm"] = df["condition"].astype(str).str.strip().str.lower()
    baseline_norm = str(baseline_condition).strip().lower()

    control_candidates = df[
        (df["condition_norm"] == baseline_norm) & (df["spike_reads"].fillna(0) > 0)
    ].copy()
    if control_candidates.empty:
        raise ValueError(
            f"compute_sicpm_factors: no row matching baseline_condition="
            f"{baseline_condition!r} with spike_reads > 0 -- cannot establish "
            f"a control sample for siCPM."
        )

    def _rep_num(r):
        s = str(r).strip().lower().lstrip("r")
        try:
            return int(float(s))
        except (ValueError, TypeError):
            return 10**9

    control_candidates["_repnum"] = control_candidates["replicate"].apply(_rep_num)
    control_row = control_candidates.sort_values("_repnum").iloc[0]
    control_spike = float(control_row["spike_reads"])
    control_main = float(control_row["main_reads"])

    factors = {}
    for _, row in df.iterrows():
        sample_spike = float(row.get("spike_reads", 0) or 0)
        if sample_spike > 0 and control_spike > 0 and control_main > 0:
            factors[row["sample"]] = (control_spike / sample_spike) * (1_000_000.0 / control_main)
        else:
            factors[row["sample"]] = 0.0
    return factors


def attach_sicpm(pol_df, results_dir, dataset_dir, baseline_condition):
    """
    Attach `sicpm_factor`, `body_sicpm`, `tss_sicpm` columns to a per-gene metrics dataframe:
    raw_count * the siCPM factor of the sample (compute_sicpm_factors).

    Requires pol_df to already have tss_count/body_count columns (present
    whenever load_pol_gene_metrics found the per-condition
    08_pol_metrics/<sample_id>/pol_gene_metrics.tsv flag file; NaN
    otherwise, in which case the *_sicpm columns will also be NaN for those
    rows).

    Only meaningful for datasets with a real spike-in genome -- check
    datasets_manifest.tsv's spikein_genome column before calling.
    """
    counts_df = load_counts_master(results_dir, dataset_dir)
    factors = compute_sicpm_factors(counts_df, baseline_condition)
    pol_df = pol_df.copy()
    pol_df["sicpm_factor"] = pol_df["sample_id"].map(factors)
    pol_df["body_sicpm"] = pol_df["body_count"] * pol_df["sicpm_factor"]
    pol_df["tss_sicpm"] = pol_df["tss_count"] * pol_df["sicpm_factor"]
    return pol_df


def load_replicate_counts(results_dir, dataset_dir):
    """
    Load per-replicate, per-gene raw TSS-window and gene-body read counts
    for one dataset -- the correct input for any per-gene statistical test
    that needs real replication (e.g. DESeq2). The condition-merged tables
    used elsewhere in this project (09_pol_aggregate/) pool replicates into
    a single BAM before counting and cannot support per-gene significance
    testing.

    Combines two TrackTx outputs:
      - 08b_pol_metrics_per_replicate/pol_gene_metrics_per_replicate.tsv,
        which carries per-replicate condition/timepoint/replicate metadata
        but only CPM values (see its own README).
      - 08_pol_metrics/<sample_id>/pol_gene_metrics.tsv, one directory per
        individual sequencing sample (separate from the
        "<condition>_<timepoint>_merged" directories), for the raw
        tss_count/body_count/is_truncated values.

    Some datasets split one biological replicate across multiple sequencing
    lanes (e.g. one biological replicate per condition/timepoint, sequenced
    on two lanes). Rows sharing the same (gene, condition, timepoint,
    replicate) are summed so the returned table has one row per true
    biological replicate, not per sequencing lane -- a no-op for datasets
    without lane-split samples.

    Returns
    -------
    DataFrame: gene_id, gene_name, condition, timepoint, replicate,
    tss_count, body_count, is_truncated (max across any summed lanes).
    """
    meta_path = (
        Path(results_dir) / dataset_dir / "08b_pol_metrics_per_replicate"
        / "pol_gene_metrics_per_replicate.tsv"
    )
    if not meta_path.exists():
        raise FileNotFoundError(f"Expected per-replicate metrics not found: {meta_path}")
    meta = pd.read_csv(meta_path, sep="\t")

    counts_root = Path(results_dir) / dataset_dir / "08_pol_metrics"
    frames = []
    for sample_id in meta["sample_id"].unique():
        f = counts_root / sample_id / "pol_gene_metrics.tsv"
        if not f.exists():
            print(f"[warn] load_replicate_counts({dataset_dir}): no raw-count file for "
                  f"{sample_id} at {f}, skipping")
            continue
        d = pd.read_csv(f, sep="\t", usecols=["gene_id", "gene_name", "tss_count", "body_count", "is_truncated"])
        d["sample_id"] = sample_id
        frames.append(d)
    if not frames:
        raise RuntimeError(
            f"load_replicate_counts({dataset_dir}): no per-replicate raw-count files "
            f"found under {counts_root}"
        )
    counts = pd.concat(frames, ignore_index=True)

    merged = counts.merge(
        meta[["sample_id", "condition", "timepoint", "replicate"]].drop_duplicates(),
        on="sample_id", how="left",
    )
    n_missing = merged["condition"].isna().sum()
    if n_missing:
        print(f"[warn] load_replicate_counts({dataset_dir}): {n_missing} rows could not be "
              f"matched to condition/timepoint metadata and were dropped")
    merged = merged.dropna(subset=["condition"])

    out = (
        merged.groupby(["gene_id", "gene_name", "condition", "timepoint", "replicate"], as_index=False)
        .agg(tss_count=("tss_count", "sum"), body_count=("body_count", "sum"), is_truncated=("is_truncated", "max"))
    )
    return out


def _sum_idxstats_mapped(path):
    """Sum the mapped-read column (3rd) of a samtools idxstats file
    (ref_name, ref_len, mapped_reads, unmapped_reads). Returns 0.0, not
    NaN/an exception, if the file doesn't exist -- e.g. a dataset with no
    spike-in genome has no *_spikein.idxstats at all. Callers should know
    from datasets_manifest.tsv's spikein_genome column whether a 0 here
    means "correctly no spike-in" or "file unexpectedly missing"."""
    path = Path(path)
    if not path.exists():
        return 0.0
    df = pd.read_csv(path, sep="\t", header=None, names=["ref", "len", "mapped", "unmapped"])
    return float(df["mapped"].sum())


def load_replicate_spikein_reads(results_dir, dataset_dir, honor_manifest=True):
    """
    Per-REAL-replicate (not condition-merged) main-genome and spike-in-
    genome mapped-read totals, parsed directly from
    02_alignments/<sample_id>/<sample_id>.idxstats and
    <sample_id>_spikein.idxstats.

    This is the correct per-replicate source for DESeq2 spike-in size
    factors (see deseq2_spikein_size_factors below). counts_master.tsv
    (the input to compute_sicpm_factors) is NOT usable for this: when a
    condition merges cleanly upstream, counts_master.tsv keeps only ONE row
    for that condition's merged track, with no way to recover the
    individual replicates' own spike-in read counts -- exactly the
    granularity DESeq2 needs (it's fit on raw per-replicate counts, never a
    merged track, see load_replicate_counts above).

    Sample identity/condition/timepoint/replicate come from
    08b_pol_metrics_per_replicate/pol_gene_metrics_per_replicate.tsv (same
    source load_replicate_counts uses), so rows here line up with that
    function's per-replicate table by construction.

    Returns
    -------
    DataFrame: sample_id, condition, timepoint, replicate, main_reads,
    spike_reads. A dataset with no real spike-in genome will have
    spike_reads uniformly 0.0 for every row.
    """
    meta_path = (
        Path(results_dir) / dataset_dir / "08b_pol_metrics_per_replicate"
        / "pol_gene_metrics_per_replicate.tsv"
    )
    if not meta_path.exists():
        raise FileNotFoundError(f"Expected per-replicate metrics not found: {meta_path}")
    meta = pd.read_csv(meta_path, sep="\t")[["sample_id", "condition", "timepoint", "replicate"]].drop_duplicates()

    align_root = Path(results_dir) / dataset_dir / "02_alignments"
    rows = []
    for _, r in meta.iterrows():
        sample_dir = align_root / r["sample_id"]
        rows.append({
            "sample_id": r["sample_id"], "condition": r["condition"], "timepoint": r["timepoint"],
            "replicate": r["replicate"],
            "main_reads": _sum_idxstats_mapped(sample_dir / f"{r['sample_id']}.idxstats"),
            "spike_reads": _sum_idxstats_mapped(sample_dir / f"{r['sample_id']}_spikein.idxstats"),
        })
    out = pd.DataFrame(rows)
    if honor_manifest:
        # A dataset whose manifest says spikein_genome=none has no usable spike-in even if reads
        # align to the spike genome (GSE89230: ~0.02% noise, scales with depth). Zero it so every
        # consumer falls back instead of normalizing to noise. 25 passes False.
        m = load_datasets_manifest(Path(__file__).resolve().parents[2] / "config")
        v = m.loc[m["dataset_dir"] == dataset_dir, "spikein_genome"].dropna().astype(str).str.lower()
        if len(v) and (v == "none").all():
            out["spike_reads"] = 0.0
    return out


def deseq2_spikein_size_factors(results_dir, dataset_dir, sample_index_map, mode="auto"):
    """
    Per-replicate DESeq2 size factors derived from spike-in read counts, for datasets with a spike-in genome.

    DESeq2's own median-of-ratios normalization assumes that most genes are unchanged between groups. Heat
    shock lowers the transcription of a large share of genes, which violates that assumption, so the size
    factors come from the spike-in, which is external to the biology measured:
        size_factor_i = spike_reads_i / geometric_mean(spike_reads of the samples in this contrast)
    (as in spike-in-normalized RNA-seq, e.g. Zhu et al. 2015). No sample has to be designated as control.
    Replicates come from load_replicate_spikein_reads.

    Parameters
    ----------
    sample_index_map : dict
        {sample name as used in counts_wide/metadata.index (e.g.
        "baseline_rep1") -> (condition, timepoint, replicate)} for exactly
        the samples in this one contrast.

    mode : "replicate" | "pooled" | "auto"
        "replicate": each replicate's own spike reads (above).
        "pooled": one spike FRACTION per (condition, timepoint) group
        (group spike reads / group main reads), times each replicate's own main
        reads. Replicates of a group then share one spike scale, so a replicate
        whose spike-in was simply spiked in at a different ratio cannot shift its
        apparent signal. Reproduces the published dog direction where
        "replicate" does not (spike fractions differ 4-7x between replicates).
        "auto": "pooled" when spike_fraction_instability() > SPIKE_INSTABILITY_MAX,
        else "replicate".

    Returns
    -------
    pandas.Series of size factors indexed like sample_index_map's keys, or
    None if any sample in this contrast has no usable (>0) spike_reads --
    e.g. the dataset has no real spike-in genome (arabidopsis) or a
    per-replicate idxstats file is missing -- in which case the caller
    should fall back to DESeq2's own default normalization rather than
    divide by zero or fabricate a factor.
    """
    reads_df = load_replicate_spikein_reads(results_dir, dataset_dir)
    reads_lookup = reads_df.set_index(["condition", "timepoint", "replicate"])["spike_reads"]

    spike_reads = {}
    for sample, key in sample_index_map.items():
        if key not in reads_lookup.index:
            return None
        val = reads_lookup.loc[key]
        val = float(val.iloc[0]) if hasattr(val, "iloc") else float(val)
        if val <= 0:
            return None
        spike_reads[sample] = val

    if mode == "auto":
        mode = "pooled" if spike_fraction_instability(reads_df) > SPIKE_INSTABILITY_MAX else "replicate"
    if mode == "pooled":
        main_lookup = reads_df.set_index(["condition", "timepoint", "replicate"])["main_reads"]
        grp = {s: key[:2] for s, key in sample_index_map.items()}
        g_spike, g_main = {}, {}
        for s, key in sample_index_map.items():
            g_spike[grp[s]] = g_spike.get(grp[s], 0.0) + spike_reads[s]
            g_main[grp[s]] = g_main.get(grp[s], 0.0) + float(main_lookup.loc[key])
        spike_reads = {s: g_spike[grp[s]] / g_main[grp[s]] * float(main_lookup.loc[key])
                       for s, key in sample_index_map.items()}
    elif mode != "replicate":
        raise ValueError(f"unknown spike-in size-factor mode {mode!r}")

    values = np.array(list(spike_reads.values()), dtype=float)
    geo_mean = np.exp(np.mean(np.log(values)))
    return pd.Series({s: v / geo_mean for s, v in spike_reads.items()})


# Replicates of one condition whose spike-in fraction (spike / main reads) differs by more
# than this factor make per-replicate spike size factors unreliable: dog 4-7x, shallow human
# 4x, fly 2.6x, mouse ~1.2x. Above it, mode="auto" pools replicates.
SPIKE_INSTABILITY_MAX = 2.0


def resolve_spike_mode(results_dir, dataset_dir):
    """The mode "auto" picks for this dataset: "pooled" or "replicate"."""
    return "pooled" if spike_fraction_instability(
        load_replicate_spikein_reads(results_dir, dataset_dir)) > SPIKE_INSTABILITY_MAX else "replicate"


def spike_fraction_instability(reads_df):
    """Worst max/min spike fraction among replicates of one (condition, timepoint).
    1.0 = perfectly stable. Datasets without usable spike reads return 1.0."""
    d = reads_df[(reads_df["spike_reads"] > 0) & (reads_df["main_reads"] > 0)].copy()
    if d.empty:
        return 1.0
    d["frac"] = d["spike_reads"] / d["main_reads"]
    r = d.groupby(["condition", "timepoint"])["frac"].agg(lambda x: x.max() / x.min() if len(x) > 1 else 1.0)
    return float(r.max()) if len(r) else 1.0


def load_pausing_table(results_dir, dataset_dir):
    """Per-(gene, condition, timepoint, replicate) pi_len_norm (TrackTx's own
    length-normalized pausing index, read straight from
    08b_pol_metrics_per_replicate/ -- not recomputed here) joined with
    is_truncated and raw body_count from 08_pol_metrics/<sample_id>/ (needed
    for a --min-body-count gate). Kept separate from load_replicate_counts()
    above because that helper drops pi_len_norm and lane-sums tss_count/
    body_count (correct for DESeq2, wrong for a ratio metric like
    pi_len_norm).

    """
    meta_path = Path(results_dir) / dataset_dir / "08b_pol_metrics_per_replicate" / "pol_gene_metrics_per_replicate.tsv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Expected per-replicate metrics not found: {meta_path}")
    meta = pd.read_csv(meta_path, sep="\t")

    counts_root = Path(results_dir) / dataset_dir / "08_pol_metrics"
    frames = []
    for sample_id in meta["sample_id"].unique():
        f = counts_root / sample_id / "pol_gene_metrics.tsv"
        if not f.exists():
            print(f"[warn] load_pausing_table({dataset_dir}): no raw-count file for {sample_id} at {f}, skipping")
            continue
        d = pd.read_csv(f, sep="\t", usecols=["gene_id", "body_count", "is_truncated"])
        d["sample_id"] = sample_id
        frames.append(d)
    if not frames:
        raise RuntimeError(f"load_pausing_table({dataset_dir}): no per-replicate raw-count files found under {counts_root}")
    counts = pd.concat(frames, ignore_index=True)

    merged = meta.merge(counts, on=["sample_id", "gene_id"], how="left")
    n_missing = merged["body_count"].isna().sum()
    if n_missing:
        print(f"[warn] load_pausing_table({dataset_dir}): {n_missing} rows had no matching raw-count row, dropped")
    merged = merged.dropna(subset=["body_count"])
    return merged


def load_global_summary(results_dir, dataset_dir):
    """Load the cohort-level global_summary.tsv for one dataset."""
    path = Path(results_dir) / dataset_dir / "11_reports" / "cohort" / "global_summary.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Expected global_summary.tsv not found: {path}")
    return pd.read_csv(path, sep="\t")


def load_concordance_report(results_dir, dataset_dir):
    """Load 02_alignments/_merged/concordance_report.tsv for one dataset --
    TrackTx's own replicate-merge decision log (modules/05b_check_and_
    merge_replicates.nf), one row per (condition, timepoint) actually
    processed by that step: samples involved, the minimum pairwise
    replicate correlation, the method used, and the outcome in `merged`:
      "yes"       -- concordance passed threshold, replicates were merged
      "no_failed" -- concordance was BELOW threshold -- a real data-quality
                     flag, not a "hasn't been merged yet" state. Individual
                     replicate tracks were kept instead, deliberately.
      "no_single" -- only one replicate existed for this condition/
                     timepoint; merging isn't applicable, not a QC problem.

    This is the authoritative source for why a given condition/timepoint's
    global_summary.tsv rows are or aren't a single "_merged" row --
    inferring it from the sample_id suffix alone can't distinguish "not
    merged because it's a genuine replicate-discordance failure" from
    "not merged because there's only one replicate" from "not merged yet
    because the pipeline hasn't reached this step". Returns None if the
    file doesn't exist (e.g. a dataset/pipeline version that predates this
    QC step, or the merge step hasn't run for this dataset yet) -- callers
    should fall back to the sample_id-suffix heuristic and flag that the
    real reason is unknown, rather than silently assuming one case.
    """
    path = Path(results_dir) / dataset_dir / "02_alignments" / "_merged" / "concordance_report.tsv"
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


def atomic_write_csv(df, path, **kwargs):
    """Write a DataFrame to a checkpoint TSV/CSV atomically (write to a
    temp file in the same directory, then os.replace) -- a plain
    df.to_csv() can leave a truncated/empty file behind if the process is
    killed mid-write, and a resumable script's next invocation must never
    mistake that empty file for "0 rows done, start over is unnecessary"."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, **kwargs)
    os.replace(tmp, path)


def safe_read_csv(path, **kwargs):
    """Read a checkpoint TSV/CSV, treating a missing OR corrupt/truncated
    file (e.g. from a kill mid-write before atomic_write_csv was adopted,
    or any other partial-write case) the same way: return None so the
    caller starts that checkpoint over, instead of crashing the whole run."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        print(f"[warn] {path} could not be read ({type(e).__name__}: {e}) -- treating as absent and "
              f"recomputing this checkpoint from scratch.")
        return None


def atomic_savez_compressed(path, **arrays):
    """np.savez_compressed equivalent of atomic_write_csv -- same
    kill-mid-write corruption risk, same fix.

    The temp filename must itself end in ".npz": np.savez_compressed
    silently appends ".npz" to any filename that doesn't already end with
    it, so a naive "<path>.tmp" name would actually get written as
    "<path>.tmp.npz", and os.replace() below would then look for the wrong
    (non-.npz-suffixed) temp name and raise FileNotFoundError."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def safe_load_npz(path):
    """np.load equivalent of safe_read_csv."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    except Exception as e:
        print(f"[warn] {path} could not be read ({type(e).__name__}: {e}) -- treating as absent and "
              f"recomputing this checkpoint from scratch.")
        return None


def script_output_dirs(outdir, script_name, dataset_dir=None):
    """Return (figdir, tabdir) for one script's output, creating both.

    Layout is dataset-first: `outdir/figures/<dataset_dir>/<script_name>/`
    and the tables equivalent, for output specific to one dataset. Pass
    dataset_dir=None (default) for output that combines or compares more
    than one dataset -- it lands under `.../cross_species/<script_name>/`
    instead. `script_name` should match the script's own numbered basename
    without extension.
    """
    outdir = Path(outdir)
    bucket = dataset_dir if dataset_dir else "cross_species"
    figdir = outdir / "figures" / bucket / script_name
    tabdir = outdir / "tables" / bucket / script_name
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)
    return figdir, tabdir


def infer_organism(dataset_dir):
    """Infer an organism key from a dataset folder name, using this
    project's own naming convention (organism_cellline_accession, e.g.
    "human_K562_GSE89230_2017" -> "human"). This is a fallback for use
    when datasets_manifest.tsv hasn't been updated yet for a dataset that
    just landed in results/ -- prefer the manifest's own `organism` column
    when a row exists, this is only for datasets that aren't in it yet.
    """
    return dataset_dir.split("_")[0].lower()


# ---------------------------------------------------------------------------
# Shared DESeq2 runner -- used by differential_expression.py (per-arm contrasts and the genotype x treatment
# interaction) and enhancer_de.py.
# ---------------------------------------------------------------------------

def fit_deseq2(counts_wide, metadata, design, contrast, alpha=0.05, size_factors=None,
               ref_levels=None, shrink_coeff=None, refit_cooks=None):
    """Fit pydeseq2 and return (results_df, normalization_label).

    contrast      list like ["group", "treated", "baseline"] (single-factor
                  contrast) OR a callable taking the design-matrix column
                  list and returning a numeric contrast vector (needed for
                  interaction terms).
    ref_levels    {factor: reference_level}; applied through pandas
                  Categorical order so the design matrix is unambiguous.
    size_factors  Series indexed like counts_wide rows (e.g. spike-in
                  derived) or None for DESeq2's median-of-ratios. When given,
                  every fitting step is run manually so pydeseq2 cannot
                  silently overwrite them (see the check at the bottom).
    shrink_coeff  design-matrix coefficient name to shrink (pydeseq2
                  lfc_shrink). Adds log2FoldChange_shrunk / lfcSE_shrunk
                  columns; log2FoldChange / padj stay the unshrunk Wald
                  results so nothing downstream changes meaning.
    refit_cooks   default: only when every design cell has >=3 samples --
                  at n=2 there is no "outlier among replicates" to detect.
    """
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    metadata = metadata.copy()
    for factor, ref in (ref_levels or {}).items():
        levels = [ref] + sorted(v for v in metadata[factor].unique() if v != ref)
        metadata[factor] = pd.Categorical(metadata[factor], categories=levels)
    if refit_cooks is None:
        cell_cols = [c for c in metadata.columns if metadata[c].nunique() > 1]
        refit_cooks = bool(metadata.groupby(cell_cols, observed=True).size().min() >= 3) if cell_cols else False

    normalization = "median_of_ratios"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(counts=counts_wide, metadata=metadata, design=design,
                           refit_cooks=refit_cooks, quiet=True)
        sf = None
        if size_factors is not None:
            sf = size_factors.reindex(dds.obs_names).astype(float)
            if sf.isna().any():
                print("[warn] fit_deseq2: size_factors didn't cover every sample -- "
                      "falling back to DESeq2's own median-of-ratios normalization")
                sf = None
        if sf is None:
            dds.deseq2()
        else:
            normalization = "spikein"
            # pydeseq2 0.5.x: setting obs["size_factors"] alone is NOT enough --
            # fit_genewise_dispersions() re-runs fit_size_factors() unless
            # layers["normed_counts"] already exists. Populate it the same way
            # fit_size_factors() does.
            dds.obs["size_factors"] = sf
            dds.layers["normed_counts"] = dds.X / dds.obs["size_factors"].to_numpy()[:, None]
            dds.var["_normed_means"] = dds.layers["normed_counts"].mean(axis=0)
            dds.fit_genewise_dispersions()
            dds.fit_dispersion_trend()
            dds.fit_dispersion_prior()
            dds.fit_MAP_dispersions()
            dds.fit_LFC()
            dds.calculate_cooks()
            if dds.refit_cooks:
                dds.refit()
            if not np.allclose(dds.obs["size_factors"].to_numpy(), sf.to_numpy()):
                raise RuntimeError(
                    "fit_deseq2: dds.obs['size_factors'] changed during fitting -- this pydeseq2 "
                    "version overwrote the spike-in size factors; result would NOT be spike-in "
                    "normalized. Refusing to return it.")
        cols = list(dds.obsm["design_matrix"].columns)
        if callable(contrast):
            contrast = np.asarray(contrast(cols), dtype=float)
        stats = DeseqStats(dds, contrast=contrast, alpha=alpha, quiet=True)
        stats.summary()
        res = stats.results_df.copy()
        if shrink_coeff is not None:
            try:
                stats.lfc_shrink(coeff=shrink_coeff)
                shr = stats.results_df
                res["log2FoldChange_shrunk"] = shr["log2FoldChange"]
                res["lfcSE_shrunk"] = shr["lfcSE"]
            except Exception as e:  # noqa: BLE001
                print(f"[warn] fit_deseq2: lfc_shrink({shrink_coeff!r}) failed "
                      f"({type(e).__name__}: {e}) -- no shrunk columns for this contrast")
    return res, normalization


# ---------------------------------------------------------------------------
# Pausing helpers -- fixed gene sets, so a median/ratio trajectory compares the
# SAME genes at every timepoint (a per-timepoint gate lets genes drop in/out,
# e.g. HSP genes induced from ~0 only enter under stress).
# ---------------------------------------------------------------------------

def pausing_gated_table(pausing, min_body_count):
    """pausing: common.load_pausing_table() output. One row per
    (gene_id, condition, timepoint): replicate-mean pi_len_norm, summed
    body_count, and pass_gate (not truncated in any replicate AND summed
    body_count >= min_body_count)."""
    g = pausing.groupby(["gene_id", "condition", "timepoint"]).agg(
        gene_name=("gene_name", "first"),
        pi_mean=("pi_len_norm", "mean"),
        body_sum=("body_count", "sum"),
        truncated=("is_truncated", "max"),
        n_reps=("replicate", "nunique"),
    ).reset_index()
    g["pass_gate"] = (g["truncated"] == 0) & (g["body_sum"] >= min_body_count)
    return g


def fixed_gene_ids(gated, groups):
    """Gene ids passing the gate in EVERY (condition, timepoint) in groups."""
    keys = set(map(tuple, groups))
    # Series mask, not a plain list: gated[[]] (empty gated, e.g. no panel symbol matched the annotation) selects zero columns
    sub = gated[pd.Series([(c, t) in keys for c, t in zip(gated["condition"], gated["timepoint"])], index=gated.index, dtype=bool)]
    n_groups = len(keys)
    counts = sub[sub["pass_gate"]].groupby("gene_id").size()
    return set(counts.index[counts == n_groups])


def pausing_delta(gated, baseline_condition, treated_condition, timepoint, gene_ids=None):
    """Per-gene log2(treated / baseline) of replicate-mean pausing index over
    genes passing the gate in BOTH groups (optionally restricted to gene_ids).
    Small pseudocount (1% of the median positive PI) keeps zero-PI genes
    finite without dominating."""
    b = gated[(gated["condition"] == baseline_condition) & gated["pass_gate"]].set_index("gene_id")
    # baseline may carry any timepoint label (0) -- use whatever single one exists
    t = gated[(gated["condition"] == treated_condition) & (gated["timepoint"] == timepoint)
              & gated["pass_gate"]].set_index("gene_id")
    both = b.index.intersection(t.index)
    if gene_ids is not None:
        both = both.intersection(pd.Index(list(gene_ids)))
    if len(both) == 0:
        return pd.DataFrame(columns=["gene_id", "gene_name", "pi_baseline", "pi_treated", "log2_pi_ratio"])
    bb = b.loc[both].groupby(level=0).first()
    tt = t.loc[both].groupby(level=0).first()
    pos = pd.concat([bb["pi_mean"], tt["pi_mean"]])
    eps = 0.01 * float(pos[pos > 0].median()) if (pos > 0).any() else 1e-6
    out = pd.DataFrame({
        "gene_id": both, "gene_name": bb["gene_name"].values,
        "pi_baseline": bb["pi_mean"].values, "pi_treated": tt["pi_mean"].values,
    })
    out["log2_pi_ratio"] = np.log2((out["pi_treated"] + eps) / (out["pi_baseline"] + eps))
    return out.reset_index(drop=True)



def pipeline_caller_args(results_dir, dataset):
    """Detector options that differ from the detector's defaults, read from the TrackTx run's own log, so that a rerun of the
    caller by the analysis uses the settings of the run it is compared with (pairing window from the parameter file; target peaks and local-background window from the log)."""
    import re
    logs = sorted((Path(results_dir) / dataset / "06_divergent_tx").glob("*/divergent.log"))
    if not logs:
        raise FileNotFoundError(f"no divergent.log for {dataset}")
    text = logs[0].read_text(errors="replace")
    params = Path(__file__).resolve().parents[2] / "config/tracktx_runs/params"
    windows = {p["advanced"]["divergent_nt_window"] for p in map(yaml.safe_load, (y.read_text() for y in params.glob("*.yaml")))
               if Path(p["output_dir"]).name == dataset}
    assert len(windows) == 1, f"{dataset}: pairing window in the parameter files: {windows}"
    args = ["--nt-window", str(windows.pop())]
    for flag, pattern in (("--target-peaks", r"giving <= (\d+) peaks"), ("--bg-window", r"user-specified bg_window: (\d+)")):
        m = re.search(pattern, text)
        if m:
            args += [flag, m[1]]
    return args
