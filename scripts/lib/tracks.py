"""
tracks.py -- shared readers for TrackTx results: gene catalog, normalized
bigwig track groups, window signal, gene filters, and the sequence/motif helpers
used by the TSN scripts.

Import functions by name (`from tracks import open_track_group`), not the module,
because scripts use a local variable called `tracks`.
"""

import functools
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd

import common

DEFAULT_BASELINE_CONDITION = "no_heat_shock"
DEFAULT_TREATED_CONDITION = "heat_shock"
BASES = ["A", "C", "G", "T"]
COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


# ---------------------------------------------------------------------------
# Gene catalog and gene filters
# ---------------------------------------------------------------------------

def find_genome_build_dir(results_dir, dataset_dir):
    ref_root = Path(results_dir) / dataset_dir / "00_references"
    build_dirs = [d for d in ref_root.iterdir() if d.is_dir()]
    if len(build_dirs) != 1:
        raise RuntimeError(f"Expected exactly one genome-build dir under {ref_root}, found {build_dirs}")
    build_dir = build_dirs[0]
    genes_path = build_dir / f"{build_dir.name}.genes.tsv"
    if not genes_path.exists():
        raise FileNotFoundError(f"Expected gene catalog not found: {genes_path}")
    return build_dir.name, genes_path


ENH_MIN_TSS = 1000     # an enhancer lies at least this far from every annotated transcript start (Himanen et al. 2025, Methods)


@functools.lru_cache(maxsize=None)
def _transcript_starts(build_dir):
    """Every annotated transcript start (from the exon lines of the run's GTF) plus the gene catalog's one start per gene. The catalog and the
    pipeline's tss.bed hold one start per gene, so alternative promoters are only in the GTF."""
    build_dir = Path(build_dir)
    gtf = build_dir / f"{build_dir.name}.gtf"
    if not gtf.exists():
        raise FileNotFoundError(f"Expected annotation not found (needed for transcript starts): {gtf}")
    span = {}
    with open(gtf) as fh:
        for line in fh:
            f = line.split("\t")
            if line.startswith("#") or f[2] != "exon":
                continue
            m = re.search(r'transcript_id "([^"]+)"', f[8])
            if not m:
                raise ValueError(f"exon without transcript_id in {gtf}")
            k, a, b = (f[0], f[6], m.group(1)), int(f[3]) - 1, int(f[4])
            o = span.get(k)
            span[k] = (min(a, o[0]), max(b, o[1])) if o else (a, b)
    starts = {(c, a if strand == "+" else b - 1) for (c, strand, _), (a, b) in span.items()}
    genes = load_gene_catalog(build_dir / f"{build_dir.name}.genes.tsv")
    starts |= set(zip(genes["chr"], genes["tss"].astype(int)))
    t = pd.DataFrame(sorted(starts), columns=["chr", "start"])
    t["end"] = t["start"] + 1
    return t


def transcript_starts(results_dir, dataset_dir):
    """DataFrame chr, start, end (0-based, 1 nt) of every annotated transcript start of a dataset's annotation."""
    _, genes_path = find_genome_build_dir(results_dir, dataset_dir)
    return _transcript_starts(str(genes_path.parent)).copy()


def far_from_starts(starts, chrom, start, end, dist=ENH_MIN_TSS):
    """Boolean mask: regions (parallel arrays chrom, start, end) with no start within `dist` nt."""
    chrom, start, end = np.asarray(chrom).astype(str), np.asarray(start), np.asarray(end)
    keep = np.ones(len(chrom), bool)
    by = {c: np.sort(g["start"].to_numpy()) for c, g in starts.groupby("chr")}
    for c in np.unique(chrom):
        t = by.get(c)
        if t is None:
            continue
        i = chrom == c
        keep[i] = np.searchsorted(t, start[i] - dist) == np.searchsorted(t, end[i] + dist)
    return keep


def load_gene_catalog(genes_path):
    df = pd.read_csv(genes_path, sep="\t")
    required = {"gene_id", "gene_name", "chr", "strand", "start", "end", "tss", "tes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{genes_path} is missing expected columns: {missing}")
    # Chromosome names must stay strings: a genome whose chromosomes are purely numeric
    # (TAIR10: "1".."5") round-trips through a TSV as int64 once non-numeric names
    # (organelles) drop out of a subset, silently breaking every `chrom in refs` check.
    df["chr"] = df["chr"].astype(str)
    return df


def is_scaffold_chrom(chrom):
    """Heuristic for an unplaced/alt-haplotype scaffold contig, tuned for UCSC-style naming
    (chrUn_NW_023329670v1, chrY_DS483742v1_random). Deliberately not a bare "contains an
    underscore" test: RefSeq/GenBank accession-style primary chromosome names (NC_000913.3,
    CM004387.2) also contain underscores or periods."""
    return "Un" in chrom or "random" in chrom.lower()


def footprint(row, tss_window, cps_window):
    lo_raw, hi_raw = min(row["start"], row["end"]), max(row["start"], row["end"])
    if row["strand"] == "+":
        return lo_raw - tss_window, hi_raw + cps_window
    return lo_raw - cps_window, hi_raw + tss_window


def exclude_overlapping(candidates, all_genes, tss_window, cps_window):
    """Drop candidate genes whose footprint (gene span extended by the TSS and CPS windows)
    overlaps any OTHER gene. Every gene on the chromosome is tested directly (gene ends are not sorted when genes
    are nested, so a search on sorted ends would miss a gene inside a larger one)."""
    keep = pd.Series(True, index=candidates.index)
    for chrom, cg in all_genes.groupby("chr"):
        gid = cg["gene_id"].to_numpy()
        starts = np.minimum(cg["start"], cg["end"]).to_numpy(dtype=float)
        ends = np.maximum(cg["start"], cg["end"]).to_numpy(dtype=float)
        for idx, row in candidates[candidates["chr"] == chrom].iterrows():
            lo, hi = footprint(row, tss_window, cps_window)
            if ((starts <= hi) & (ends >= lo) & (gid != row["gene_id"])).any():
                keep.loc[idx] = False
    return candidates[keep]


def build_expression_table(results_dir, dataset_dir):
    """Per-gene total tss_count/body_count/is_truncated, summed across every sequencing
    sample -- used only to decide which genes are expressed enough and not truncated
    (filter_genes). Preferred path is common.load_replicate_counts (08b + 08). Datasets with
    a single sequencing sample and no heat-shock arm (e.g. cassava) never get an 08b table,
    so this falls back to summing every 08_pol_metrics/<sample_id>/pol_gene_metrics.tsv."""
    agg = dict(tss_count=("tss_count", "sum"), body_count=("body_count", "sum"), is_truncated=("is_truncated", "max"))
    try:
        return common.load_replicate_counts(results_dir, dataset_dir).groupby("gene_id", as_index=False).agg(**agg)
    except FileNotFoundError:
        pass
    counts_root = Path(results_dir) / dataset_dir / "08_pol_metrics"
    if not counts_root.exists():
        raise FileNotFoundError(f"Neither 08b_pol_metrics_per_replicate nor {counts_root} found for {dataset_dir}")
    frames = []
    for sample_dir in sorted(counts_root.iterdir()):
        f = sample_dir / "pol_gene_metrics.tsv"
        if f.exists():
            frames.append(pd.read_csv(f, sep="\t", usecols=["gene_id", "tss_count", "body_count", "is_truncated"]))
    if not frames:
        raise FileNotFoundError(f"No pol_gene_metrics.tsv files found under {counts_root} for {dataset_dir}")
    print(f"[info] {dataset_dir}: no 08b_pol_metrics_per_replicate table (single-sample dataset, no "
          f"replicate concordance to report) -- summing {len(frames)} sample(s) under 08_pol_metrics/ directly")
    return pd.concat(frames, ignore_index=True).groupby("gene_id", as_index=False).agg(**agg)


def filter_genes(genes_df, expr_df, args):
    df = genes_df.copy()
    n0 = len(df)
    if args.exclude_scaffold_genes:
        df = df[~df["chr"].apply(is_scaffold_chrom)]
    n1 = len(df)
    df["gene_len"] = (df["end"] - df["start"]).abs() + 1
    min_len = args.tss_window + args.cps_window + args.min_body_nt
    df = df[df["gene_len"] >= min_len]
    n2 = len(df)
    truncated_ids = set(expr_df.loc[expr_df["is_truncated"] == 1, "gene_id"])
    df = df[~df["gene_id"].isin(truncated_ids)]
    n3 = len(df)
    expr_df = expr_df.copy()
    expr_df["reads"] = expr_df["tss_count"].fillna(0) + expr_df["body_count"].fillna(0)
    expressed_ids = set(expr_df.loc[expr_df["reads"] >= args.min_gene_reads, "gene_id"])
    df = df[df["gene_id"].isin(expressed_ids)]
    n4 = len(df)
    if args.exclude_overlapping_genes:
        df = exclude_overlapping(df, genes_df, args.tss_window, args.cps_window)
    print(f"[info] gene filter: {n0} total -> {n1} not-scaffold -> {n2} long-enough -> "
          f"{n3} not-truncated -> {n4} expressed (>= {args.min_gene_reads} reads) -> "
          f"{len(df)} not-overlapping-a-neighbor")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Condition / track-group discovery (05_normalized_tracks)
# ---------------------------------------------------------------------------

def baseline_treated_labels(manifest_df, dataset_dir):
    """(baseline_condition, treated_condition) of a dataset's manifest row, with defaults."""
    row = common.manifest_row(manifest_df, dataset_dir)
    if row is not None:
        baseline = row.get("baseline_condition", DEFAULT_BASELINE_CONDITION)
        treated = row.get("treated_condition", DEFAULT_TREATED_CONDITION)
        if pd.notna(baseline) and pd.notna(treated):
            return str(baseline), str(treated)
    return DEFAULT_BASELINE_CONDITION, DEFAULT_TREATED_CONDITION


def resolve_norm_track(sample_dir, kind_subdir, suffix):
    """The siCPM track if present and non-empty, else the CPM track, else None."""
    for norm in ("sicpm", "cpm"):
        f = sample_dir / kind_subdir / f"{sample_dir.name}.{kind_subdir}.{suffix}.{norm}.bw"
        if f.exists() and f.stat().st_size > 0:
            return f
    return None


def discover_condition_track_dirs(results_dir, dataset_dir):
    """Group every directory under 05_normalized_tracks/ by (condition, timepoint): a
    "<condition>_<timepoint>_merged" name is self-describing; an individual-replicate
    directory (TrackTx's raw sample_id) is looked up in the 08b_pol_metrics_per_replicate
    metadata table. A directory matching neither is skipped with a warning rather than
    guessed at. Returns {(condition, timepoint_float): [dir_name, ...]}."""
    tracks_root = Path(results_dir) / dataset_dir / "05_normalized_tracks"
    if not tracks_root.exists():
        raise FileNotFoundError(f"{tracks_root} not found")
    meta_path = Path(results_dir) / dataset_dir / "08b_pol_metrics_per_replicate" / "pol_gene_metrics_per_replicate.tsv"
    sample_meta = {}
    if meta_path.exists():
        meta = pd.read_csv(meta_path, sep="\t", usecols=["sample_id", "condition", "timepoint"]).drop_duplicates("sample_id")
        sample_meta = {row.sample_id: (row.condition, float(row.timepoint)) for row in meta.itertuples()}

    # A dataset with a single sequencing sample and no heat-shock arm (e.g. cassava) has no
    # 08b table and no "_merged" directory. With exactly one directory there is nothing to
    # resolve: that directory IS the dataset's one condition (timepoint 0).
    all_dirs = [d for d in sorted(tracks_root.iterdir()) if d.is_dir()]
    if not meta_path.exists() and len(all_dirs) == 1 and not all_dirs[0].name.endswith("_merged"):
        name = all_dirs[0].name
        print(f"[info] {dataset_dir}: no 08b_pol_metrics_per_replicate table and a single track "
              f"directory ({name!r}) -- treating it as the dataset's one condition")
        return {(name, 0.0): [name]}

    groups = {}
    for d in all_dirs:
        name = d.name
        if name.endswith("_merged"):
            cond, _, tp_str = name[: -len("_merged")].rpartition("_")
            try:
                tp = float(tp_str)
            except ValueError:
                print(f"[warn] can't parse a numeric timepoint from merged dir name {name!r}, skipping")
                continue
        elif name in sample_meta:
            cond, tp = sample_meta[name]
        else:
            print(f"[warn] no condition/timepoint metadata for track dir {name!r}, skipping")
            continue
        groups.setdefault((cond, tp), []).append(name)
    return groups


# ---------------------------------------------------------------------------
# Bigwig access
# ---------------------------------------------------------------------------

def open_track_group(results_dir, dataset_dir, dir_names):
    """Open every 3p and 5p (pos/neg) normalized bigwig for the given 05_normalized_tracks
    directories and cache each handle's chromosome-size dict once (bw.chroms() is
    expensive to call repeatedly). Returns (tracks, used_dir_names, chrom_sizes)."""
    import pyBigWig
    root = Path(results_dir) / dataset_dir / "05_normalized_tracks"
    handles = {"3p_pos": [], "3p_neg": [], "5p_pos": [], "5p_neg": []}
    used = []
    for name in dir_names:
        sample_dir = root / name
        if not sample_dir.is_dir():
            continue
        found_any = False
        for kind, sub, suffix in (("3p_pos", "3p", "pos"), ("3p_neg", "3p", "neg"),
                                  ("5p_pos", "5p", "pos"), ("5p_neg", "5p", "neg")):
            f = resolve_norm_track(sample_dir, sub, suffix)
            if f is not None:
                handles[kind].append(pyBigWig.open(str(f)))
                found_any = True
        if found_any:
            used.append(name)
    chrom_sizes = {id(bw): bw.chroms() for lst in handles.values() for bw in lst}
    return handles, used, chrom_sizes


def close_track_group(handles):
    for lst in handles.values():
        for bw in lst:
            bw.close()


def open_all_tracks(tracks_dir, track_kinds):
    """Open every available bigwig for every sample/track kind under tracks_dir (raw
    03_genome_tracks layout). track_kinds = {kind: (subdir, file_suffix)}."""
    import pyBigWig
    handles = {k: [] for k in track_kinds}
    used = []
    for sample_dir in sorted(Path(tracks_dir).iterdir()):
        if not sample_dir.is_dir():
            continue
        found_any = False
        for kind, (subdir, suffix) in track_kinds.items():
            f = sample_dir / subdir / f"{sample_dir.name}.{suffix}"
            if f.exists():
                handles[kind].append(pyBigWig.open(str(f)))
                found_any = True
        if found_any:
            used.append(sample_dir.name)
    chrom_sizes = {id(bw): bw.chroms() for lst in handles.values() for bw in lst}
    return handles, used, chrom_sizes


close_all_tracks = close_track_group


def window_values_one(bw, chrom_sizes, chrom, lo, hi):
    """|signal| of one bigwig over [lo, hi), zero-padded outside the chromosome."""
    sizes = chrom_sizes.get(id(bw)) if bw is not None else None
    if bw is None or sizes is None or chrom not in sizes:
        return np.zeros(max(0, hi - lo), dtype=np.float64)
    lo_c, hi_c = max(0, lo), min(sizes[chrom], hi)
    if hi_c <= lo_c:
        return np.zeros(max(0, hi - lo), dtype=np.float64)
    vals = np.abs(np.nan_to_num(np.array(bw.values(chrom, lo_c, hi_c)), nan=0.0))
    pad_left, pad_right = lo_c - lo, hi - hi_c
    if pad_left > 0 or pad_right > 0:
        vals = np.pad(vals, (max(0, pad_left), max(0, pad_right)))
    return vals


def window_values(bw_list, chrom_sizes, chrom, lo, hi):
    """Sum of |signal| across every track in bw_list over [lo, hi)."""
    vals = np.zeros(max(0, hi - lo), dtype=np.float64)
    for bw in bw_list:
        vals += window_values_one(bw, chrom_sizes, chrom, lo, hi)
    return vals


def call_position(bw_list, chrom_sizes, chrom, lo, hi):
    """(position of the maximum pooled signal, "signal") or (None, "no_signal")."""
    vals = window_values(bw_list, chrom_sizes, chrom, lo, hi)
    if vals.max() > 0:
        return lo + int(np.argmax(vals)), "signal"
    return None, "no_signal"


def call_position_with_signal(bw_list, chrom_sizes, chrom, lo, hi):
    """Like call_position but also returns the total pooled signal in the window."""
    vals = window_values(bw_list, chrom_sizes, chrom, lo, hi)
    if vals.max() > 0:
        return lo + int(np.argmax(vals)), "signal", float(vals.sum())
    return None, "no_signal", 0.0


def smooth(arr, window):
    """Moving average with edge padding; returns arr unchanged for window <= 1."""
    if window <= 1:
        return arr
    pad = window // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[: len(arr)]


# ---------------------------------------------------------------------------
# Sequence and motif helpers (02, 03)
# ---------------------------------------------------------------------------

def revcomp(seq):
    return seq.translate(COMPLEMENT)[::-1]


def resolve_fasta_path(fasta_dir, build_name, dataset_dir):
    """<fasta_dir>/<build>/<build>.fa if it exists, else a fuzzy match on the dataset's
    organism keyword (first token of its folder name), for cases where the results/ build
    directory name differs from the assets/references/ one (e.g. cassava's build dir is
    "other"). None if nothing matches."""
    direct = Path(fasta_dir) / build_name / f"{build_name}.fa"
    if direct.exists():
        return direct
    organism_key = dataset_dir.split("_")[0].lower()
    for d in sorted(Path(fasta_dir).iterdir()):
        if d.is_dir() and organism_key in d.name.lower():
            cand = d / f"{d.name}.fa"
            if cand.exists():
                return cand
    return None


def preload_contigs(fasta_path, chroms, cache_dir=None):
    """Read each needed chromosome's full sequence into memory once (a per-window fetch for
    every gene is a separate random read, slow on external drives). With cache_dir, each
    contig is also cached to disk (plain text, atomic write) so a rerun after a timeout
    resumes at once; keyed by genome build + contig name, so it is shared across scripts."""
    import pysam
    seqs = {}
    fasta = None
    for c in chroms:
        cache_path = Path(cache_dir) / f"{c}.seq.txt" if cache_dir else None
        if cache_path is not None and cache_path.exists():
            seqs[c] = cache_path.read_text()
            continue
        if fasta is None:
            fasta = pysam.FastaFile(str(fasta_path))
        if c not in fasta.references:
            continue
        seq = fasta.fetch(c).upper()
        seqs[c] = seq
        if cache_path is not None:
            # Plain text, not gzip: compressing a large chromosome is itself slow, and disk
            # space is not the constraint here, wall-clock is.
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(cache_path.suffix + f".{os.getpid()}.tmp")
            tmp_path.write_text(seq)
            tmp_path.replace(cache_path)
    if fasta is not None:
        fasta.close()
    return seqs


def extract_window_seq(contig_seqs, chrom, pos, strand, flank):
    seq_full = contig_seqs.get(chrom)
    if seq_full is None:
        return None
    lo, hi = pos - flank, pos + flank + 1
    if lo < 0 or hi > len(seq_full):
        return None
    seq = seq_full[lo:hi]
    if strand == "-":
        seq = revcomp(seq)
    if len(seq) != 2 * flank + 1 or any(c not in "ACGT" for c in seq):
        return None
    return seq


def build_pfm(seqs, flank):
    positions = list(range(-flank, flank + 1))
    width = 2 * flank + 1
    base_to_idx = {b: i for i, b in enumerate(BASES)}
    if not seqs:
        return pd.DataFrame(0.0, index=positions, columns=BASES)
    arr = np.array([[base_to_idx[c] for c in seq] for seq in seqs], dtype=np.int8)
    counts = np.zeros((width, 4), dtype=np.float64)
    for col in range(width):
        counts[col] = np.bincount(arr[:, col], minlength=4)
    freq = pd.DataFrame(counts, index=positions, columns=BASES)
    return freq.div(freq.sum(axis=1), axis=0).fillna(0.0)


def to_information_content(freq):
    import logomaker
    return logomaker.transform_matrix(freq, from_type="probability", to_type="information")


def bw_sum(bw, chroms, wins):
    """Summed signal in each window of `wins` (list of (lo, hi) arrays), reading each chromosome's
    intervals once (sequential I/O; per-window bw.stats is seek-bound on the external drive)."""
    outs = [np.full(len(chroms), np.nan) for _ in wins]
    sizes = bw.chroms()
    for c in np.unique(chroms):
        if c not in sizes:
            continue
        iv = bw.intervals(c)
        if not iv:
            for o in outs:
                o[chroms == c] = 0.0
            continue
        st, en, v = (np.array(x, dtype=float) for x in zip(*iv))
        cum = np.concatenate([[0.0], np.cumsum((en - st) * v)])

        def prefix(x):  # signal summed over positions < x
            k = np.searchsorted(en, x, side="right")  # intervals fully before x
            part = np.where(k < len(st), np.clip(x - st[np.minimum(k, len(st) - 1)], 0, None) * v[np.minimum(k, len(st) - 1)], 0.0)
            return cum[k] + part

        m = chroms == c
        for o, (lo, hi) in zip(outs, wins):
            ok = hi[m] > lo[m]
            o[np.where(m)[0][ok]] = np.abs(prefix(hi[m][ok]) - prefix(lo[m][ok]))
    return outs
