#!/usr/bin/env python3
"""
metagene_profile.py -- Per-gene empirical-landmark metagene profile,
Control-vs-heat-shock, Induced-vs-Repressed, per dataset.

Purpose
-------
Builds a per-gene metagene profile for every dataset under --results-dir (auto-discovered, not a fixed organism list), reusing common.py's
siCPM correction and gene-catalog loading.

Per-replicate / no-merged-control policy
------------------------------------------
Every condition x timepoint combination found under 05_normalized_tracks/
(TrackTx's own condition label, from either a "<condition>_<timepoint>_
merged" directory name or, for individual replicates that failed
concordance, the 08b_pol_metrics_per_replicate metadata table) is pooled
as its own group -- a merged track is not preferred over unmerged
replicates, it is simply what TrackTx produced for that condition. Same
policy as differential_expression.py and tsn_motifs.py.

Empirical landmark calling (per gene, per --tss-variant)
----------------------------------------------------------
1. Promoter TSN: position of max pooled 5'-end signal within
   +/-`--promoter-call-window` of the annotated TSS (falls back to the
   annotated TSS if no signal -- gene kept, not dropped). Used as the TSS
   anchor when --tss-variant=empirical; ignored when --tss-variant=
   annotated (anchor = the gene's own annotated TSS in that case).
2. Pause peak: position of max pooled 3'-end signal within
   `--pause-window` nt downstream of the TSS anchor in the gene's own
   direction. Reported only -- never used to re-anchor anything.
3. CPS peak: position of max pooled 3'-end signal within
   +/-`--cps-call-window` of the annotated TES (falls back to the
   annotated TES if no signal). Always empirical, independent of
   --tss-variant -- TrackTx's own TES annotation needs an empirical anchor
   for a clean post-CPS termination window regardless of which TSS
   convention is in use. With --cps-anchor annotated (the convention of
   Vihervaara et al. 2021 and Himanen et al. 2025) the annotated TES is used
   directly, no signal peak is searched for, and --cps-call-window is
   ignored. That mode writes to metagene_profile_annotated_cps/ instead
   of metagene_profile/ so both conventions can coexist.

Per-gene extracted arrays (fixed length across every gene, so genes can be
grouped/averaged without re-touching a bigwig)
------------------------------------------------------------------------
- Sense: raw-nt TSS window (+/-`--tss-window` around the TSS anchor) +
  gene body linearly resampled to `--body-bins` bins (from TSS anchor +
  tss-window to CPS peak - cps-window) + raw-nt CPS window (+/-
  `--cps-window` around the CPS peak). A gene is dropped from a variant
  if the resulting body span is shorter than `--min-body-nt`.
- Antisense: raw-nt, upstream-of-TSS-anchor only (+/-0 to -`--tss-window`)
  on the opposite strand -- divergent/promoter-proximal antisense
  transcription, not intragenic antisense (deliberately not extended past
  the TSS anchor).
Minus-strand genes are extracted in genomic order then reversed, so
"increasing x" always means "downstream in the gene's own direction" for
every gene regardless of strand.

Plotted band: a shaded 12.5-87.5 percentile band (per-position, across genes in the group) is drawn behind each sense-strand mean line, in addition to the mean itself -- shows within-group heterogeneity (Vihervaara et al. 2021 Mol Cell convention). Antisense traces stay mean-only.

Grouping
--------
Induced / Repressed gene sets come directly from
differential_expression.py's own output
(tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv)
-- EVERY gene called induced / repressed by the Himanen et al. 2025 rule (p < 0.05, fold change > 1.25 / < 0.8), per
(dataset, treated_timepoint_min); --top-n-degs (default: no cap) is only
an optional override for a fixed-size comparison. One figure is produced
per (dataset, treated_timepoint_min) pair that has both a DESeq2 contrast
and enough extracted genes -- no dataset-specific timepoint is hardcoded.

Resumable extraction
---------------------
The bigwig scan (2 pooled-track fetches per gene per condition/timepoint
group) is the slow step. Both the landmark-calling pass and the matrix
extraction pass checkpoint to disk every `--batch-size` genes and respect
`--time-budget-seconds`, so a run that does not finish in one invocation
can simply be rerun with the same arguments to continue.

Expected inputs
----------------
--results-dir        Path to the TrackTx `results/` directory (read-only).
--manifest-dir        Path to datasets_manifest.tsv (optional).
--deseq2-table         Path to 01's differential_expression_all_contrasts.tsv
                        (default: <outdir>/tables/cross_species/
                        differential_expression/differential_expression_all_contrasts.tsv).
--outdir               Output directory (figures/, tables/ subfolders).
--dataset               Single dataset_dir name; omit to auto-discover.
--tss-variant           annotated | empirical | both (default: empirical --
                        "both" doubles the extraction cost; pass it
                        explicitly once the empirical-only pass is done).

Outputs
-------
tables/<dataset_dir>/metagene_profile/gene_calls_<dataset>_<variant>.tsv
tables/<dataset_dir>/metagene_profile/matrices_<dataset>_<group>_<variant>.npz
    (gene_ids, sense [genes x sense_len], antisense [genes x tss_window])
figures/<dataset_dir>/metagene_profile/metagene_<dataset>_hs<timepoint>_<variant>.png

Requirements
------------
pyBigWig, pandas, numpy, matplotlib. Deterministic given the same pipeline
output.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyBigWig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from tracks import (find_genome_build_dir, load_gene_catalog, build_expression_table, filter_genes, baseline_treated_labels,
                    discover_condition_track_dirs, open_track_group, close_track_group, call_position, smooth,
                    window_values as _window_values)
from style import (apply_style, condition_color, dataset_style, organism_color, savefig, wrap_title,
                    organism_scope_caveat, resolve_windows, MAMMAL_WINDOW_DEFAULTS)

# Mammal/plant-scale (1.0x) window sizes that other organisms scale down from (style.WINDOW_SCALE, style.resolve_windows()).
# MAMMAL_WINDOW_DEFAULTS lives in style.py so the scripts that read this script's matrices share one definition.

DEFAULT_BASELINE_CONDITION = "no_heat_shock"
DEFAULT_TREATED_CONDITION = "heat_shock"


# ---------------------------------------------------------------------------
# Manifest / genome-build / gene-catalog helpers (same conventions as differential_expression.py and tsn_motifs.py)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Condition/timepoint track-group discovery (05_normalized_tracks)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Pooled bigwig access for one condition/timepoint group. sicpm preferred
# over cpm per file, falling back per-file when a sicpm track is a 0-byte
# placeholder (no-spike-in organism) -- same fallback common.py's
# attach_sicpm-adjacent logic documents for the per-gene-metrics path,
# applied here directly to the raw tracks since this script reads bigwigs
# itself rather than pre-aggregated tables.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Landmark calling (resumable, checkpointed to tables/04.../gene_calls_*)
# ---------------------------------------------------------------------------

def track_inputs(results_dir, dataset_dir, dir_names):
    return [Path(results_dir) / dataset_dir / "05_normalized_tracks" / d for d in dir_names]


def call_landmarks(dataset_dir, filtered, all_group_dirs, results_dir, args, tss_variant, calls_path):
    inputs = track_inputs(results_dir, dataset_dir, {d for dirs in all_group_dirs.values() for d in dirs})
    inputs.append(find_genome_build_dir(results_dir, dataset_dir)[1])
    reuse = not args.force_recompute and common.is_fresh(calls_path, *[p for p in inputs if p.exists()])
    calls = common.safe_read_csv(calls_path, sep="\t") if reuse else None
    if calls is not None:
        calls["chrom"] = calls["chrom"].astype(str)
        done_ids = set(calls["gene_id"])
        remaining = filtered[~filtered["gene_id"].isin(done_ids)]
        print(f"[info] reusing {len(calls)} cached landmark calls from {calls_path} "
              f"({len(remaining)} genes still to call)")
    else:
        calls = pd.DataFrame(columns=["gene_id", "gene_name", "chrom", "strand", "tss_annot", "tes_annot",
                                       "promoter_tsn_pos", "promoter_call_method",
                                       "pause_peak_pos", "pause_call_method",
                                       "cps_peak_pos", "cps_call_method"])
        remaining = filtered

    if remaining.empty:
        return calls

    # Pool signal across every condition/timepoint group for landmark calling (more signal locates the peak better).
    every_dir = sorted({d for dirs in all_group_dirs.values() for d in dirs})
    tracks, used, chrom_sizes = open_track_group(results_dir, dataset_dir, every_dir)
    print(f"[info] pooling signal across {len(used)} track dir(s) for landmark calling: {used}")

    t0 = time.time()
    remaining = remaining.sort_values(["chr", "tss"])
    new_rows = []
    n = len(remaining)
    for i, row in enumerate(remaining.itertuples()):
        chrom, strand = row.chr, row.strand
        tss_annot, tes_annot = int(row.tss), int(row.tes)
        sense_is_pos = strand == "+"
        bw5 = tracks["5p_pos" if sense_is_pos else "5p_neg"]
        bw3 = tracks["3p_pos" if sense_is_pos else "3p_neg"]

        prom_lo, prom_hi = tss_annot - args.promoter_call_window, tss_annot + args.promoter_call_window + 1
        prom_pos, prom_method = call_position(bw5, chrom_sizes, chrom, prom_lo, prom_hi)

        if tss_variant == "empirical" and prom_pos is not None:
            tss_anchor = prom_pos
        else:
            tss_anchor = tss_annot

        if strand == "+":
            pause_lo, pause_hi = tss_anchor, tss_anchor + args.pause_window + 1
        else:
            pause_lo, pause_hi = tss_anchor - args.pause_window, tss_anchor + 1
        pause_pos, pause_method = call_position(bw3, chrom_sizes, chrom, pause_lo, pause_hi)

        if args.cps_anchor == "annotated":
            cps_pos, cps_method = tes_annot, "annotated_tes"
        else:
            cps_lo, cps_hi = tes_annot - args.cps_call_window, tes_annot + args.cps_call_window + 1
            cps_pos, cps_method = call_position(bw3, chrom_sizes, chrom, cps_lo, cps_hi)
            if cps_pos is None:
                cps_pos, cps_method = tes_annot, "no_signal_fallback_annotated"

        new_rows.append({
            "gene_id": row.gene_id, "gene_name": row.gene_name, "chrom": chrom, "strand": strand,
            "tss_annot": tss_annot, "tes_annot": tes_annot,
            "promoter_tsn_pos": prom_pos, "promoter_call_method": prom_method,
            "pause_peak_pos": pause_pos, "pause_call_method": pause_method,
            "cps_peak_pos": cps_pos, "cps_call_method": cps_method,
        })

        elapsed = time.time() - t0
        due = (i + 1) % args.batch_size == 0 or (i + 1) == n or elapsed > args.time_budget_seconds
        if due:
            calls = pd.concat([calls, pd.DataFrame(new_rows)], ignore_index=True)
            new_rows = []
            common.atomic_write_csv(calls, calls_path, sep="\t")
            print(f"[info] landmark calls checkpointed {min(i + 1, n)}/{n} ({elapsed:.0f}s elapsed)")
            if elapsed > args.time_budget_seconds and (i + 1) < n:
                close_track_group(tracks)
                print(f"[info] time budget reached -- rerun the same command to continue landmark calling.")
                return calls

    close_track_group(tracks)
    return calls


# ---------------------------------------------------------------------------
# Per-gene fixed-length matrix extraction for one condition/timepoint group
# (resumable, checkpointed to tables/04.../matrices_<dataset>_<group>_*.npz)
# ---------------------------------------------------------------------------

def gene_windows(calls_row, tss_variant, tss_window, cps_window, min_body_nt):
    """Return (sense_lo, sense_hi, body_start, body_end, valid) in genomic
    coordinates (sense_lo < sense_hi always; body_start/body_end are the
    genomic bounds of the scaled gene-body region, strand-aware)."""
    strand = calls_row["strand"]
    tss_anchor = calls_row["promoter_tsn_pos"] if (
        tss_variant == "empirical" and pd.notna(calls_row["promoter_tsn_pos"])
    ) else calls_row["tss_annot"]
    tss_anchor = int(tss_anchor)
    cps_pos = int(calls_row["cps_peak_pos"])

    if strand == "+":
        sense_lo, sense_hi = tss_anchor - tss_window, cps_pos + cps_window
        body_start, body_end = tss_anchor + tss_window, cps_pos - cps_window
        body_len = body_end - body_start
    else:
        sense_lo, sense_hi = cps_pos - cps_window, tss_anchor + tss_window
        body_start, body_end = cps_pos + cps_window, tss_anchor - tss_window
        # body_start < body_end in genomic coordinates for a real gene
        body_len = body_end - body_start

    valid = body_len >= min_body_nt and sense_hi > sense_lo
    return sense_lo, sense_hi, body_start, body_end, valid


def extract_one_gene(tracks, chrom_sizes, calls_row, tss_variant, tss_window, cps_window, body_bins):
    strand = calls_row["strand"]
    chrom = calls_row["chrom"]
    sense_is_pos = strand == "+"
    bw_sense = tracks["3p_pos" if sense_is_pos else "3p_neg"]
    bw_anti = tracks["3p_neg" if sense_is_pos else "3p_pos"]

    sense_lo, sense_hi, body_start, body_end, valid = gene_windows(
        calls_row, tss_variant, tss_window, cps_window, 0)
    if not valid or sense_hi <= sense_lo:
        return None

    raw = _window_values(bw_sense, chrom_sizes, chrom, sense_lo, sense_hi)
    if strand == "-":
        raw = raw[::-1]
    # raw is now oriented 5'->3' in the gene's own direction, spanning
    # [tss_anchor-tss_window, cps_pos+cps_window). Slice into the three
    # fixed-length pieces.
    tss_block = raw[:2 * tss_window]
    cps_block = raw[-cps_window * 2:]
    body_raw = raw[2 * tss_window:-cps_window * 2] if len(raw) > 2 * tss_window + cps_window * 2 else np.zeros(1)
    if len(body_raw) < 2:
        body_scaled = np.full(body_bins, body_raw.mean() if len(body_raw) else 0.0)
    else:
        x_old = np.linspace(0, 1, len(body_raw))
        x_new = np.linspace(0, 1, body_bins)
        body_scaled = np.interp(x_new, x_old, body_raw)
    sense_full = np.concatenate([tss_block, body_scaled, cps_block])

    tss_anchor = calls_row["promoter_tsn_pos"] if (
        tss_variant == "empirical" and pd.notna(calls_row["promoter_tsn_pos"])
    ) else calls_row["tss_annot"]
    tss_anchor = int(tss_anchor)
    if strand == "+":
        anti_lo, anti_hi = tss_anchor - tss_window, tss_anchor
    else:
        anti_lo, anti_hi = tss_anchor, tss_anchor + tss_window
    anti_raw = _window_values(bw_anti, chrom_sizes, chrom, anti_lo, anti_hi)
    if strand == "-":
        anti_raw = anti_raw[::-1]
    if len(anti_raw) != tss_window:
        anti_raw = np.pad(anti_raw, (0, max(0, tss_window - len(anti_raw))))[:tss_window]

    return sense_full.astype(np.float32), anti_raw.astype(np.float32)


def extract_group_matrix(dataset_dir, group_label, dir_names, results_dir, calls, args, tss_variant, matrix_path):
    sense_len = 2 * args.tss_window + args.body_bins + 2 * args.cps_window
    anti_len = args.tss_window

    done_ids = np.array([], dtype=object)
    sense_mat, anti_mat = np.zeros((0, sense_len), dtype=np.float32), np.zeros((0, anti_len), dtype=np.float32)
    inputs = [p for p in track_inputs(results_dir, dataset_dir, dir_names) if p.exists()]
    reuse = not args.force_recompute and common.is_fresh(matrix_path, *inputs, find_genome_build_dir(results_dir, dataset_dir)[1])
    cached = common.safe_load_npz(matrix_path) if reuse else None
    if cached is not None:
        done_ids, sense_mat, anti_mat = cached["gene_ids"], cached["sense"], cached["antisense"]
        print(f"[info] reusing {len(done_ids)} cached gene matrices from {matrix_path}")

    calls_valid = calls[calls.apply(
        lambda r: gene_windows(r, tss_variant, args.tss_window, args.cps_window, args.min_body_nt)[4], axis=1)]
    remaining = calls_valid[~calls_valid["gene_id"].isin(set(done_ids))]
    if remaining.empty:
        return done_ids, sense_mat, anti_mat, calls_valid

    tracks, used, chrom_sizes = open_track_group(results_dir, dataset_dir, dir_names)
    print(f"[info] {dataset_dir}/{group_label}: extracting {len(remaining)} gene matrices "
          f"from {len(used)} track dir(s): {used}")

    t0 = time.time()
    new_ids, new_sense, new_anti = [], [], []
    n = len(remaining)
    for i, (_, row) in enumerate(remaining.iterrows()):
        result = extract_one_gene(tracks, chrom_sizes, row, tss_variant, args.tss_window, args.cps_window, args.body_bins)
        if result is not None:
            new_ids.append(row["gene_id"])
            new_sense.append(result[0])
            new_anti.append(result[1])

        elapsed = time.time() - t0
        due = (i + 1) % args.batch_size == 0 or (i + 1) == n or elapsed > args.time_budget_seconds
        if due:
            if new_ids:
                done_ids = np.concatenate([done_ids, np.array(new_ids, dtype=object)])
                sense_mat = np.vstack([sense_mat, np.array(new_sense, dtype=np.float32)])
                anti_mat = np.vstack([anti_mat, np.array(new_anti, dtype=np.float32)])
                new_ids, new_sense, new_anti = [], [], []
            common.atomic_savez_compressed(matrix_path, gene_ids=done_ids, sense=sense_mat, antisense=anti_mat)
            print(f"[info] {group_label}: checkpointed {min(i + 1, n)}/{n} ({elapsed:.0f}s elapsed, "
                  f"{len(done_ids)} genes extracted so far)")
            if elapsed > args.time_budget_seconds and (i + 1) < n:
                close_track_group(tracks)
                print("[info] time budget reached -- rerun the same command to continue this group's extraction.")
                return done_ids, sense_mat, anti_mat, calls_valid

    close_track_group(tracks)
    return done_ids, sense_mat, anti_mat, calls_valid


# ---------------------------------------------------------------------------
# DESeq2-based grouping (from differential_expression.py's own output)
# ---------------------------------------------------------------------------

def load_deseq2_groups(deseq2_table_path, dataset_dir, top_n):
    """Return {treated_timepoint_min: (induced_gene_ids, repressed_gene_ids)}.

    Induced/Repressed = every gene called by common.response_class (p < 0.05,
    fold change > 1.25 / < 0.8, Himanen et al. 2025),
    split by sign -- not capped to a fixed top-N by default (top_n=None),
    so the panel reflects the full DESeq2-significant gene set (e.g. dog
    HS30's real 380 up / 122 down) rather than an arbitrary subset.
    --top-n-degs is kept as an optional override for a fixed-size
    comparison, but the default is "all"."""
    if not Path(deseq2_table_path).exists():
        return {}
    df = pd.read_csv(deseq2_table_path, sep="\t")
    df = df[df["dataset"] == dataset_dir]
    if "arm_label" in df.columns:
        # Multi-arm datasets (mouse WT/HSF1KO/HSF2KO, Arabidopsis naive/primed): only the reference arm (empty or WT label)
        # defines induced/repressed.
        df = df[df["arm_label"].fillna("").isin(["", "WT"])]
    out = {}
    for tp, g in df.groupby("treated_timepoint_min"):
        g = g.dropna(subset=["pvalue"])
        rc = common.response_class(g["pvalue"], g["log2FoldChange"])    # Himanen et al. 2025 rule
        up = g[rc == "induced"].sort_values("log2FoldChange", ascending=False)
        down = g[rc == "repressed"].sort_values("log2FoldChange")
        if top_n:
            up, down = up.head(top_n), down.head(top_n)
        if len(up) or len(down):
            out[tp] = (set(up["gene_id"]) if "gene_id" in up.columns else set(up["gene_name"]),
                        set(down["gene_id"]) if "gene_id" in down.columns else set(down["gene_name"]))
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def pausing_index(sense_full, tss_window, pause_window, body_bins, cps_window):
    """pause/body ratio. sense_full is built (see extract_one_gene) as
    concat(tss_block[len=2*tss_window], body_scaled[len=body_bins],
    cps_block), so the body block starts at index 2*tss_window, not
    tss_window+pause_window -- indexing from the wrong offset would read
    from inside the still-promoter-proximal tail of tss_block instead of
    the gene body, biasing the pausing index toward promoter signal."""
    pause = sense_full[:, tss_window:tss_window + pause_window]
    body = sense_full[:, 2 * tss_window: 2 * tss_window + body_bins]
    pause_mean = np.nanmean(np.where(pause > 0, pause, np.nan), axis=1)
    body_mean = np.nanmean(np.where(body > 0, body, np.nan), axis=1)
    ratio = pause_mean / body_mean
    ratio = ratio[np.isfinite(ratio)]
    return float(np.median(ratio)) if len(ratio) else float("nan")


def _annotate_locus_axis(ax, args, tss_variant):
    """Mark the breakpoints of the fixed-length x-axis. The TSS and CPS flanks are nucleotide distances from the called anchor; the
    gene body between them is resampled to --body-bins bins, so its x-values are bin indices, not nucleotides. Dashed lines and labels
    mark the TSS, body and CPS transitions."""
    tss_w, body_b, cps_w = args.tss_window, args.body_bins, args.cps_window
    body_start, body_end = tss_w, tss_w + body_b
    cps_pos, end = body_end + cps_w, body_end + 2 * cps_w
    for xpos in (0, body_start, body_end, cps_pos):
        ax.axvline(xpos, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xticks([-tss_w, 0, (body_start + body_end) / 2, cps_pos, end])
    ax.set_xticklabels([f"-{tss_w}nt", "TSS", "gene body", "CPS", f"+{cps_w}nt"], fontsize=7)


def plot_dataset_timepoint(dataset_dir, organism, treated_tp, tss_variant, baseline_group, treated_group,
                            induced_ids, repressed_ids, args, outpath):
    x = np.arange(-args.tss_window, args.tss_window + args.body_bins + 2 * args.cps_window)
    groups = [("Induced", induced_ids), ("Repressed", repressed_ids)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=False)
    label = dataset_style(dataset_dir).get("label", dataset_dir)
    caveat = organism_scope_caveat(organism)
    if caveat:
        print(f"[caveat] {dataset_dir}: {caveat} -- promoter/pause/body windows here ARE "
              f"organism-scaled (see style.WINDOW_SCALE) but the underlying pausing-index concept "
              f"itself still assumes a genome/transcription-machinery this different from mammalian")
        label = f"{label} (see organism-scope caveat)"

    for ax, (name, gene_ids) in zip(axes, groups):
        for group_label, (b_ids, b_sense, b_anti), color, style_kw in [
            ("Control", baseline_group, condition_color(organism, True), dict(linestyle="--")),
            (f"HS{treated_tp:g}", treated_group, condition_color(organism, False), dict(linestyle="-")),
        ]:
            mask = np.isin(b_ids, list(gene_ids))
            n = int(mask.sum())
            if n == 0:
                continue
            sense_mean = b_sense[mask].mean(axis=0)
            anti_mean = b_anti[mask].mean(axis=0)
            sense_smoothed = smooth(sense_mean, args.smooth_window)
            anti_smoothed = smooth(anti_mean, args.smooth_window)
            anti_x = x[: args.tss_window]
            if n > 1:
                sense_lo, sense_hi = np.percentile(b_sense[mask], [12.5, 87.5], axis=0)
                ax.fill_between(x, smooth(sense_lo, args.smooth_window), smooth(sense_hi, args.smooth_window),
                                 color=color, alpha=0.15, linewidth=0, zorder=1)
            ax.plot(x, sense_smoothed, color=color, label=f"{group_label} (n={n})", **style_kw)
            ax.plot(anti_x, -anti_smoothed, color=color, alpha=0.6, **style_kw)

        pi_control = pausing_index(baseline_group[1][np.isin(baseline_group[0], list(gene_ids))],
                                    args.tss_window, args.pause_window, args.body_bins, args.cps_window)
        pi_treated = pausing_index(treated_group[1][np.isin(treated_group[0], list(gene_ids))],
                                    args.tss_window, args.pause_window, args.body_bins, args.cps_window)
        ax.axhline(0, color="black", linewidth=0.5)
        _annotate_locus_axis(ax, args, tss_variant)
        ax.set_title(f"{name}\npausing index (pause/body): Control={pi_control:.2f}, HS={pi_treated:.2f}",
                      fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("Mean siCPM/CPM signal (sense up, antisense down)")
    fig.suptitle(wrap_title(f"{label} -- gene metagene profile, HS{treated_tp:g}min vs Control ({tss_variant} TSS)"),
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    savefig(fig, outpath)
    plt.close(fig)


def plot_single_condition(dataset_dir, organism, tss_variant, baseline_group, args, outpath):
    """Sibling to plot_dataset_timepoint() for a dataset that has no
    heat-shock arm at all (e.g. cassava -- one baseline PRO-seq run, built
    purely to demonstrate the pipeline handles a new genome, not for
    heat-shock biology). One panel, all filtered/extracted genes, no
    Induced/Repressed split -- there is nothing to contrast against."""
    b_ids, b_sense, b_anti = baseline_group
    x = np.arange(-args.tss_window, args.tss_window + args.body_bins + 2 * args.cps_window)
    fig, ax = plt.subplots(1, 1, figsize=(5.5, 3.8))
    label = dataset_style(dataset_dir).get("label", dataset_dir)
    color = organism_color(organism)
    sense_mean = smooth(b_sense.mean(axis=0), args.smooth_window)
    anti_mean = smooth(b_anti.mean(axis=0), args.smooth_window)
    anti_x = x[: args.tss_window]
    if len(b_ids) > 1:
        sense_lo, sense_hi = np.percentile(b_sense, [12.5, 87.5], axis=0)
        ax.fill_between(x, smooth(sense_lo, args.smooth_window), smooth(sense_hi, args.smooth_window),
                         color=color, alpha=0.15, linewidth=0, zorder=1)
    ax.plot(x, sense_mean, color=color, label=f"All genes (n={len(b_ids)})")
    ax.plot(anti_x, -anti_mean, color=color, alpha=0.6)
    pi = pausing_index(b_sense, args.tss_window, args.pause_window, args.body_bins, args.cps_window)
    ax.axhline(0, color="black", linewidth=0.5)
    _annotate_locus_axis(ax, args, tss_variant)
    ax.set_title(f"pausing index (pause/body): {pi:.2f}", fontsize=9)
    ax.set_ylabel("Mean siCPM/CPM signal (sense up, antisense down)")
    ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(wrap_title(f"{label} -- gene metagene profile, single condition"), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    savefig(fig, outpath)
    plt.close(fig)


# ---------------------------------------------------------------------------

def process_dataset(dataset_dir, organism, args, figdir, tabdir, tss_variant, manifest_df, deseq2_groups_by_dataset):
    args = resolve_windows(args, organism, MAMMAL_WINDOW_DEFAULTS)

    try:
        build_name, genes_path = find_genome_build_dir(args.results_dir, dataset_dir)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"[skip] {dataset_dir}: {e}")
        return

    print(f"\n=== {dataset_dir} (genome build {build_name}, TSS variant={tss_variant}) -- windows: "
          f"tss={args.tss_window}bp pause={args.pause_window}bp cps={args.cps_window}bp "
          f"cps_call={args.cps_call_window}bp promoter_call={args.promoter_call_window}bp "
          f"min_body_nt={args.min_body_nt}bp ===")
    genes_df = load_gene_catalog(genes_path)
    try:
        expr_df = build_expression_table(args.results_dir, dataset_dir)
    except FileNotFoundError as e:
        print(f"[skip] {dataset_dir}: {e}")
        return
    filtered = filter_genes(genes_df, expr_df, args)
    if filtered.empty:
        print(f"[skip] {dataset_dir}: no genes survived filtering")
        return

    try:
        all_groups = discover_condition_track_dirs(args.results_dir, dataset_dir)
    except FileNotFoundError as e:
        print(f"[skip] {dataset_dir}: {e}")
        return
    if not all_groups:
        print(f"[skip] {dataset_dir}: no usable condition/timepoint track groups found")
        return

    baseline_condition, treated_condition = baseline_treated_labels(manifest_df, dataset_dir)
    distinct_conditions = {k[0] for k in all_groups}
    if baseline_condition not in distinct_conditions and len(distinct_conditions) == 1:
        # Single-condition dataset with no manifest entry (e.g. cassava: one
        # "baseline" PRO-seq run, no heat-shock arm at all) -- the only
        # condition present IS the baseline, whatever TrackTx's own
        # condition label for it happens to be.
        baseline_condition = next(iter(distinct_conditions))
    is_single_condition = treated_condition not in distinct_conditions

    calls_path = tabdir / f"gene_calls_{dataset_dir}_{tss_variant}.tsv"
    calls = call_landmarks(dataset_dir, filtered, all_groups, args.results_dir, args, tss_variant, calls_path)
    if calls.empty:
        print(f"[skip] {dataset_dir}: no landmark calls available yet (rerun to continue)")
        return

    deseq2_groups = {} if is_single_condition else deseq2_groups_by_dataset.get(dataset_dir, {})

    baseline_keys = [k for k in all_groups if k[0] == baseline_condition]
    if not baseline_keys:
        print(f"[skip] {dataset_dir}: no track group found for baseline condition {baseline_condition!r}")
        return
    baseline_dirs = sorted({d for k in baseline_keys for d in all_groups[k]})
    b_matrix_path = tabdir / f"matrices_{dataset_dir}_baseline_{tss_variant}.npz"
    b_ids, b_sense, b_anti, _ = extract_group_matrix(
        dataset_dir, "baseline", baseline_dirs, args.results_dir, calls, args, tss_variant, b_matrix_path)
    if len(b_ids) == 0:
        print(f"[skip] {dataset_dir}: baseline extraction not yet complete (rerun to continue)")
        return

    if not is_single_condition and not deseq2_groups:
        # the baseline matrices (written above) are kept; only the induced/repressed panels need groups
        print(f"[skip] {dataset_dir}: no DESeq2 groups found in {args.deseq2_table} for this dataset "
              f"(baseline matrices kept; run differential_expression.py first for the HS panels)")
        return

    if is_single_condition:
        outpath = figdir / f"metagene_{dataset_dir}_single_condition_{tss_variant}.png"
        plot_single_condition(dataset_dir, organism, tss_variant, (b_ids, b_sense, b_anti), args, outpath)
        print(f"[info] wrote {outpath} (single-condition dataset, no heat-shock arm -- n={len(b_ids)} genes)")
        return

    for treated_tp, (induced_ids, repressed_ids) in sorted(deseq2_groups.items()):
        treated_keys = [k for k in all_groups if k[0] == treated_condition and k[1] == treated_tp]
        if not treated_keys:
            print(f"[skip] {dataset_dir} HS{treated_tp:g}: no matching track group for "
                  f"({treated_condition!r}, {treated_tp})")
            continue
        treated_dirs = sorted({d for k in treated_keys for d in all_groups[k]})
        t_matrix_path = tabdir / f"matrices_{dataset_dir}_hs{treated_tp:g}_{tss_variant}.npz"
        t_ids, t_sense, t_anti, _ = extract_group_matrix(
            dataset_dir, f"hs{treated_tp:g}", treated_dirs, args.results_dir, calls, args, tss_variant, t_matrix_path)
        if len(t_ids) == 0:
            print(f"[skip] {dataset_dir} HS{treated_tp:g}: extraction not yet complete (rerun to continue)")
            continue

        n_induced_avail = len(induced_ids & set(b_ids) & set(t_ids))
        n_repressed_avail = len(repressed_ids & set(b_ids) & set(t_ids))
        if n_induced_avail == 0 and n_repressed_avail == 0:
            print(f"[skip] {dataset_dir} HS{treated_tp:g}: no DESeq2 induced/repressed genes present "
                  f"in the extracted matrices yet")
            continue

        outpath = figdir / f"metagene_{dataset_dir}_hs{treated_tp:g}_{tss_variant}.png"
        plot_dataset_timepoint(
            dataset_dir, organism, treated_tp, tss_variant,
            (b_ids, b_sense, b_anti), (t_ids, t_sense, t_anti),
            induced_ids, repressed_ids, args, outpath)
        print(f"[info] wrote {outpath} (Induced n={n_induced_avail}, Repressed n={n_repressed_avail})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--deseq2-table", default=None,
                     help="Path to differential_expression_all_contrasts.tsv "
                          "(default: <outdir>/tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv)")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--dataset", action="append", default=None,
                     help="Repeatable dataset_dir name; omit to auto-discover and run all")
    ap.add_argument("--tss-variant", choices=["annotated", "empirical", "both"], default="empirical")
    ap.add_argument("--cps-anchor", choices=["empirical", "annotated"], default="empirical",
                     help="CPS landmark: empirical = max 3'-signal peak near the annotated TES (default); "
                          "annotated = the annotated TES itself, written to metagene_profile_annotated_cps/.")
    ap.add_argument("--tss-window", type=int, default=None,
                     help=f"Default: organism-scaled from {MAMMAL_WINDOW_DEFAULTS['tss_window']}bp "
                          f"(mammal/plant scale) -- see style.WINDOW_SCALE. Pass explicitly to "
                          f"override for every organism.")
    ap.add_argument("--pause-window", type=int, default=None,
                     help=f"Default: organism-scaled from {MAMMAL_WINDOW_DEFAULTS['pause_window']}bp.")
    ap.add_argument("--cps-window", type=int, default=None,
                     help=f"Default: organism-scaled from {MAMMAL_WINDOW_DEFAULTS['cps_window']}bp.")
    ap.add_argument("--cps-call-window", type=int, default=None,
                     help=f"Default: organism-scaled from {MAMMAL_WINDOW_DEFAULTS['cps_call_window']}bp.")
    ap.add_argument("--promoter-call-window", type=int, default=None,
                     help=f"Default: organism-scaled from {MAMMAL_WINDOW_DEFAULTS['promoter_call_window']}bp.")
    ap.add_argument("--body-bins", type=int, default=1000)
    ap.add_argument("--min-body-nt", type=int, default=None,
                     help=f"Default: organism-scaled from {MAMMAL_WINDOW_DEFAULTS['min_body_nt']}bp.")
    ap.add_argument("--min-gene-reads", type=float, default=20.0,
                     help="Absolute raw-read floor (pooled across all samples), not depth-"
                          "normalized -- unlike differential_expression.py's --min-total-cpm. "
                          "By the time counts reach filter_genes() here, per-sample identity is "
                          "already collapsed (summed across every sample before this filter runs), "
                          "so a CPM conversion would need restructuring the loader above, not just "
                          "this threshold. Across this cohort's ~3 orders of magnitude in "
                          "sequencing depth, a fixed count floor is a laxer bar for a deep library "
                          "than a shallow one, same concern as the DESeq2 script's min_total_count.")
    ap.add_argument("--smooth-window", type=int, default=101)
    ap.add_argument("--top-n-degs", type=int, default=None,
                     help="Cap Induced/Repressed to the top N DESeq2-significant genes by "
                          "|log2FC|. Default: no cap, use every significant gene.")
    ap.add_argument("--exclude-overlapping-genes", action=argparse.BooleanOptionalAction, default=False,
                     help="Drop a gene if a neighbor gene's footprint falls inside its TSS/CPS "
                          "windows. Off by default here (unlike tsn_motifs.py): an averaged "
                          "metagene shape tolerates a little neighbor bleed-through far better "
                          "than a single-position motif call does.")
    ap.add_argument("--exclude-scaffold-genes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--batch-size", type=int, default=500)
    ap.add_argument("--time-budget-seconds", type=float, default=1800.0)
    ap.add_argument("--force-recompute", action="store_true", default=False)
    args = ap.parse_args()

    apply_style()
    outdir = Path(args.outdir)
    deseq2_table = Path(args.deseq2_table) if args.deseq2_table else (
        outdir / "tables" / "cross_species" / "differential_expression" / "differential_expression_all_contrasts.tsv")

    manifest_df = common.load_datasets_manifest(args.manifest_dir) if args.manifest_dir else None

    if args.dataset:
        candidate_dirs = args.dataset
    else:
        candidate_dirs = common.discover_dataset_dirs(Path(args.results_dir))
        print(f"[info] auto-discovered {len(candidate_dirs)} full-report dataset(s): {candidate_dirs}")

    deseq2_groups_by_dataset = {
        ds: load_deseq2_groups(deseq2_table, ds, args.top_n_degs) for ds in candidate_dirs
    }

    variants = ["annotated", "empirical"] if args.tss_variant == "both" else [args.tss_variant]
    for ds in candidate_dirs:
        row = common.manifest_row(manifest_df, ds)
        organism = row["organism"] if row is not None else None
        if organism is None or pd.isna(organism):
            organism = ds.split("_")[0].lower()
        for variant in variants:
            try:
                figdir, tabdir = common.script_output_dirs(
                    outdir, "metagene_profile" if args.cps_anchor == "empirical" else "metagene_profile_annotated_cps", ds)
                process_dataset(ds, organism, args, figdir, tabdir, variant, manifest_df, deseq2_groups_by_dataset)
            except Exception as e:
                print(f"[ERROR] {ds} ({variant}): unexpected failure ({type(e).__name__}: {e}) -- "
                      f"skipping, continuing with the rest.")
                continue

    print("\nDone.")


if __name__ == "__main__":
    main()
