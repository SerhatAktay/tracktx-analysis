#!/usr/bin/env python3
"""eclusters_catalog.py -- build and cache the per-organism, per-condition "Enhancers" catalog that eclusters_published.py and enhancer_de.py read.

TrackTx's 07_functional_regions/<sample>/functional_regions.bed marks which divergent-transcription regions are classified "Enhancers"
(only those at least 1 kb from every annotated transcript start are kept)
(itemRgb 115,212,122), but carries no usable per-region signal. This script re-quantifies each enhancer region's raw, strand-separated
3' signal from the unnormalized 03_genome_tracks/*.3p.{pos,neg}.bw tracks and attaches each contributing sample's siCPM factor
(common.compute_sicpm_factors).

Replicates: which samples make up the baseline or the stressed condition is resolved from 11_reports/cohort/global_summary.tsv
(condition and timepoint columns). Some datasets have a stressed condition with 2+ discordant per-replicate tracks and no merged track (dog
heat_shock@30, Drosophila heat_shock@20: the TrackTx concordance check failed to merge them). For such a condition the catalog is the union of
every replicate's own enhancer calls (interval-merged), with the signal re-extracted from each replicate's raw bigWig at the union
coordinates and summed after per-replicate siCPM correction, because the enhancer calls of replicates can differ 3x in region count (dog:
19,028 against 55,104 regions). A union-versus-intersection sensitivity table is written for conditions with more than one replicate.

Scope: common.ECLUSTER_READY_DATASETS by default (the heat-shock cohort); --dataset overrides.

Inputs: --results-dir (TrackTx results/, read-only), --manifest-dir (datasets_manifest.tsv), --outdir, --dataset (optional, repeatable)
Outputs
  tables/<dataset_dir>/eclusters_catalog/<dataset_dir>__<condition_role>.tsv: one row per enhancer region: chrom, start, end, region_id,
    raw_pos, raw_neg, sicpm_pos, sicpm_neg, sicpm_total, n_contributing_samples, organism, dataset, condition_role (baseline/stressed),
    condition, timepoint
  tables/cross_species/eclusters_catalog/catalog_manifest.tsv: one row per dataset x condition_role built
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
import eclusters_common as ec
from tracks import far_from_starts, transcript_starts

# The cohort of common.ECLUSTER_READY_DATASETS: datasets with a baseline-versus-stressed design (cassava and maize have no contrast).
CROSS_SPECIES_READY = list(common.ECLUSTER_READY_DATASETS)

# A dataset can have several manifest rows (genotype arms); one arm per dataset_dir is used, chosen by preference.
MULTI_ARM_PREFERENCE = {"mouse_MEF_GSE183243": "WT"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--dataset", action="append", default=None,
                     help="Restrict to this dataset_dir (repeatable). Default: "
                          "common.ECLUSTER_READY_DATASETS.")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)

    manifest_df = common.load_datasets_manifest(args.manifest_dir)

    datasets = args.dataset if args.dataset else CROSS_SPECIES_READY
    manifest_rows = []

    for dataset_dir in datasets:
        rows = manifest_df[manifest_df["dataset_dir"] == dataset_dir]
        if rows.empty:
            print(f"[skip] {dataset_dir}: not in datasets_manifest.tsv", file=sys.stderr)
            continue
        if len(rows) > 1:
            # Same convention as common.py: the unlabeled (naive) or WT arm is the main one.
            arm = MULTI_ARM_PREFERENCE.get(dataset_dir, "")
            arm_rows = rows[rows["arm_label"].fillna("") == arm]
            if arm_rows.empty:
                print(f"[skip] {dataset_dir}: no manifest row with arm_label {arm!r}",
                      file=sys.stderr)
                continue
            row = arm_rows.iloc[0]
        else:
            row = rows.iloc[0]
        _, tabdir = common.script_output_dirs(args.outdir, "eclusters_catalog", dataset_dir)
        organism = row["organism"]
        baseline_condition = row["baseline_condition"]
        treated_condition = row["treated_condition"]
        timepoints = str(row["usable_timepoints"]).split(";")
        baseline_tp = float(timepoints[0])
        treated_tp = float(timepoints[-1])

        # A problem with one dataset must not stop the others: report it and continue.
        try:
            counts_df = common.load_counts_master(results_dir, dataset_dir)
            spikein_genome = row.get("spikein_genome", "none")
            sicpm_factors, norm_method = ec.get_normalization_factors(
                counts_df, baseline_condition, spikein_genome
            )
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip] {dataset_dir}: not ready for this script yet "
                  f"({type(e).__name__}: {e})", file=sys.stderr)
            continue

        for condition_role, condition, timepoint in [
            ("baseline", baseline_condition, baseline_tp),
            ("stressed", treated_condition, treated_tp),
        ]:
            print(f"[build] {dataset_dir} / {condition_role} ({condition}@{timepoint})",
                  file=sys.stderr)
            sample_ids = ec.resolve_condition_samples(results_dir, dataset_dir, condition, timepoint)

            starts = transcript_starts(results_dir, dataset_dir)
            per_sample_intervals = []
            for sample_id in sample_ids:
                iv = ec.load_raw_enhancer_intervals(results_dir, dataset_dir, sample_id)
                # the pipeline keeps calls 500 nt from one start per gene; the analyses need 1 kb from every transcript start
                iv = iv[far_from_starts(starts, iv.chrom, iv.start, iv.end)]
                per_sample_intervals.append(iv)
            all_intervals = pd.concat(per_sample_intervals, ignore_index=True)
            union_df = ec.merge_intervals(all_intervals[["chrom", "start", "end"]]).reset_index(drop=True)
            union_df["region_id"] = [
                f"{dataset_dir}:{condition_role}:{i}" for i in range(len(union_df))
            ]

            raw_pos_total = np.zeros(len(union_df))
            raw_neg_total = np.zeros(len(union_df))
            sicpm_pos_total = np.zeros(len(union_df))
            sicpm_neg_total = np.zeros(len(union_df))
            for sample_id in sample_ids:
                factor = sicpm_factors.get(sample_id, 0.0)
                raw_pos, raw_neg = ec.quantify_regions_for_sample(
                    results_dir, dataset_dir, sample_id, union_df
                )
                raw_pos_total += raw_pos
                raw_neg_total += raw_neg
                sicpm_pos_total += raw_pos * factor
                sicpm_neg_total += raw_neg * factor

            union_df["raw_pos"] = raw_pos_total
            union_df["raw_neg"] = raw_neg_total
            union_df["sicpm_pos"] = sicpm_pos_total
            union_df["sicpm_neg"] = sicpm_neg_total
            union_df["sicpm_total"] = sicpm_pos_total + sicpm_neg_total
            union_df["raw_total"] = raw_pos_total + raw_neg_total
            union_df["normalization"] = norm_method

            # Union-versus-intersection sensitivity: do conclusions from the union catalog survive keeping only regions every replicate called?
            # Only meaningful with more than one replicate.
            if len(sample_ids) > 1:
                support = np.column_stack([
                    ec.region_supported_by_replicate(union_df, iv) for iv in per_sample_intervals
                ])
                union_df["supported_by_all_replicates"] = support.all(axis=1)
                n_intersection = int(union_df["supported_by_all_replicates"].sum())
            else:
                union_df["supported_by_all_replicates"] = True
                n_intersection = len(union_df)
            union_df["n_contributing_samples"] = len(sample_ids)
            union_df["organism"] = organism
            union_df["dataset"] = dataset_dir
            union_df["condition_role"] = condition_role
            union_df["condition"] = condition
            union_df["timepoint"] = timepoint

            out_path = tabdir / f"{dataset_dir}__{condition_role}.tsv"
            common.atomic_write_csv(union_df, out_path, sep="\t")
            n_union = len(union_df)
            manifest_rows.append({
                "dataset_dir": dataset_dir, "organism": organism,
                "condition_role": condition_role, "condition": condition,
                "timepoint": timepoint, "n_contributing_samples": len(sample_ids),
                "sample_ids": ";".join(sample_ids), "n_enhancers": n_union,
                "n_union_regions": n_union, "n_intersection_regions": n_intersection,
                "intersection_fraction": (n_intersection / n_union) if n_union else float("nan"),
                "table_path": str(out_path.name),
            })
            if len(sample_ids) > 1:
                print(f"    -> {n_union} enhancer regions (union), {n_intersection} "
                      f"({100 * n_intersection / n_union:.0f}%) supported by ALL "
                      f"{len(sample_ids)} replicates", file=sys.stderr)
            else:
                print(f"    -> {n_union} enhancer regions, "
                      f"{len(sample_ids)} contributing sample(s)", file=sys.stderr)

    manifest_out = pd.DataFrame(manifest_rows)
    _, cross_tabdir = common.script_output_dirs(args.outdir, "eclusters_catalog")
    common.atomic_write_csv(manifest_out, cross_tabdir / "catalog_manifest.tsv", sep="\t")
    print(f"\nWrote catalog_manifest.tsv ({len(manifest_out)} rows) to {cross_tabdir}")


if __name__ == "__main__":
    main()
