#!/usr/bin/env python3
"""
enhancer_caller_sensitivity.py -- how much of the enhancer picture is the caller? (published dog catalog, one parameter set for all datasets)

A. dog_threshold_grid, dog_recall_by_signal
   eclusters_published.py shows that TrackTx's divergent-transcription caller recovers about one fifth of the 42,396 published DH82
   enhancers while 70-80% of its calls overlap a published enhancer. Here the caller is run on the DH82 merged baseline and heat shock
   tracks with the auto-calibrated per-bin threshold and with fixed ones (--threshold T --sum-thr 3T), all with --fdr 1.0, and scored
   against the published enhancers: recall by the published enhancers' own signal (reads on the weaker strand in our baseline track),
   precision (share of calls that overlap a published enhancer), and the published clusters (>= 5 enhancers) whose enhancers it finds.
   If recall is high for strong published enhancers and falls only with signal, the gap is sensitivity, not a different definition.
B. common_parameters
   The same detector settings (--fdr 1.0 --nt-window 1000 --merge-gap 150, --threshold auto and 2) on the baseline and treated merged
   tracks of every cohort dataset, so that call numbers differ by data and not by tuning: distal calls (>= 1 kb from a start site),
   calls at promoters (within 1 kb of a start site) per 1,000 annotated start sites, and the share of the dataset's own default catalog
   that the common run recovers.

Inputs : --results-dir, --outdir (tables/cross_species/eclusters_published/ with published/ and published_enhancer_counts.tsv from
         eclusters_published.py), detect_divergent_transcription.py of the pipeline (next to --results-dir)
Outputs: tables/cross_species/enhancer_caller_sensitivity/{dog_threshold_grid,dog_recall_by_signal,common_parameters}.tsv, detector BEDs
"""
import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common
from tracks import transcript_starts

spec = importlib.util.spec_from_file_location("ep", HERE / "eclusters_published.py")
ep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep)

DS = ep.DS
GRID = [None, 1, 2, 3, 5]          # per-bin threshold (reads); None = the pipeline's auto calibration
EXCL = r"^(chr)?(M|MT|Mt|Pt|ChrM|ChrC|chrM|chrC)$"
BINS = [-1, 1, 4, 9, 19, 49, 1e12]
BIN_LABELS = ["0-1", "2-4", "5-9", "10-19", "20-49", "50+"]


def run_detector(det, d, end, atype, bed, threshold):
    t = d / end
    if common.is_fresh(bed, t, det):
        return
    cmd = [sys.executable, str(det), "--sample", d.name, "--pos", str(t / f"{d.name}.{end}.pos.bedgraph"),
           "--neg", str(t / f"{d.name}.{end}.neg.bedgraph"), "--out", str(bed), "--fdr", "1.0", "--balance", "0.0",
           "--nt-window", "1000", "--merge-gap", "150", "--assay-type", atype, *common.pipeline_caller_args(d.parents[1].parent, d.parents[1].name), "--no-report", "--quiet", "--exclude-contigs", EXCL]
    if threshold:
        cmd += ["--threshold", str(threshold), "--sum-thr", str(3 * threshold)]
    subprocess.run(cmd, check=True)


def read_bed(f):
    return pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"], dtype={"chr": str})   # Arabidopsis chromosomes are 1..5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    _, out = common.script_output_dirs(a.outdir, "enhancer_caller_sensitivity")
    pubdir = Path(a.outdir) / "tables" / "cross_species" / "eclusters_published"
    det = Path(a.results_dir).parent / "bin" / "detect_divergent_transcription.py"
    manifest = common.load_datasets_manifest(HERE.parents[1] / "config")

    # A. dog
    cnt = pd.read_csv(pubdir / "published_enhancer_counts.tsv", sep="\t")
    cnt["minstrand"] = cnt[["base_pos", "base_neg"]].min(axis=1)
    cnt["bin"] = pd.cut(cnt["minstrand"], BINS, labels=BIN_LABELS)
    pub_c = pd.read_csv(pubdir / "published" / "SupplementaryData3_eClusters_PROseq.txt", sep="\t")
    spans = pub_c[["chr", "eClusterStart", "eClusterEnd"]].drop_duplicates().rename(columns={"eClusterStart": "start", "eClusterEnd": "end"}).reset_index(drop=True)
    R = Path(a.results_dir) / DS
    tss = transcript_starts(a.results_dir, DS)
    tss_pad = tss.assign(start=tss["start"] - 1000, end=tss["end"] + 1000)
    grid, rec = [], []
    for th in GRID:
        calls = []
        for cond in ("no_heat_shock_0_merged", "heat_shock_30_merged"):
            bed = out / f"dog_{cond}_threshold{th or 'auto'}.bed"
            run_detector(det, R / "03_genome_tracks" / cond, "3p", "proseq", bed, th)
            calls.append(read_bed(bed))
        allc = pd.concat(calls).drop_duplicates().reset_index(drop=True)
        distal = ep.sort_enh(allc[~ep.overlap_flags(allc, tss_pad)])
        hit = ep.overlap_flags(cnt[["chr", "start", "end"]], distal)
        cl = ep.eclusters(distal)
        detected = [hit[(cnt["chr"].to_numpy() == r.chr) & (cnt["start"].to_numpy() < r.end) & (cnt["end"].to_numpy() > r.start)].sum() >= ep.MIN_ENH
                    for r in spans.itertuples()]
        grid.append(dict(threshold=th or "auto", distal_calls=len(distal), recall_all=float(hit.mean()),
                         recall_strong_ge20=float(hit[(cnt["minstrand"] >= 20).to_numpy()].mean()),
                         precision=float(ep.overlap_flags(distal, cnt[["chr", "start", "end"]]).mean()),
                         clusters_before_filter=len(cl), published_clusters_with_5plus_found=float(np.mean(detected))))
        rec.append(pd.DataFrame({"threshold": th or "auto", "bin": BIN_LABELS,
                                 "n_published": [int((cnt["bin"] == b).sum()) for b in BIN_LABELS],
                                 "recall": [float(hit[(cnt["bin"] == b).to_numpy()].mean()) for b in BIN_LABELS]}))
        print(grid[-1], flush=True)
    common.atomic_write_csv(pd.DataFrame(grid), out / "dog_threshold_grid.tsv", sep="\t")
    common.atomic_write_csv(pd.concat(rec), out / "dog_recall_by_signal.tsv", sep="\t")

    # B. one parameter set on every dataset
    rows = []
    for ds, arm, org in common.CROSS_SPECIES_COHORT:
        r = manifest[(manifest["dataset_dir"] == ds) & (manifest["arm_label"].fillna("") == (arm or ""))].iloc[0]
        Rd = Path(a.results_dir) / ds
        end, atype = ("5p", "groseq") if str(r["assay_type"]).upper().startswith("GRO") else ("3p", "proseq")
        tp = str(r["usable_timepoints"]).split(";")[-1]
        dirs = [next(iter((Rd / "03_genome_tracks").glob(f"{c}_{t}_merged")), None) for c, t in ((str(r["baseline_condition"]), "0"), (str(r["treated_condition"]), tp))]
        if any(d is None for d in dirs):
            continue
        n_genes = len(read_bed(next((Rd / "00_references").glob("*/*.tss.bed"))))      # one line per gene
        tss = transcript_starts(a.results_dir, ds)
        tss_pad = tss.assign(start=tss["start"] - 1000, end=tss["end"] + 1000)
        for th in (None, 2):
            calls = []
            for d in dirs:
                bed = out / f"{ds}_{d.name}_threshold{th or 'auto'}.bed"
                run_detector(det, d, end, atype, bed, th)
                calls.append(read_bed(bed))
            allc = pd.concat(calls).drop_duplicates().reset_index(drop=True)
            prom = ep.overlap_flags(allc, tss_pad)
            row = dict(dataset=ds, organism=org, threshold=th or "auto", calls_union=len(allc), distal_calls=int((~prom).sum()),
                       promoter_calls=int(prom.sum()), promoter_calls_per_1000_starts=1000 * prom.sum() / max(n_genes, 1))
            dflt = Path(a.outdir) / "tables" / ds / "eclusters_catalog"
            if dflt.exists():
                own = pd.concat([pd.read_csv(dflt / f"{ds}__{x}.tsv", sep="\t", usecols=["chrom", "start", "end"], dtype={"chrom": str}).rename(columns={"chrom": "chr"})
                                 for x in ("baseline", "stressed")]).drop_duplicates()
                row["own_catalog_calls"] = len(own)
                row["share_of_own_catalog_recovered"] = float(ep.overlap_flags(own, allc).mean())
            rows.append(row)
            print(row, flush=True)
    common.atomic_write_csv(pd.DataFrame(rows), out / "common_parameters.tsv", sep="\t")


if __name__ == "__main__":
    main()
