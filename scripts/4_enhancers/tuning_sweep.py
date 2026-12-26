#!/usr/bin/env python3
"""
tuning_sweep.py -- what the detector settings change. Runs the pipeline's divergent-transcription caller on the merged baseline and
heat shock tracks of the dog and human K562 datasets, one setting changed at a time from the pipeline default, and scores each call set.

usage: tuning_sweep.py --results <pipeline results> --cache <local folder for track copies> [--jobs 6]
Writes results/figure_data/detector_tuning/{sweep.tsv, beds/}.
"""
import argparse
import gzip
import shutil
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figure_data/detector_tuning"
DETECTOR = Path(os.environ.get("TRACKTX_DETECTOR", ROOT.parent / "TrackTx/bin/detect_divergent_transcription.py"))   # default: TrackTx cloned next to this repository
TABLES = ROOT / "results/tables/cross_species"
DATASETS = {"dog": "dog_DH82_GSE274105", "human": "human_K562_GSE89230_2017"}
CONDITIONS = ("no_heat_shock_0_merged", "heat_shock_30_merged")
# pipeline settings of the paper runs
DEFAULT = dict(threshold="auto", fdr=0.7, balance=0.0, nt_window=500, merge_gap=150)
SWEEP = dict(threshold=[2, 5, 10, 25, 50, 100], fdr=[0.05, 0.2, 0.5, 1.0], balance=[0.1, 0.25, 0.5],
             nt_window=[100, 250, 1000], merge_gap=[0, 500])


def settings():
    yield "default", "", dict(DEFAULT)
    for key, values in SWEEP.items():
        for v in values:
            yield key, v, {**DEFAULT, key: v}


def run(job):
    species, cond, key, value, s, pos, neg = job
    bed = OUT / "beds" / f"{species}_{cond}_{key}{value}.bed"
    seconds_file = bed.with_suffix(".seconds")
    if bed.exists() and seconds_file.exists():
        return
    part = bed.with_suffix(".part.bed")
    cmd = [sys.executable, str(DETECTOR), "--sample", cond, "--pos", str(pos), "--neg", str(neg), "--out", str(part),
           "--fdr", str(s["fdr"]), "--balance", str(s["balance"]), "--nt-window", str(s["nt_window"]), "--merge-gap", str(s["merge_gap"]),
           "--bin-gap", "50", "--bg-window", "1000", "--target-peaks", "400000", "--calibration-sum-multiplier", "1.5", "--no-report", "--quiet"]
    if s["threshold"] != "auto":
        cmd += ["--threshold", str(s["threshold"]), "--sum-thr", str(1.5 * s["threshold"])]
    start = time.time()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    seconds_file.write_text(f"{time.time() - start:.1f}\n")
    part.rename(bed)
    print("done", species, cond, key, value, flush=True)


def read_intervals(path):
    return pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"], dtype={"chr": str})


def union(df):
    """Merge overlapping intervals."""
    df = df.sort_values(["chr", "start"]).reset_index(drop=True)
    reach = df.groupby("chr").end.cummax().groupby(df.chr).shift()
    group = ((df.start > reach) | reach.isna()).cumsum()
    return df.groupby(group).agg(chr=("chr", "first"), start=("start", "first"), end=("end", "max")).reset_index(drop=True)


def hits(a, b):
    """For every interval of a: does it overlap any interval of b?"""
    out = np.zeros(len(a), bool)
    by = {c: g.sort_values("start") for c, g in b.groupby("chr")}
    for c, g in a.groupby("chr"):
        if c not in by:
            continue
        s, e = by[c].start.to_numpy(), np.maximum.accumulate(by[c].end.to_numpy())
        i = np.searchsorted(s, g.end.to_numpy(), side="left")        # intervals of b starting before this one ends
        out[a.index.get_indexer(g.index)] = (i > 0) & (e[np.maximum(i - 1, 0)] > g.start.to_numpy())
    return out


def promoter_reads(tss, pos, neg):
    """Sense reads from the annotated start to +250 nt on a 3' end track."""
    out = np.zeros(len(tss))
    for strand, path in (("+", pos), ("-", neg)):
        t = pd.read_csv(path, sep="\t", header=None, names=["chr", "start", "end", "v"], dtype={"chr": str})
        for c, g in tss[tss.strand == strand].groupby("chr"):
            q = t[t.chr == c]
            if not len(q):
                continue
            s = q.start.to_numpy()
            cum = np.concatenate([[0], np.cumsum(np.abs(q.v.to_numpy()))])
            lo = g.start.to_numpy() if strand == "+" else g.start.to_numpy() - 250
            out[g.index] = cum[np.searchsorted(s, lo + 251)] - cum[np.searchsorted(s, lo)]
    return out


def lifted_h3k27ac():
    from pyliftover import LiftOver
    ext = TABLES / "enhancer_external_validation/external"
    lo = LiftOver(str(ext / "hg38ToHs1.over.chain.gz"))
    peaks = read_intervals(ext / "K562_H3K27ac.bed.gz")
    rows = []
    for r in peaks.itertuples():
        a, b = lo.convert_coordinate(r.chr, r.start), lo.convert_coordinate(r.chr, r.end - 1)
        if a and b and a[0][0] == b[0][0]:
            x, y = sorted((a[0][1], b[0][1]))
            if y - x < 3 * (r.end - r.start):
                rows.append((a[0][0], x, y + 1))
    return pd.DataFrame(rows, columns=["chr", "start", "end"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    (OUT / "beds").mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    tracks = {}
    for species, ds in DATASETS.items():
        for cond in CONDITIONS:
            pair = []
            for strand in ("pos", "neg"):
                name = f"{cond}.3p.{strand}.bedgraph"
                dst = cache / f"{species}_{name}"
                if not dst.exists():
                    tmp = dst.with_suffix(".part")
                    shutil.copyfile(Path(a.results) / ds / "03_genome_tracks" / cond / "3p" / name, tmp)
                    tmp.rename(dst)
                pair.append(dst)
            tracks[species, cond] = pair
    print("tracks copied", flush=True)
    jobs = [(sp, c, k, v, s, *tracks[sp, c]) for sp in DATASETS for k, v, s in settings() for c in CONDITIONS]
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(run, jobs))

    published = pd.read_csv(TABLES / "eclusters_published/published_enhancer_counts.tsv", sep="\t", dtype={"chr": str})
    strong_pub = (published[["base_pos", "base_neg"]].min(axis=1) >= 20).to_numpy()
    h3k = lifted_h3k27ac()
    rows = []
    for species, ds in DATASETS.items():
        ref = next((Path(a.results) / ds / "00_references").glob("*/*.tss.bed"))
        tss = pd.read_csv(ref, sep="\t", header=None, usecols=[0, 1, 2, 5], names=["chr", "start", "end", "strand"], dtype={"chr": str})
        near = tss.assign(start=tss.start - 1000, end=tss.end + 1000)
        reads = promoter_reads(tss, *tracks[species, CONDITIONS[0]])
        active = tss[reads >= 20].copy()
        quarter = pd.qcut(reads[reads >= 20], 4, labels=False, duplicates="drop")
        window = active.assign(start=active.start - 500, end=active.end + 500)
        for key, value, _ in settings():
            files = [OUT / "beds" / f"{species}_{c}_{key}{value}.bed" for c in CONDITIONS]
            calls = union(pd.concat([read_intervals(f) for f in files if f.stat().st_size]))
            prom = hits(calls, near)
            distal = calls[~prom].reset_index(drop=True)
            found = hits(window.reset_index(drop=True), calls)
            row = dict(species=species, setting=key, value=value, calls=len(calls), promoter_calls=int(prom.sum()), distal_calls=len(distal),
                       active_promoters=len(active), promoters_found=float(found.mean()),
                       strongest_promoters_found=float(found[quarter == quarter.max()].mean()),
                       weakest_promoters_found=float(found[quarter == 0].mean()),
                       seconds_per_sample=float(np.mean([float(f.with_suffix(".seconds").read_text()) for f in files])))
            if species == "dog":
                pub = published[["chr", "start", "end"]]
                got = hits(pub, distal)
                row.update(distal_supported=float(hits(distal, pub).mean()), evidence="published dog enhancers",
                           evidence_found=float(got.mean()), strong_evidence_found=float(got[strong_pub].mean()))
            else:
                row.update(distal_supported=float(hits(distal, h3k).mean()), evidence="K562 H3K27ac peaks",
                           evidence_found=float(hits(h3k, distal).mean()))
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "sweep.tsv", sep="\t", index=False)
    print(pd.DataFrame(rows).drop(columns="evidence").to_string(index=False))


if __name__ == "__main__":
    main()
