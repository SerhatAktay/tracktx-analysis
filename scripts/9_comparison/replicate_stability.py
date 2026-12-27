#!/usr/bin/env python3
"""Replicate stability and depth ladder, baseline libraries of dog DH82 and K562.
Each replicate library is called on its own by both tools (TrackTx on 3' end tracks made with the pipeline's own bedtools genomecov command; PINTS on the BAM).
Reported per tool and operating point: calls, agreement between the two replicates (share of replicate-1 calls that overlap a replicate-2 call, and the reverse,
centre +-500 nt footprints), and the share of the call set of the merged library (about twice the depth) that one replicate recovers.
usage: replicate_stability.py --species dog|k562   (evaluation env python)  -> results/replicate_<species>.tsv"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("COMPARISON_DIR", ROOT / "results/comparison"))
W = HERE / "work/rep"
BEDTOOLS = "bedtools"
PINTS = os.environ.get("PINTS_CALLER") or shutil.which("pints_caller") or "pints_caller"
DETECTOR = Path(os.environ.get("TRACKTX_DETECTOR", ROOT.parent / "TrackTx/bin/detect_divergent_transcription.py"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_callers as cc            # noqa: E402  (loads tuning_sweep helpers)
ts = cc.ts
TT = {"default": dict(fdr=0.7, thr=3), "threshold2": dict(fdr=0.7, thr=2), "threshold10": dict(fdr=0.7, thr=10), "fdr0.05": dict(fdr=0.05, thr=3)}
TAG = {"dog": ("dog", "dog"), "k562": ("human", "k562")}


def tracks(bam, name):
    out = {}
    for s, extra in (("pos", ""), ("neg", "-scale -1")):
        f = W / f"{name}.3p.{s}.bedgraph"
        t = time.time()
        if not f.exists():
            strand = "+" if s == "pos" else "-"
            subprocess.run(f"{BEDTOOLS} genomecov -ibam {bam} -3 -strand {strand} -bg {extra} | LC_ALL=C sort -k1,1 -k2,2n > {f}", shell=True, check=True)
        out[s] = (f, time.time() - t)
    return out


def tt_calls(name, pos, neg, setting):
    s = TT[setting]; out = W / f"tt_{name}_{setting}.bed"
    cmd = [sys.executable, str(DETECTOR), "--sample", name, "--pos", str(pos), "--neg", str(neg), "--out", str(out), "--fdr", str(s["fdr"]), "--balance", "0.0", "--nt-window", "500",
           "--merge-gap", "150", "--bin-gap", "50", "--bg-window", "1000", "--target-peaks", "400000", "--calibration-sum-multiplier", "1.5", "--no-report", "--quiet",
           "--threshold", str(s["thr"]), "--sum-thr", str(1.5 * s["thr"])]
    t = time.time(); subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL); sec = time.time() - t
    d = pd.read_csv(out, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"], dtype={"chr": str}) if out.stat().st_size else pd.DataFrame(columns=["chr", "start", "end"])
    return d.assign(centre=(d.start + d.end) // 2), sec


def pints_calls(name, bam):
    out = W / f"pints_{name}"
    fs = list(out.glob("p_*_divergent_peaks.bed"))
    sec = np.nan
    if not fs:
        out.mkdir(exist_ok=True); t = time.time()
        subprocess.run([PINTS, "--bam-file", str(bam), "--save-to", str(out), "--file-prefix", "p", "--exp-type", "PROseq", "--thread", "8", "--dont-check-updates"], check=True, capture_output=True)
        sec = time.time() - t; fs = list(out.glob("p_*_divergent_peaks.bed"))
    d = pd.read_csv(fs[0], sep="\t", header=None, names=["chr", "start", "end", "tier", "s1", "s2"], dtype={"chr": str})
    return d.assign(centre=(d.s1 + d.s2) // 2)[["chr", "start", "end", "centre"]], sec


def foot(d):
    if not len(d):
        return pd.DataFrame({"chr": pd.Series(dtype=str), "start": pd.Series(dtype="int64"), "end": pd.Series(dtype="int64")})
    return ts.union(cc.footprint(d.astype({"start": "int64", "end": "int64", "centre": "int64"}), "centre"))


def share(a, b):
    return float(ts.hits(a.reset_index(drop=True), b).mean()) if len(a) else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--species", required=True, choices=list(TAG)); a = ap.parse_args()
    W.mkdir(parents=True, exist_ok=True)
    sp, tag = TAG[a.species]
    sets = {}
    rows = []
    for rep in ("rep1", "rep2"):
        name = f"{tag}_nhs_{rep}"; bam = HERE / f"bams/{name}.bam"
        tr = tracks(bam, name)
        gc = tr["pos"][1] + tr["neg"][1]
        for s in TT:
            d, sec = tt_calls(name, tr["pos"][0], tr["neg"][0], s)
            sets["TrackTx", s, rep] = foot(d); rows.append(dict(tool="TrackTx", point=s, rep=rep, calls=len(sets["TrackTx", s, rep]), caller_seconds=sec, track_seconds=gc))
        d, sec = pints_calls(name, bam)
        sets["PINTS", "default", rep] = foot(d); rows.append(dict(tool="PINTS", point="default", rep=rep, calls=len(sets["PINTS", "default", rep]), caller_seconds=sec, track_seconds=np.nan))
        print(name, "done", flush=True)
    merged = {("TrackTx", s): foot(ts.read_intervals(cc.BEDS / f"{sp}_no_heat_shock_0_merged_{s}.bed").pipe(lambda y: y.assign(centre=(y.start + y.end) // 2))) for s in TT}
    f = list((HERE / "pints" / f"{tag}_nhs/default").glob("p_*_divergent_peaks.bed"))
    if f:
        p = pd.read_csv(f[0], sep="\t", header=None, names=["chr", "start", "end", "tier", "s1", "s2"], dtype={"chr": str}); merged["PINTS", "default"] = foot(p.assign(centre=(p.s1 + p.s2) // 2))
    res = []
    for (tool, point) in {(k[0], k[1]) for k in sets}:
        r1, r2 = sets[tool, point, "rep1"], sets[tool, point, "rep2"]
        row = dict(species=a.species, tool=tool, point=point, rep1_calls=len(r1), rep2_calls=len(r2), rep1_in_rep2=share(r1, r2), rep2_in_rep1=share(r2, r1))
        if (tool, point) in merged:
            m = merged[tool, point]
            row.update(merged_calls=len(m), rep1_recovers_merged=share(m, r1), rep2_recovers_merged=share(m, r2))
        res.append(row)
    out = pd.DataFrame(res).sort_values(["tool", "point"])
    (HERE / "results").mkdir(exist_ok=True)
    out.to_csv(HERE / f"results/replicate_{a.species}.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(HERE / f"results/replicate_{a.species}_timing.tsv", sep="\t", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
