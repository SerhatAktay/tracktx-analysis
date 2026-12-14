#!/usr/bin/env python3
"""
enhancer_depth_matched.py -- do the enhancer calls of the datasets differ by biology or by sequencing depth?

enhancer_caller_sensitivity.py shows that with one parameter set the number of distal calls follows depth (dog 52k, mouse 47k, K562 29k,
Drosophila 3.8k, Arabidopsis 1.2k at a 2-read threshold). Here every merged baseline and heat shock track of the animal datasets and
Arabidopsis is thinned to the same number of 3' end reads (GRO-seq: 5' end reads), by binomial thinning of every single-nucleotide
count (p = target / total, seed fixed), and the same caller runs on the thinned tracks (--fdr 1.0 --nt-window 1000 --merge-gap 150,
per-bin threshold auto, 2 and 3 reads). Per dataset and threshold: distal calls (>= 1 kb from a start site), calls at start sites per
1,000 starts, and for DH82 the recall of the published enhancers by their own signal and the precision against them.

Inputs : --results-dir, --outdir (tables/cross_species/eclusters_published/ from eclusters_published.py)
Outputs: tables/cross_species/enhancer_depth_matched/{depth_matched_calls,depth_matched_dog_recall}.tsv and the detector BEDs
         <dataset>_<condition>_thr<T>.bed (thinned tracks are temporary)
"""
import argparse
import importlib.util
import subprocess
import sys
import tempfile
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

TARGET = 24_000_000          # reads per condition: just under the Drosophila baseline (24.7 M), the shallowest track
THRESHOLDS = (None, 2, 3)
EXCL = r"^(chr)?(M|MT|Mt|Pt|ChrM|ChrC|chrM|chrC)$"
BINS = [-1, 1, 4, 9, 19, 49, 1e12]
BIN_LABELS = ["0-1", "2-4", "5-9", "10-19", "20-49", "50+"]


def load_bedgraph(src):
    return pd.read_csv(src, sep="\t", header=None, names=["chr", "start", "end", "v"], dtype={"chr": str})


def total_reads(d):
    return float((np.abs(d["v"]) * (d["end"] - d["start"])).sum())


def thin(d, dst, p, rng):
    """Binomially thin the counts of a bedGraph frame (value sign kept) and write it."""
    k = rng.binomial(np.rint(np.abs(d["v"].to_numpy())).astype(np.int64), p)
    out = d.assign(v=np.sign(d["v"].to_numpy()) * k)[k > 0]
    out.to_csv(dst, sep="\t", header=False, index=False)


def read_bed(f):
    return pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"], dtype={"chr": str})   # Arabidopsis chromosomes are 1..5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--target", type=int, default=TARGET)
    a = ap.parse_args()
    _, out = common.script_output_dirs(a.outdir, "enhancer_depth_matched")
    pubdir = Path(a.outdir) / "tables" / "cross_species" / "eclusters_published"
    det = Path(a.results_dir).parent / "bin" / "detect_divergent_transcription.py"
    manifest = common.load_datasets_manifest(HERE.parents[1] / "config")
    rng = np.random.default_rng(1)      # one shared stream: published values need an empty output folder (cached tracks skip their draws)
    cnt = pd.read_csv(pubdir / "published_enhancer_counts.tsv", sep="\t")
    cnt["minstrand"] = cnt[["base_pos", "base_neg"]].min(axis=1)
    cnt["bin"] = pd.cut(cnt["minstrand"], BINS, labels=BIN_LABELS)
    rows, rec = [], []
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
        gs = next(iter(list((Rd / "00_references").glob("*/*.sizes")) + list((Rd / "00_references").glob("*/*.fai"))), None)
        calls = {th: [] for th in THRESHOLDS}
        for d in dirs:
            t = d / end
            beds = {th: out / f"{ds}_{d.name}_thr{th or 'auto'}.bed" for th in THRESHOLDS}
            if all(common.is_fresh(b, t, det) for b in beds.values()):          # cached: no need to thin again
                for th, b in beds.items():
                    calls[th].append(read_bed(b))
                continue
            bg = {s: load_bedgraph(t / f"{d.name}.{end}.{s}.bedgraph") for s in ("pos", "neg")}
            tot = sum(total_reads(x) for x in bg.values())
            p = min(1.0, a.target / tot)
            print(f"{ds} {d.name}: {tot / 1e6:.1f} M reads, thinning p = {p:.3f}", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                for s in ("pos", "neg"):
                    thin(bg[s], Path(tmp) / f"{s}.bedgraph", p, rng)
                for th in THRESHOLDS:
                    bed = out / f"{ds}_{d.name}_thr{th or 'auto'}.bed"
                    cmd = [sys.executable, str(det), "--sample", d.name, "--pos", str(Path(tmp) / "pos.bedgraph"), "--neg", str(Path(tmp) / "neg.bedgraph"),
                           "--out", str(bed), "--fdr", "1.0", "--balance", "0.0", "--nt-window", "1000", "--merge-gap", "150", "--assay-type", atype,
                           *common.pipeline_caller_args(a.results_dir, ds), "--no-report", "--quiet", "--exclude-contigs", EXCL]
                    if th:
                        cmd += ["--threshold", str(th), "--sum-thr", str(3 * th)]
                    if gs:
                        cmd += ["--genome-sizes", str(gs)]
                    subprocess.run(cmd, check=True)
                    calls[th].append(read_bed(bed))
        for th in THRESHOLDS:
            allc = pd.concat(calls[th]).drop_duplicates().reset_index(drop=True)
            prom = ep.overlap_flags(allc, tss_pad)
            row = dict(dataset=ds, organism=org, threshold=th or "auto", reads_per_condition=a.target, calls_union=len(allc),
                       distal_calls=int((~prom).sum()), promoter_calls=int(prom.sum()), promoter_calls_per_1000_starts=1000 * prom.sum() / max(n_genes, 1))
            if ds == ep.DS:
                distal = ep.sort_enh(allc[~prom])
                hit = ep.overlap_flags(cnt[["chr", "start", "end"]], distal)
                row.update(recall_all=float(hit.mean()), recall_strong_ge20=float(hit[(cnt["minstrand"] >= 20).to_numpy()].mean()),
                           precision=float(ep.overlap_flags(distal, cnt[["chr", "start", "end"]]).mean()))
                rec.append(pd.DataFrame({"threshold": th or "auto", "bin": BIN_LABELS, "n_published": [int((cnt["bin"] == b).sum()) for b in BIN_LABELS],
                                         "recall": [float(hit[(cnt["bin"] == b).to_numpy()].mean()) for b in BIN_LABELS]}))
            rows.append(row)
            print(row, flush=True)
    common.atomic_write_csv(pd.DataFrame(rows), out / "depth_matched_calls.tsv", sep="\t")
    if rec:
        common.atomic_write_csv(pd.concat(rec), out / "depth_matched_dog_recall.tsv", sep="\t")


if __name__ == "__main__":
    main()
