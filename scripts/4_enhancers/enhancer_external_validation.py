#!/usr/bin/env python3
"""
enhancer_external_validation.py -- do the divergent-transcription calls fall on independent enhancer evidence?

Calls: the depth-matched distal calls of enhancer_depth_matched.py (baseline and heat shock union, >= 1 kb from every start site) at
per-bin thresholds 2 and 3. External evidence, distal only (>= 1 kb from a start site):
  K562 (hs1)   ENCODE H3K27ac ChIP-seq replicated peaks, GRCh38 (ENCSR000AKP, ENCFF038DDS), lifted hg38 -> hs1 (UCSC chain)
  MEF (mm10)   ENCODE H3K27ac ChIP-seq replicated peaks of embryonic fibroblasts, mm10 (ENCSR000CDI, ENCFF390HXG)
  S2 (dm6)     STARR-seq enhancer peaks of S2 cells, replicates 1 and 2 (Arnold et al. 2013, GEO GSE40739; summit +-250 nt) and DHS peaks of
               S2 cells (summit +-150 nt), lifted dm3 -> dm6
  DH82         the published enhancer catalog is scored in enhancer_depth_matched.py (recall by signal, precision)
Per dataset, threshold and evidence set:
  overlap          share of distal calls overlapping the evidence, and the share of distance-matched random regions overlapping it (calls
                   shuffled over the genome outside +-1 kb of start sites, 5 shuffles); the ratio is the enrichment
  recall           share of the distal evidence regions overlapped by a call, in quartiles of the evidence signal
Evidence is a tissue-level proxy (H3K27ac marks active promoters and enhancers; STARR-seq tests activity of a fragment), not a
validation of every call.

Inputs : --outdir (tables/cross_species/enhancer_depth_matched/*.bed), --results-dir (start sites, genome sizes); downloads on first run
Outputs: tables/cross_species/enhancer_external_validation/{external_validation,external_recall_by_strength}.tsv, external/ (inputs)
"""
import argparse
import importlib.util
import io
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

GEO = "https://www.ncbi.nlm.nih.gov/geo/download/?acc={a}&format=file&file={f}"
EVID = {  # name -> (dataset, url, local name, chain)
    "K562 H3K27ac": ("human_K562_GSE89230_2017", "https://www.encodeproject.org/files/ENCFF038DDS/@@download/ENCFF038DDS.bed.gz", "K562_H3K27ac.bed.gz", "hg38ToHs1"),
    "MEF H3K27ac": ("mouse_MEF_GSE183243", "https://www.encodeproject.org/files/ENCFF390HXG/@@download/ENCFF390HXG.bed.gz", "MEF_H3K27ac.bed.gz", None),
}
S2 = {"S2 STARR-seq rep1": ("GSM1000400", "GSM1000400%5FS2%5FSTARRseq%5Frep1%2Epeaks%2Etxt%2Egz", 250),
      "S2 STARR-seq rep2": ("GSM1000401", "GSM1000401%5FS2%5FSTARRseq%5Frep2%2Epeaks%2Etxt%2Egz", 250),
      "S2 DHS rep1": ("GSM1000406", "GSM1000406%5FS2%5FDHSseq%5Frep1%2Epeaks%2Etxt%2Egz", 150)}
CHAIN = {"hg38ToHs1": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHs1.over.chain.gz",
         "dm3ToDm6": "https://hgdownload.soe.ucsc.edu/goldenPath/dm3/liftOver/dm3ToDm6.over.chain.gz"}
THRESHOLDS = ("2", "3")
N_SHUFFLE = 5


def curl(url, dest):
    if not dest.exists():
        subprocess.run(["curl", "-sS", "-L", "-m", "300", "-o", str(dest), url], check=True)


def lift(df, chain, tmp):
    """df: chr, start, end, strength -> lifted frame (liftOver on BED4, unmapped dropped)."""
    src, dst, un = Path(tmp) / "in.bed", Path(tmp) / "out.bed", Path(tmp) / "un.bed"
    df.assign(name=np.arange(len(df)))[["chr", "start", "end", "name"]].to_csv(src, sep="\t", header=False, index=False)
    subprocess.run(["liftOver", str(src), str(chain), str(dst), str(un)], check=True, capture_output=True)
    m = pd.read_csv(dst, sep="\t", header=None, names=["chr", "start", "end", "name"])
    return pd.DataFrame({"chr": m["chr"], "start": m["start"], "end": m["end"], "strength": df["strength"].to_numpy()[m["name"].to_numpy()]})


def load_evidence(ext, tmp):
    out = {}
    for name, (ds, url, fn, chain) in EVID.items():
        curl(url, ext / fn)
        d = pd.read_csv(ext / fn, sep="\t", header=None, usecols=[0, 1, 2, 6], names=["chr", "start", "end", "strength"], compression="gzip")
        if chain:
            curl(CHAIN[chain], ext / f"{chain}.over.chain.gz")
            d = lift(d, ext / f"{chain}.over.chain.gz", tmp)
        out[name] = (ds, d)
    curl(CHAIN["dm3ToDm6"], ext / "dm3ToDm6.over.chain.gz")
    fly = "drosophila_S2Rplus_GSE244231"
    s2 = {}
    for name, (acc, f, half) in S2.items():
        curl(GEO.format(a=acc, f=f), ext / f"{acc}.txt.gz")
        if "DHS" in name:      # MACS 1.4 peak table: comment header, then chr, start, end, length, summit, tags, -10*log10(P), fold, FDR
            m = pd.read_csv(ext / f"{acc}.txt.gz", sep="\t", comment="#", compression="gzip").dropna(how="all")
            d = pd.DataFrame({"chr": m.iloc[:, 0], "start": m.iloc[:, 1], "end": m.iloc[:, 2], "strength": m.iloc[:, 6]})
        else:                  # STARR-seq: chr, summit position, score, P
            d = pd.read_csv(ext / f"{acc}.txt.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "pos", "strength"], compression="gzip")
            d = pd.DataFrame({"chr": d["chr"], "start": d["pos"] - half, "end": d["pos"] + half, "strength": d["strength"]})
        s2[name] = lift(d, ext / "dm3ToDm6.over.chain.gz", tmp)
    s2["S2 STARR-seq union"] = pd.concat([s2["S2 STARR-seq rep1"], s2["S2 STARR-seq rep2"]]).sort_values(["chr", "start"]).reset_index(drop=True)
    for name, d in s2.items():
        out[name] = (fly, d)
    return out


def bedtools_shuffle(calls, sizes, excl, seed, tmp):
    a, b = Path(tmp) / "calls.bed", Path(tmp) / "excl.bed"
    calls.to_csv(a, sep="\t", header=False, index=False)
    excl.sort_values(["chr", "start"]).to_csv(b, sep="\t", header=False, index=False)
    r = subprocess.run(["bedtools", "shuffle", "-i", str(a), "-g", str(sizes), "-excl", str(b), "-seed", str(seed), "-noOverlapping"],
                       capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(r), sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    _, out = common.script_output_dirs(a.outdir, "enhancer_external_validation")
    ext = out / "external"
    ext.mkdir(exist_ok=True)
    dm = Path(a.outdir) / "tables" / "cross_species" / "enhancer_depth_matched"
    rows, rec = [], []
    with tempfile.TemporaryDirectory() as tmp:
        evidence = load_evidence(ext, tmp)
        for name, (ds, ev) in evidence.items():
            Rd = Path(a.results_dir) / ds
            tss_file = next((Rd / "00_references").glob("*/*.tss.bed"))
            tss = transcript_starts(a.results_dir, ds)
            pad = tss.assign(start=(tss["start"] - 1000).clip(lower=0), end=tss["end"] + 1000)
            build = tss_file.name.split(".")[0]          # hs1.tss.bed -> hs1: genome sizes sit with the reference in the pipeline assets
            ref = Path(a.results_dir).parent / "assets" / "references" / build
            sizes = next(iter(list(ref.glob("*.genome.sizes")) + list(ref.glob("*.fa.fai"))))
            ev = ev[~ep.overlap_flags(ev, pad)].reset_index(drop=True)
            ev = ev[ev["chr"].isin(set(tss["chr"]))].reset_index(drop=True)
            for th in THRESHOLDS:
                calls = pd.concat([pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"])
                                   for f in sorted(dm.glob(f"{ds}_*_thr{th}.bed"))]).drop_duplicates().reset_index(drop=True)
                calls = calls[~ep.overlap_flags(calls, pad)].reset_index(drop=True)
                obs = float(ep.overlap_flags(calls, ev).mean())
                null = [float(ep.overlap_flags(bedtools_shuffle(calls, sizes, pad, seed, tmp), ev).mean()) for seed in range(N_SHUFFLE)]
                hit = ep.overlap_flags(ev, calls)
                rows.append(dict(evidence=name, dataset=ds, threshold=th, distal_calls=len(calls), evidence_regions=len(ev), calls_overlapping=obs,
                                 matched_random_overlapping=float(np.mean(null)), enrichment=obs / max(float(np.mean(null)), 1e-9),
                                 evidence_recall=float(hit.mean())))
                q = pd.qcut(ev["strength"], 4, labels=["Q1 weakest", "Q2", "Q3", "Q4 strongest"], duplicates="drop")
                for lab in q.cat.categories:
                    rec.append(dict(evidence=name, dataset=ds, threshold=th, quartile=lab, n_regions=int((q == lab).sum()), recall=float(hit[(q == lab).to_numpy()].mean())))
                print(rows[-1], flush=True)
    common.atomic_write_csv(pd.DataFrame(rows), out / "external_validation.tsv", sep="\t")
    common.atomic_write_csv(pd.DataFrame(rec), out / "external_recall_by_strength.tsv", sep="\t")


if __name__ == "__main__":
    main()
