#!/usr/bin/env python3
"""Distal calls against H3K27ac peaks in human (K562), mouse (MEF) and fly (S2), one method for all three.

Calls: the depth-matched distal calls (threshold 2 reads, baseline and heat shock) of tracktx-analysis. Peaks: ENCODE replicated peaks
(K562 ENCFF038DDS lifted to hs1; MEF ENCFF390HXG), and for S2 cells the wild-type H3K27ac MACS peaks of GEO GSM1017404 (GSE41440,
one replicate has a peak table; fold enrichment above 5, as in that study), lifted dm3 to dm6. Random regions: calls of the same
lengths placed over the genome outside 1 kb of annotated starts, 5 times.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import pyliftover

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", required=True, type=Path)
ap.add_argument("--analysis", default=Path(__file__).resolve().parents[2], type=Path)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(a.analysis / "scripts/lib"))
from tracks import transcript_starts  # noqa: E402

T = ROOT / "results/tables/cross_species"
EXT = T / "enhancer_external_validation/external"
OUT = ROOT / "results/figure_data/external_h3k27ac"
FLY = OUT / "GSM1017404_WT_H3K27ac_1_peaks.tab.gz"
FLY_URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM1017nnn/GSM1017404/suppl/GSM1017404_WT_H3K27ac_1_peaks.tab.gz"
OUT.mkdir(parents=True, exist_ok=True)
if not FLY.exists():
    import urllib.request
    urllib.request.urlretrieve(FLY_URL, FLY)


def lift(d, chain):
    lo = pyliftover.LiftOver(str(EXT / chain))
    rows = []
    for r in d.itertuples():
        x, y = lo.convert_coordinate(r.chr, int(r.start)), lo.convert_coordinate(r.chr, int(r.end) - 1)
        if x and y and x[0][0] == y[0][0] and abs(abs(y[0][1] - x[0][1]) - (r.end - 1 - r.start)) < 0.05 * (r.end - r.start) + 50:
            s, e = sorted((x[0][1], y[0][1]))
            rows.append((x[0][0], s, e + 1, r.strength))
    return pd.DataFrame(rows, columns=["chr", "start", "end", "strength"])


def encode(name):
    return pd.read_csv(EXT / name, sep="\t", header=None, usecols=[0, 1, 2, 6], names=["chr", "start", "end", "strength"])


def merged(d):
    out = {}
    for c, g in d.sort_values("start").groupby("chr"):
        s, e = g.start.to_numpy(), np.maximum.accumulate(g.end.to_numpy())
        new = np.r_[True, s[1:] > e[:-1]]
        out[c] = (s[new], np.maximum.reduceat(g.end.to_numpy(), np.flatnonzero(new)))
    return out


def overlaps(d, other):
    idx, flag = merged(other), np.zeros(len(d), bool)
    chrom, start, end = d.chr.to_numpy(), d.start.to_numpy(), d.end.to_numpy()
    for c, (s, e) in idx.items():
        m = np.flatnonzero(chrom == c)
        i = np.searchsorted(s, end[m], side="left") - 1
        flag[m] = (i >= 0) & (e[np.maximum(i, 0)] > start[m])
    return flag


def random_regions(calls, sizes, excl, rng):
    lengths = (calls.end - calls.start).to_numpy()
    names, p = sizes.chr.to_numpy(), sizes["size"].to_numpy() / sizes["size"].sum()
    limit = dict(zip(sizes.chr, sizes["size"]))
    out, todo = [], np.arange(len(lengths))
    while todo.size:
        c = rng.choice(names, todo.size, p=p)
        room = np.array([limit[x] for x in c]) - lengths[todo]
        s = (rng.random(todo.size) * np.maximum(room, 1)).astype(np.int64)
        d = pd.DataFrame({"chr": c, "start": s, "end": s + lengths[todo]})
        ok = (room > 0) & ~overlaps(d, excl)
        out.append(d[ok])
        todo = todo[~ok]
    return pd.concat(out, ignore_index=True)


fly = pd.read_csv(FLY, sep="\t")
fly = fly[fly.fold_enrichment > 5].rename(columns={"fold_enrichment": "strength"})[["chr", "start", "end", "strength"]]
SETS = [("Human", "human_K562_GSE89230_2017", lift(encode("K562_H3K27ac.bed.gz"), "hg38ToHs1.over.chain.gz")),
        ("Mouse", "mouse_MEF_GSE183243", encode("MEF_H3K27ac.bed.gz")),
        ("Fly", "drosophila_S2Rplus_GSE244231", lift(fly, "dm3ToDm6.over.chain.gz"))]
rows, rec = [], []
for species, ds, ev in SETS:
    tss = transcript_starts(a.results, ds)
    pad = tss.assign(start=(tss.start - 1000).clip(lower=0), end=tss.end + 1000)
    bw = pyBigWig.open(str(next((a.results / ds / "03_genome_tracks").glob("*/3p/*.3p.pos.bw"))))   # chromosome sizes from a track header
    sizes = pd.DataFrame(list(bw.chroms().items()), columns=["chr", "size"])
    ev = ev[~overlaps(ev, pad)]
    ev = ev[ev.chr.isin(set(tss.chr))].reset_index(drop=True)
    calls = pd.concat([pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"])
                       for f in sorted((T / "enhancer_depth_matched").glob(f"{ds}_*_thr2.bed"))]).drop_duplicates().reset_index(drop=True)
    calls = calls[~overlaps(calls, pad)].reset_index(drop=True)
    obs = overlaps(calls, ev).mean()
    rng = np.random.default_rng(1)
    null = np.mean([overlaps(random_regions(calls, sizes, pad, rng), ev).mean() for _ in range(5)])
    hit = overlaps(ev, calls)
    rows.append(dict(species=species, distal_calls=len(calls), peaks=len(ev), overlapping=obs, random=null, enrichment=obs / null, recall=hit.mean()))
    q = pd.qcut(ev.strength.rank(method="first"), 4, labels=False)
    rec += [dict(species=species, quarter=i + 1, recall=hit[(q == i).to_numpy()].mean()) for i in range(4)]
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT / "overlap.tsv", sep="\t", index=False)
pd.DataFrame(rec).to_csv(OUT / "recall_by_strength.tsv", sep="\t", index=False)
