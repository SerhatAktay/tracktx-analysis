#!/usr/bin/env python3
"""
ecluster_boundaries.py -- does a CTCF site between two enhancers weaken their shared heat shock response? (K562 and mouse fibroblasts)

Pairs of enhancers that do not lie in the same gene, by centre distance, split by whether a CTCF peak lies between them and whether the start of an
expressed gene does (all four combinations). CTCF: ENCODE IDR thresholded peaks, K562 ENCFF362OPG (GRCh38, lifted to hs1 with the UCSC chain) and
embryonic fibroblast ENCFF991ENC (mm10); files and chain in data/ecluster_biology/external/ (https://www.encodeproject.org/files/<accession>/).
Also the difference of the rank correlation with minus without a CTCF peak, among pairs without a gene start between them.
Needs the enhancer tables of ecluster_biology.py. Outputs data/ecluster_biology/ctcf_boundary.tsv
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import importlib.util
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import ana

spec = importlib.util.spec_from_file_location("e42", HERE / "ecluster_biology.py")
e42 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e42)
EXT = e42.OUT / "external"
SETS = {"human": ("ENCFF362OPG", "hg38ToHs1.over.chain.gz"), "mouse": ("ENCFF991ENC", None)}


def peaks(acc, chain):
    d = pd.read_csv(EXT / f"{acc}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"])
    if chain:
        with tempfile.TemporaryDirectory() as t:
            d.to_csv(f"{t}/in.bed", sep="\t", header=False, index=False)
            subprocess.run(["liftOver", f"{t}/in.bed", str(EXT / chain), f"{t}/out.bed", f"{t}/un.bed"], check=True, capture_output=True)
            d = pd.read_csv(f"{t}/out.bed", sep="\t", header=None, names=["chr", "start", "end"])
    d["mid"] = (d.start + d.end) // 2
    return d


def main():
    rng = np.random.default_rng(0)
    rows = []
    for sp, (acc, chain) in SETS.items():
        e = pd.read_csv(e42.OUT / f"enh_{sp}.tsv", sep="\t", dtype={"chr": str}).fillna({"host": ""})
        ct = peaks(acc, chain)
        s = e42.sample(sp)
        _, de = ana.gene_classes(s["dataset"], ana.hs_minutes(s))
        _, g = ana.genes_for(s["dataset"])
        g = g[g.gene_id.isin(de.index[de.log2FoldChange.notna()])]
        mid, ch, host = e.mid.to_numpy(), e.chr.to_numpy().astype(str), e.host.to_numpy()
        P = e42.all_pairs(mid, ch, mid, ch, 100000, True)
        i, j, d = P[:, 0], P[:, 1], P[:, 2]
        a, b = np.minimum(mid[i], mid[j]), np.maximum(mid[i], mid[j])

        def between(chrs, pos):
            n = np.zeros(len(d), int)
            for c in np.unique(chrs):
                t = np.sort(pos[chrs == c])
                k = ch[i] == c
                n[k] = np.searchsorted(t, b[k]) - np.searchsorted(t, a[k], side="right")
            return n > 0

        hasc = between(ct.chr.to_numpy().astype(str), ct.mid.to_numpy())
        hasg = between(g.chr.to_numpy().astype(str), g.tss.to_numpy())
        nohost = ~((host[i] != "") & (host[i] == host[j]))
        R = e42.ranked(e.log2FoldChange)
        for lo, hi in ((2000, 5000), (5000, 12500), (12500, 25000), (25000, 50000), (50000, 100000)):
            inbin = (d > lo) & (d <= hi) & nohost
            got = {}
            for c in (False, True):
                for gs in (False, True):
                    k = inbin & (hasc == c) & (hasg == gs)
                    if k.sum() < 60:
                        continue
                    r, rlo, rhi = e42.corr_ci(R[i[k]], R[j[k]], i[k], rng, n=1000)
                    got[(c, gs)] = (r, k)
                    rows.append(dict(species=sp, lo_kb=lo / 1000, hi_kb=hi / 1000, ctcf_between=c, gene_start_between=gs, n=int(k.sum()),
                                     median_distance=float(np.median(d[k])), r=r, r_lo=rlo, r_hi=rhi))
            if (False, False) in got and (True, False) in got:
                bs = []
                for _ in range(1000):
                    v = []
                    for key in ((True, False), (False, False)):
                        idx = np.flatnonzero(got[key][1])
                        idx = idx[rng.integers(0, len(idx), len(idx))]
                        v.append(np.corrcoef(R[i[idx]], R[j[idx]])[0, 1])
                    bs.append(v[0] - v[1])
                rows.append(dict(species=sp, lo_kb=lo / 1000, hi_kb=hi / 1000, ctcf_between="difference (CTCF minus none)", gene_start_between=False,
                                 r=got[(True, False)][0] - got[(False, False)][0], r_lo=float(np.percentile(bs, 2.5)), r_hi=float(np.percentile(bs, 97.5))))
    t = pd.DataFrame(rows)
    t.to_csv(e42.OUT / "ctcf_boundary.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
