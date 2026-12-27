#!/usr/bin/env python3
"""Cap-defined divergent initiation sites in K562 from public GRO-cap (Core et al. 2014, GSE60456, sample GSM1480321, with TAP).

An independent assay (5' cap of the RNA, not the 3' end of nascent RNA), so neither TrackTx nor PINTS sees these reads.
Cap reads (1 nt, per strand) are clustered when within 30 nt; a site is a minus-strand cluster upstream of a plus-strand cluster, summits at most
400 nt apart. Summits are lifted hg19 -> hg38 -> hs1 (CHM13v2). Writes evidence/k562_cap_pairs_hs1.bed (chr, start, end, min_reads, max_reads).
"""
import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
from pyliftover import LiftOver

ROOT = Path(__file__).resolve().parents[2]
EV = Path(os.environ.get("COMPARISON_DIR", ROOT / "results/comparison")) / "evidence"
CHAIN2 = ROOT / "results/tables/cross_species/enhancer_external_validation/external/hg38ToHs1.over.chain.gz"
CLUSTER_GAP, MAX_SPAN, MIN_READS = 30, 400, 5
lo1, lo2 = LiftOver(str(EV / "hg19ToHg38.over.chain.gz")), LiftOver(str(CHAIN2))


def lift(c, p):
    a = lo1.convert_coordinate(c, p)
    if not a:
        return None
    b = lo2.convert_coordinate(a[0][0], a[0][1])
    return (b[0][0], b[0][1]) if b else None


def clusters(strand):
    bw = pyBigWig.open(str(EV / f"GSM1480321_K562_GROcap_wTAP_{strand}.bigWig"))
    out = {}
    for c in bw.chroms():
        iv = bw.intervals(c) or []
        if not iv:
            continue
        pos = np.array([x[0] for x in iv]); val = np.abs(np.array([x[2] for x in iv]))
        new = np.r_[True, np.diff(pos) > CLUSTER_GAP]
        grp = np.cumsum(new) - 1
        n = grp[-1] + 1
        tot = np.bincount(grp, weights=val, minlength=n)
        summit = np.array([pos[grp == g][np.argmax(val[grp == g])] for g in range(n)])
        keep = tot >= MIN_READS
        out[c] = (summit[keep], tot[keep])
    return out


plus, minus = clusters("plus"), clusters("minus")
rows = []
for c in plus.keys() & minus.keys():
    ps, pt = plus[c]; ms, mt = minus[c]
    i = np.searchsorted(ps, ms, side="left")                      # nearest plus summit at or after each minus summit
    for k, m in enumerate(ms):
        j = i[k]
        while j < len(ps) and ps[j] - m <= MAX_SPAN:
            if ps[j] > m:
                a, b = lift(c, int(m)), lift(c, int(ps[j]))
                if a and b and a[0] == b[0] and a[1] < b[1] and b[1] - a[1] <= 2 * MAX_SPAN:
                    rows.append((a[0], a[1], b[1], min(mt[k], pt[j]), max(mt[k], pt[j])))
            j += 1
d = pd.DataFrame(rows, columns=["chr", "start", "end", "min_reads", "max_reads"]).sort_values(["chr", "start"])
d = d.sort_values("min_reads", ascending=False).drop_duplicates(["chr", "start"]).drop_duplicates(["chr", "end"]).sort_values(["chr", "start"])   # one partner per cluster
d.to_csv(EV / "k562_cap_pairs_hs1.bed", sep="\t", header=False, index=False)
print(len(d), "cap pairs;", (d.min_reads >= 20).sum(), "with at least 20 reads on both strands")
