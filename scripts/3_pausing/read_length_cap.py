#!/usr/bin/env python3
"""
read_length_cap.py -- does the pause distance from a data-defined +1 depend on read length?

The pause (strongest 3' end) is the Pol II active site and does not depend on read length. The +1 (strongest 5' end within 300 nt of
the annotated start) is the RNA start only for RNAs shorter than the read, and the strongest short 5' end can come from fragments of
pause-sized RNAs. For every animal dataset the +1 is re-called from 5' ends of RNAs of at most CAP nt only (CAP = 25, 35, 50, no cap):
single-end reads by aligned length, paired-end by fragment length of mate 1 (the mate that starts at the RNA 5' end). The pause call is
the one of gene_calls.py. If the +1 were the RNA start the distance would not move with CAP; it does.

Inputs : data/<dataset>/calls_genes.tsv.gz (gene_calls.py), merged baseline BAM (samtools on PATH)
Outputs: data/read_length_cap.tsv  (dataset, layout, rna_len_cap, n_genes, median, mode of pause distance in nt)
"""
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana
import short5

CIG = re.compile(r"(\d+)([MDN=X])")
CAPS = (25, 35, 50, None)
WIN = 300


def aligned_len(cigar):
    return sum(int(n) for n, _ in CIG.findall(cigar))


def mode2(x):
    h, e = np.histogram(x, bins=np.arange(0.5, 151.5, 2))
    return int(e[np.argmax(h)] + 1)


def five_prime_ends(bam, g, umi=False):
    """{(chrom, strand): array of (5' end position, RNA length)} for reads near the genes' starts, from samtools."""
    with tempfile.NamedTemporaryFile("w", suffix=".bed") as bed:
        for r in g.itertuples():
            bed.write(f"{r.chr}\t{max(0, int(r.tss) - WIN - 1)}\t{int(r.tss) + WIN + 2}\n")
        bed.flush()
        out = subprocess.run(["samtools", "view", "-F", "4", "-q", "10", "-L", bed.name, str(bam)], capture_output=True, text=True, check=True).stdout
    five, paired = defaultdict(list), False
    for line in out.split("\n"):
        if not line:
            continue
        f = line.split("\t")
        flag = int(f[1])
        n = aligned_len(f[5])
        if flag & 1:
            paired = True
            if not flag & 64 or int(f[8]) == 0:
                continue
            length = abs(int(f[8]))
        else:
            length = n
        rev = bool(flag & 16)
        pos = int(f[3]) - 1
        five[(f[2], "-" if rev else "+")].append((pos + n - 1 if rev else pos, length) + ((f[0].rsplit("_", 1)[1],) if umi else ()))
    return {k: np.array(v, dtype=object if umi else None) for k, v in five.items()}, paired


def main():
    rows = []
    for s in ana.samples():
        ds = s["dataset"]
        if ana.signal_end(ds) != "3p":
            continue
        bam = short5.baseline_bam(ana.RES / ds, s["baseline"])
        umi = ds in short5.UMI_DATASETS
        g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
        g = g[g["pause"].notna()]
        five, paired = five_prime_ends(bam, g, umi)
        for cap in CAPS:
            if cap is None and ds in short5.FIVE_MAXLEN:      # full-length reads give a false +1 here (lib/short5)
                continue
            dd = []
            for r in g.itertuples():
                a = five.get((r.chr, r.strand))
                if a is None:
                    continue
                t = int(r.tss)
                m = a[((np.abs(a[:, 0] - t) <= WIN) & (a[:, 1] <= (cap or 10 ** 9))).astype(bool)]
                if len(m) < 3:
                    continue
                if umi:                                           # molecules, not reads, as in gene_calls.py
                    tags = defaultdict(Counter)
                    for p_, _, u in m:
                        tags[p_][u] += 1
                    pos = np.array(sorted(tags))
                    cnt = np.array([short5.molecules(tags[p_]) for p_ in pos])
                else:
                    pos, cnt = np.unique(m[:, 0], return_counts=True)
                if cnt.max() < 3:
                    continue
                d = (r.pause - pos[cnt.argmax()]) * (1 if r.strand == "+" else -1)
                if 1 <= d <= 150:
                    dd.append(d)
            dd = np.array(dd)
            rows.append(dict(dataset=ds, layout="PE" if paired else "SE", rna_len_cap=cap if cap else "none", n_genes=len(dd),
                             median=float(np.median(dd)) if len(dd) else np.nan, mode=mode2(dd) if len(dd) else np.nan))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ana.DATA / "read_length_cap.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
