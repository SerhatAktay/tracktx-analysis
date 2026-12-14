#!/usr/bin/env python3
"""
base_by_read_count.py -- is the 3' base at the pause explained by the read count of the position, as in the middle of gene bodies?

In the middle of a long gene Pol II moves at a steady rate, so the 3' ends there show what the run-on assay does to a base, without a promoter-proximal pause.
For up to 3,000 genes of at least 4 kb per animal dataset (PRO-seq, baseline merged raw 3' tracks) the window +1,000 .. +3,000 nt after the annotated start is read:
every position with at least one 3' end read is counted with its base (RNA sense). Reported per read-count bin of the position (1, 2, 3-4, 5-9, 10-19, 20-49, 50+ reads):
the number of positions and the share of A, C, G and T, for (a) the gene-body positions, (b) the pause calls (strongest 3' end +1 .. +150 after the +1 nt, at least 3 reads;
the read count is the count at the called position), and (c) the sequence of the windows (all positions, count 0). If the C share of a read-count bin is the same in the body
and at the pause, the C at the pause follows from its read count (assay: biotin-NTP incorporation and capture; or Pol II: pausing at C-ending positions anywhere), not from the promoter.

Inputs : data/<dataset>/calls_genes.tsv.gz (gene_calls.py), raw 3' bigWigs and genome FASTA (lib/ana)
Outputs: data/base_by_read_count.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

COMP = str.maketrans("ACGT", "TGCA")
LO, HI, MIN_LEN, MAX_GENES = 1000, 3000, 4000, 3000
BINS = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 10 ** 9)]
LABEL = ["1", "2", "3-4", "5-9", "10-19", "20-49", "50+"]
BASES = "ACGT"


def bin_of(c):
    for i, (a, b) in enumerate(BINS):
        if a <= c <= b:
            return i
    return None


def main():
    import pyBigWig
    from pyfaidx import Fasta
    rng = np.random.default_rng(0)
    rows = []
    for s in ana.samples():
        ds = s["dataset"]
        if ana.signal_end(ds) != "3p":
            continue
        build, _ = ana.genes_for(ds)
        fa = Fasta(str(ana.fasta_for(ds, build)))
        g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
        bw = {st: pyBigWig.open(str(ana.raw_track_path(ds, s["baseline"], ana.signal_end(ds), st))) for st in ("pos", "neg")}
        body = np.zeros((len(BINS), 4))
        seq_count = np.zeros(4)
        gb = g[(g["tes"] - g["tss"]).abs() >= MIN_LEN].drop_duplicates("gene_id")
        gb = gb.iloc[rng.permutation(len(gb))[:MAX_GENES]]
        for r in gb.itertuples():
            sg = 1 if r.strand == "+" else -1
            t = int(r.tss)
            lo, hi = (t + LO, t + HI) if sg == 1 else (t - HI, t - LO)
            if lo < 0 or r.chr not in fa:
                continue
            seq = str(fa[r.chr][lo:hi]).upper()
            if len(seq) != hi - lo:
                continue
            for b in BASES:
                seq_count[BASES.index(b)] += seq.count(b) if sg == 1 else seq.translate(COMP).count(b)
            try:
                iv = bw["pos" if sg == 1 else "neg"].intervals(r.chr, lo, hi)
            except RuntimeError:
                continue
            for a, e, v in iv or []:
                k = bin_of(int(round(abs(v))))
                if k is None:
                    continue
                for q in range(max(a, lo), min(e, hi)):
                    base = seq[q - lo]
                    base = base.translate(COMP) if sg == -1 else base
                    if base in BASES:
                        body[k, BASES.index(base)] += 1
        pause = np.zeros((len(BINS), 4))
        gp = g[g["pause"].notna() & (g["pause_reads"] >= 3)]
        for r in gp.itertuples():
            if r.chr not in fa or r.pause < 1:
                continue
            base = str(fa[r.chr][int(r.pause):int(r.pause) + 1]).upper()
            base = base.translate(COMP) if r.strand == "-" else base
            k = bin_of(int(round(r.pause_reads)))
            if base in BASES and k is not None:
                pause[k, BASES.index(base)] += 1
        for name, m in (("gene body +1000..+3000", body), ("pause call", pause)):
            for k in range(len(BINS)):
                n = m[k].sum()
                rows.append(dict(dataset=ds, region=name, count_bin=LABEL[k], n_positions=int(n), **{f"share_{b}": (m[k, i] / n if n else np.nan) for i, b in enumerate(BASES)}))
        n = seq_count.sum()
        rows.append(dict(dataset=ds, region="window sequence (all positions)", count_bin="all", n_positions=int(n), **{f"share_{b}": seq_count[i] / n for i, b in enumerate(BASES)}))
        print(ds, int(body.sum()), int(pause.sum()), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ana.DATA / "base_by_read_count.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    for ds, x in out.groupby("dataset"):
        print(ds)
        print(x.pivot_table(index="count_bin", columns="region", values="share_C", sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
