#!/usr/bin/env python3
"""
incorporated_nucleotide.py -- which nucleotide does the run-on assay report, and how strongly, relative to the sequence it reads?

The 3' base of a PRO-seq read is the biotin-NTP incorporated in the run-on. If all four biotin-NTPs were used and the assay had no preference, the reads
would carry the four bases in proportion to the sequence under the polymerase. For up to 3,000 genes of at least 4 kb per dataset the baseline merged raw 3' tracks
are read in three regions: the sense strand 1,000 .. 3,000 nt after the annotated start (mid gene body: Pol II at steady state), the antisense strand of the same
window (little engaged polymerase: mostly noise and background reads), and the sense strand +1 .. +150 (promoter-proximal pause region). Per region and base (RNA sense):
  sequence_share         share of the base among all positions of the region
  read_share             share of the base among all 3' end reads of the region
  enrichment             read_share / sequence_share (1 = no preference)
  positions_covered      share of positions of that base with at least one read (coverage depends on depth, so compare bases within a region)
  mean_reads_per_position  reads per position of that base, with and without the positions that carry no read
The datasets with all four biotin-NTPs in the run-on are the ones to read; the run-on mix of each is in Table 1.

Inputs : data/<dataset>/calls_genes.tsv.gz (gene_calls.py), raw 3' bigWigs and genome FASTA (lib/ana)
Outputs: data/incorporated_nucleotide.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

COMP = str.maketrans("ACGT", "TGCA")
BASES = "ACGT"
LO, HI, MIN_LEN, MAX_GENES = 1000, 3000, 4000, 3000
PROMOTER = (1, 151)


def oriented(seq, track_strand):
    """Genome-strand sequence -> RNA sense of reads on the given track strand (minus-strand reads are the complement)."""
    return seq if track_strand == "pos" else seq.translate(COMP)


def add_region(acc, seq, iv, lo, hi, track_strand):
    s = oriented(seq, track_strand)
    for b in BASES:
        acc["pos"][b] += s.count(b)
    for a, e, v in iv or []:
        n = abs(v)
        for q in range(max(a, lo), min(e, hi)):
            b = s[q - lo]
            if b in BASES:
                acc["reads"][b] += n
                acc["cov"][b] += 1


def new_acc():
    return {k: {b: 0.0 for b in BASES} for k in ("pos", "reads", "cov")}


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
        g = g[(g["tes"] - g["tss"]).abs() >= MIN_LEN].drop_duplicates("gene_id")
        g = g.iloc[rng.permutation(len(g))[:MAX_GENES]]
        bw = {st: pyBigWig.open(str(ana.raw_track_path(ds, s["baseline"], ana.signal_end(ds), st))) for st in ("pos", "neg")}
        acc = {"mid gene body, sense": new_acc(), "mid gene body, antisense": new_acc(), "promoter +1..+150, sense": new_acc()}
        for r in g.itertuples():
            sg = 1 if r.strand == "+" else -1
            t = int(r.tss)
            sense, anti = ("pos", "neg") if sg == 1 else ("neg", "pos")
            for name, (a0, b0), track in (("mid gene body, sense", (LO, HI), sense), ("mid gene body, antisense", (LO, HI), anti), ("promoter +1..+150, sense", PROMOTER, sense)):
                lo, hi = (t + a0, t + b0) if sg == 1 else (t - b0 + 1, t - a0 + 1)
                if lo < 0 or r.chr not in fa:
                    continue
                seq = str(fa[r.chr][lo:hi]).upper()
                if len(seq) != hi - lo:
                    continue
                try:
                    iv = bw[track].intervals(r.chr, lo, hi)
                except RuntimeError:
                    iv = None
                add_region(acc[name], seq, iv, lo, hi, track)
        for name, a in acc.items():
            tp, tr = sum(a["pos"].values()), sum(a["reads"].values())
            for b in BASES:
                rows.append(dict(dataset=ds, region=name, base=b, sequence_share=a["pos"][b] / tp, read_share=a["reads"][b] / tr,
                                 enrichment=(a["reads"][b] / tr) / (a["pos"][b] / tp), positions=int(a["pos"][b]), positions_covered=a["cov"][b] / a["pos"][b],
                                 mean_reads_per_position=a["reads"][b] / a["pos"][b], mean_reads_per_covered_position=a["reads"][b] / max(a["cov"][b], 1)))
        print(ds, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ana.DATA / "incorporated_nucleotide.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    for ds, x in out.groupby("dataset"):
        print(ds)
        print(x.pivot_table(index=["region", "base"], values=["sequence_share", "read_share", "enrichment", "positions_covered", "mean_reads_per_covered_position"], sort=False).round(3).to_string())


if __name__ == "__main__":
    main()
