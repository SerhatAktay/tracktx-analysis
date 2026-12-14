#!/usr/bin/env python3
"""
gene_calls.py -- per-gene landmark calls at baseline, and enhancer start nucleotides.

For every gene (one row per distinct chr, strand, TSS):
  tsn    +1 nt: position of the highest 5' end signal on the sense strand within 300 nt of the annotated TSS (tsn50: within 50 nt)
  pause  position of the highest 3' end signal on the sense strand from +1 to +150 nt after the +1 nt (rice and cassava: +1 from short reads only, lib/short5.py)
  cps    position of the highest 3' end signal on the sense strand within 500 nt of the annotated TES
Calls need at least 3 reads (raw, unique-mapper bigWigs of 03_genome_tracks). For paired-end data the 5' end
comes from mate 1 of the merged baseline BAM, because mate 2 (which the pipeline's 5p track uses) reaches the
RNA 5' end only when it spans the whole RNA (see scripts/5_cross_species/tsn_motifs.py).

Enhancers are the pipeline's own divergent-transcription calls that lie at least 500 nt from every annotated
TSS; for each, the highest 5' end on the + strand and on the - strand inside the call (at least 3 reads).

Writes data/<dataset>/calls_genes.tsv.gz and calls_enh.tsv.gz.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana
import short5  # noqa: E402  (lib/, on the path through ana)

MIN_READS = 3
PAUSE_WINDOW = 150   # last nt of the pause search window, the same in every dataset
TSN_WIN = 300        # +1 nt: strongest 5' end within this many nt of the annotated TSS (annotations can be hundreds of nt off)
TSN_WIN_NARROW = 50  # the earlier, narrower window, kept as column tsn50 for comparison


class Raw:
    """Raw unique-mapper bigWig, step intervals of one chromosome."""

    def __init__(self, path):
        self.sig = ana.Sig(path, 1.0)

    def argmax(self, chrom, lo, hi):
        self.sig.load(chrom)
        s = self.sig
        if s.st.size == 0 or lo < 0:
            return None, 0.0
        i0 = np.searchsorted(s.en, lo, side="right")
        i1 = np.searchsorted(s.st, hi, side="left")
        if i1 <= i0:
            return None, 0.0
        v = s.v[i0:i1]
        j = int(v.argmax())
        if v[j] < MIN_READS:
            return None, float(v[j])
        return int(max(s.st[i0 + j], lo)), float(v[j])


def open_mate1(dataset, baseline, cache):
    """Merged baseline BAM if the dataset is paired-end, else None."""
    import pysam
    bam = ana.RES / dataset / "02_alignments" / "_merged" / f"{baseline}.bam"
    if not bam.exists():
        return None
    link = cache / dataset / bam.name
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(bam)
    bai = Path(f"{link}.bai")
    if not bai.exists() or bai.stat().st_mtime < bam.stat().st_mtime:     # new or re-aligned BAM
        pysam.index(str(link))
    sam = pysam.AlignmentFile(str(link))
    return sam if next(sam.fetch(until_eof=True)).is_paired else None


def mate1_argmax(sam, chrom, lo, hi, strand):
    """Position in [lo, hi) with most distinct mate-1 5' ends on `strand` (distinct = mate-2 start + UMI)."""
    if chrom not in sam.references or lo < 0:
        return None, 0
    seen = defaultdict(set)
    for r in sam.fetch(chrom, max(0, lo - 400), hi + 400):
        if not r.is_read1 or r.is_secondary or r.mapping_quality < 10 or r.is_reverse != (strand == "-"):
            continue
        p = r.reference_end - 1 if r.is_reverse else r.reference_start
        if lo <= p < hi:
            seen[p].add((r.next_reference_start, r.query_name.partition("_")[2]))
    if not seen:
        return None, 0
    p = max(seen, key=lambda k: len(seen[k]))
    return (p, len(seen[p])) if len(seen[p]) >= MIN_READS else (None, len(seen[p]))


def run(s):
    ds, base, treated = s["dataset"], s["baseline"], s.get("treated")
    out = ana.DATA / ds
    out.mkdir(parents=True, exist_ok=True)
    build, genes = ana.select_genes(ds, base, treated, min_len=1, min_reads=20)
    _, allg = ana.genes_for(ds)
    sam = open_mate1(ds, base, ana.DATA / ".bam_index")
    print(f"{ds}: {len(genes)} genes, paired-end={sam is not None}", flush=True)
    gro = ana.signal_end(ds) == "5p"      # GRO-seq: the 5' end is the active site and carries no initiation information
    r5 = {st: Raw(ana.raw_track_path(ds, base, "5p", st)) for st in ("pos", "neg")}
    r3 = {st: Raw(ana.raw_track_path(ds, base, ana.signal_end(ds), st)) for st in ("pos", "neg")}
    if gro:
        sam = None
    short = None
    if ds in short5.FIVE_MAXLEN:
        bam = short5.baseline_bam(ana.RES / ds, base)
        short = short5.open_short_reads(bam, ana.DATA / ".bam_index" / ds / bam.name)
    rows = []
    for chrom, cg in genes.groupby("chr", sort=False):
        for g in cg.itertuples():
            st = "pos" if g.strand == "+" else "neg"
            t = int(g.tss)
            if gro:
                tsn, n5, tsn50 = None, 0, None
            elif short is not None:
                tsn, n5 = short5.short_argmax(short, chrom, t - TSN_WIN, t + TSN_WIN + 1, g.strand, short5.FIVE_MAXLEN[ds], umi=ds in short5.UMI_DATASETS)
                tsn50, _ = short5.short_argmax(short, chrom, t - TSN_WIN_NARROW, t + TSN_WIN_NARROW + 1, g.strand, short5.FIVE_MAXLEN[ds], umi=ds in short5.UMI_DATASETS)
            elif sam is not None:
                tsn, n5 = mate1_argmax(sam, chrom, t - TSN_WIN, t + TSN_WIN + 1, g.strand)
                tsn50, _ = mate1_argmax(sam, chrom, t - TSN_WIN_NARROW, t + TSN_WIN_NARROW + 1, g.strand)
            else:
                tsn, n5 = r5[st].argmax(chrom, t - TSN_WIN, t + TSN_WIN + 1)
                tsn50, _ = r5[st].argmax(chrom, t - TSN_WIN_NARROW, t + TSN_WIN_NARROW + 1)
            a = tsn if tsn is not None else t
            w = PAUSE_WINDOW
            lo, hi = (a + 1, a + w + 1) if g.strand == "+" else (a - w, a)
            pause, n3 = r3[st].argmax(chrom, lo, hi)
            e = int(g.tes)
            cps, nc = r3[st].argmax(chrom, e - 500, e + 501)
            rows.append((g.gene_id, chrom, g.strand, t, e, g.len, tsn, pause, cps, n5, n3, nc, tsn50))
    cols = ["gene_id", "chr", "strand", "tss", "tes", "len", "tsn", "pause", "cps", "tsn_reads", "pause_reads", "cps_reads", "tsn50"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(out / "calls_genes.tsv.gz", sep="\t", index=False)
    print(f"  tsn {df.tsn.notna().sum()}, pause {df.pause.notna().sum()}, cps {df.cps.notna().sum()}", flush=True)

    # enhancers: divergent calls >= 500 nt from every TSS
    bed = ana.RES / ds / "06_divergent_tx" / base / "divergent_transcription.bed"
    d = pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"], dtype=str)
    d["start"], d["end"] = pd.to_numeric(d["start"], errors="coerce"), pd.to_numeric(d["end"], errors="coerce")
    d = d.dropna()
    d[["start", "end"]] = d[["start", "end"]].astype(int)
    d = d[~d["chr"].map(ana.skip_chrom)].sort_values(["chr", "start"])   # one chromosome load per strand track
    tss_by = {c: np.sort(x.tss.to_numpy()) for c, x in allg.groupby("chr")}
    erows = []
    for r in d.itertuples():
        ts = tss_by.get(r.chr)
        if ts is not None and np.searchsorted(ts, r.start - 500) != np.searchsorted(ts, r.end + 500):
            continue
        for sg, stn in (("+", "pos"), ("-", "neg")):
            if gro:
                p, n = None, 0
            elif short is not None:
                p, n = short5.short_argmax(short, r.chr, r.start, r.end, sg, short5.FIVE_MAXLEN[ds], umi=ds in short5.UMI_DATASETS)
            elif sam is not None:
                p, n = mate1_argmax(sam, r.chr, r.start, r.end, sg)
            else:
                p, n = r5[stn].argmax(r.chr, r.start, r.end)
            erows.append((r.chr, r.start, r.end, sg, p, n))
    enh = pd.DataFrame(erows, columns=["chr", "start", "end", "strand", "pos", "reads"])
    enh.to_csv(out / "calls_enh.tsv.gz", sep="\t", index=False)
    print(f"  enhancers {enh[['chr','start','end']].drop_duplicates().shape[0]} regions, TSN calls {enh.pos.notna().sum()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="species key, e.g. dog, hs1")
    args = ap.parse_args()
    ana.DATA.mkdir(parents=True, exist_ok=True)
    todo = ana.samples()
    todo.append(ana.celastrol_sample())
    for s in todo:
        key = s["species"] if "celastrol" not in s["dataset"] else s["label"]
        if args.only and args.only != key:
            continue
        run(s)


if __name__ == "__main__":
    main()
