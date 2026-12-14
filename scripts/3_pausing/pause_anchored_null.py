#!/usr/bin/env python3
"""
pause_anchored_null.py -- pause distance without the read-length-sensitive +1 call, with a selection null and a base control.

Why. The pause is the strongest 3' end (the Pol II active site, exact at every read length). The +1 nucleotide is the strongest
5' end, which is the RNA start only for RNAs shorter than the read, and which hydrolysis fragments of pause-sized RNAs pull downstream
(read_length_cap.py shows the pause distance from a data-defined +1 shrinking as the RNA-length cap tightens, in all four animals).
Here the distance is measured only on genes whose +1 lies within W nt of the annotated start (two independent anchors agree).

Per animal dataset (PRO-seq, baseline):
  windows   median pause distance and bootstrap 95% CI for W in 2, 5, 10, 20 nt and for >= 3 or >= 10 reads at +1 and pause
  null      the same caller (strongest 3' end, >= 3 reads, 150-nt window) applied 500 nt downstream of +1 in the gene body:
            share of calls within +-10 nt of the real median, real against body windows (uniform expectation 21/150)
  bases     share of each base at the pause call, at the body-window call, among all body 3' reads (read weighted) and in the
            body sequence. A pause-specific base preference needs the pause call to differ from the body call.
Primary set: W = 5, >= 10 reads, genes at least 900 nt long.

Inputs : data/<dataset>/calls_genes.tsv.gz (gene_calls.py), raw 3' bigWigs and genome FASTA (via lib/ana)
Outputs: data/pause_anchored_summary.tsv, data/pause_anchored_windows.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

COMP = str.maketrans("ACGT", "TGCA")
WINDOWS, MIN_READS = (2, 5, 10, 20), (3, 10)
PRIMARY_W, PRIMARY_R, MIN_LEN = 5, 10, 900
BODY_OFFSET, SPAN, NEAR = 500, 150, 10
N_BOOT = 500


def base_at(fa, chrom, pos, strand):
    if chrom not in fa or pos < 0:
        return None
    b = str(fa[chrom][int(pos):int(pos) + 1]).upper()
    if b not in ("A", "C", "G", "T"):
        return None
    return b.translate(COMP) if strand == "-" else b


CTX = 10


def context_at(fa, chrom, pos, strand):
    """Oriented sequence of +-CTX nt around pos (RNA sense), or None."""
    if chrom not in fa or pos - CTX < 0:
        return None
    s = str(fa[chrom][int(pos) - CTX:int(pos) + CTX + 1]).upper()
    if len(s) != 2 * CTX + 1 or set(s) - set("ACGT"):
        return None
    return s.translate(COMP)[::-1] if strand == "-" else s


def context_table(ds, ctx_real, ctx_null):
    """Base frequency at each position (-CTX..+CTX, 0 = the called 3' end) of the pause calls and of the body calls."""
    rows = []
    for pos in range(2 * CTX + 1):
        for b in "ACGT":
            rows.append(dict(dataset=ds, position=pos - CTX, base=b,
                             freq_pause=float(np.mean([c[pos] == b for c in ctx_real])) if ctx_real else np.nan,
                             freq_body=float(np.mean([c[pos] == b for c in ctx_null])) if ctx_null else np.nan,
                             n_pause=len(ctx_real), n_body=len(ctx_null)))
    return rows


def strongest(bw, chrom, lo, hi, min_reads=3):
    """Position of the highest step interval of a raw bigWig in [lo, hi) (None below min_reads), and the intervals."""
    try:
        iv = bw.intervals(chrom, max(0, lo), hi)
    except RuntimeError:
        return None, []
    if not iv:
        return None, []
    best = max(iv, key=lambda t: abs(t[2]))
    if abs(best[2]) < min_reads:
        return None, iv
    return max(best[0], lo), iv


def boot_median(x, rng):
    b = [np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def run(s, rng):
    import pyBigWig
    from pyfaidx import Fasta
    ds = s["dataset"]
    build, _ = ana.genes_for(ds)
    fa = Fasta(str(ana.fasta_for(ds, build)))
    g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
    sgn = np.where(g["strand"] == "+", 1, -1)
    g["dd"] = (g["pause"] - g["tsn"]) * sgn
    g["off"] = (g["tsn"] - g["tss"]) * sgn
    base = g[g["dd"].between(1, 150)].copy()

    win_rows = []
    for w in WINDOWS:
        for mr in MIN_READS:
            x = base[(base["tsn_reads"] >= mr) & (base["pause_reads"] >= mr) & (base["off"].abs() <= w)]["dd"].to_numpy()
            if len(x) < 100:
                continue
            lo, hi = boot_median(x, rng)
            win_rows.append(dict(dataset=ds, window_nt=w, min_reads=mr, n_genes=len(x), median=float(np.median(x)), ci_lo=lo, ci_hi=hi))

    p = base[(base["tsn_reads"] >= PRIMARY_R) & (base["pause_reads"] >= PRIMARY_R) & (base["off"].abs() <= PRIMARY_W)
             & ((base["tes"] - base["tsn"]).abs() >= MIN_LEN)]
    bw = {st: pyBigWig.open(str(ana.raw_track_path(ds, s["baseline"], ana.signal_end(ds), st))) for st in ("pos", "neg")}
    real, null, b_real, b_null, body_w, body_seq = [], [], [], [], {b: 0.0 for b in "ACGT"}, []
    ctx_real, ctx_null = [], []                  # oriented +-CTX nt around the pause call and around the body call
    for r in p.itertuples():
        st = "pos" if r.strand == "+" else "neg"
        sg = 1 if r.strand == "+" else -1
        t = int(r.tsn)
        real.append(r.dd)
        b = base_at(fa, r.chr, r.pause, r.strand)
        if b:
            b_real.append(b)
        c = context_at(fa, r.chr, r.pause, r.strand)
        if c:
            ctx_real.append(c)
        lo, hi = (t + BODY_OFFSET + 1, t + BODY_OFFSET + 1 + SPAN) if sg == 1 else (t - BODY_OFFSET - SPAN, t - BODY_OFFSET)
        pos, iv = strongest(bw[st], r.chr, lo, hi)
        if pos is not None:
            null.append((pos - t) * sg - BODY_OFFSET)
            b = base_at(fa, r.chr, pos, r.strand)
            if b:
                b_null.append(b)
            c = context_at(fa, r.chr, pos, r.strand)
            if c:
                ctx_null.append(c)
        for a, e, v in iv:
            for q in range(max(a, lo), min(e, hi)):
                b = base_at(fa, r.chr, q, r.strand)
                if b:
                    body_w[b] += abs(v)
        seq = str(fa[r.chr][max(0, lo):hi]).upper()
        body_seq.append(seq.translate(COMP)[::-1] if sg == -1 else seq)
    real, null = np.array(real), np.array(null)
    med = float(np.median(real))
    lo, hi = boot_median(real, rng)
    tot_w = sum(body_w.values()) or np.nan
    allseq = "".join(body_seq)
    n_acgt = sum(allseq.count(b) for b in "ACGT") or np.nan
    share = lambda L, b: float(np.mean([x == b for x in L])) if L else np.nan
    row = dict(dataset=ds, n_genes=len(p), median=med, ci_lo=lo, ci_hi=hi,
               share_within10_real=float(np.mean(np.abs(real - med) <= NEAR)),
               share_within10_body_null=float(np.mean(np.abs(null - med) <= NEAR)) if len(null) else np.nan,
               n_body_null=len(null), uniform_expectation=(2 * NEAR + 1) / SPAN)
    for b in "ACGT":
        row[f"{b}_pause_call"] = share(b_real, b)
        row[f"{b}_body_call"] = share(b_null, b)
        row[f"{b}_body_reads"] = body_w[b] / tot_w
        row[f"{b}_body_sequence"] = allseq.count(b) / n_acgt
    return row, win_rows, context_table(ds, ctx_real, ctx_null)


def main():
    rng = np.random.default_rng(0)
    summ, wins, ctx = [], [], []
    for s in ana.samples():
        if ana.signal_end(s["dataset"]) != "3p":
            continue
        print(s["dataset"], flush=True)
        row, w, c = run(s, rng)
        summ.append(row)
        wins += w
        ctx += c
    pd.DataFrame(summ).to_csv(ana.DATA / "pause_anchored_summary.tsv", sep="\t", index=False)
    pd.DataFrame(wins).to_csv(ana.DATA / "pause_anchored_windows.tsv", sep="\t", index=False)
    pd.DataFrame(ctx).to_csv(ana.DATA / "pause_context.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(summ).round(3).T.to_string())


if __name__ == "__main__":
    main()
