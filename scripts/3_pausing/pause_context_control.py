#!/usr/bin/env python3
"""
pause_context_control.py -- is the sequence around the pause call specific to the pause, once promoter GC content and run-on labelling are matched?

pause_anchored_null.py compares the +-10 nt context of the pause call with the context of the strongest 3' end in gene-body windows. Those are lower
in GC than promoters, so a difference could be promoter composition. Here the control comes from the same promoter window: for every gene of the
annotation-anchored set (+1 within 5 nt of the annotated start, at least 10 reads) the positions of the window +1 .. +150 nt after the +1 that carry 3' end
reads, outside the pause call +-5 nt, are drawn with probability proportional to their reads (20 draws per gene). The control therefore has the same
promoter, the same GC content and the same read-weighted 3' base (run-on labelling) as the pause, and differs only in not being the strongest peak.
Per dataset, position (-10 .. +10 around the 3' end, 0 = the end) and base: frequency at the pause calls, frequency at the control positions (mean of the
draws, per gene), their difference, and a 95% bootstrap interval over genes. A context that is specific to the pause shows differences with intervals that
exclude 0 away from position 0.

Inputs : data/<dataset>/calls_genes.tsv.gz (gene_calls.py), raw 3' bigWigs and genome FASTA (lib/ana)
Outputs: data/pause_context_control.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

COMP = str.maketrans("ACGT", "TGCA")
CTX, W_PAUSE, EXCL, DRAWS = 10, 150, 5, 20
BASES = "ACGT"
N_BOOT = 500


def context(fa, chrom, pos, strand):
    if chrom not in fa or pos - CTX < 0:
        return None
    s = str(fa[chrom][int(pos) - CTX:int(pos) + CTX + 1]).upper()
    if len(s) != 2 * CTX + 1 or set(s) - set(BASES):
        return None
    return s.translate(COMP)[::-1] if strand == "-" else s


def onehot(seq):
    m = np.zeros((2 * CTX + 1, 4))
    for i, b in enumerate(seq):
        m[i, BASES.index(b)] = 1
    return m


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
        sgn = np.where(g["strand"] == "+", 1, -1)
        g["dd"], g["off"] = (g["pause"] - g["tsn"]) * sgn, (g["tsn"] - g["tss"]) * sgn
        g = g[g["dd"].between(1, 150) & (g["tsn_reads"] >= 10) & (g["pause_reads"] >= 10) & (g["off"].abs() <= 5) & ((g["tes"] - g["tsn"]).abs() >= 900)]      # the annotation-anchored set of pause_anchored_null.py (genes of at least 900 nt)
        bw = {st: pyBigWig.open(str(ana.raw_track_path(ds, s["baseline"], ana.signal_end(ds), st))) for st in ("pos", "neg")}
        pause_m, ctrl_m = [], []
        pause_m2, ctrl_m2 = [], []                  # control 2: strongest 3' end of an early gene-body window of the same gene (same selection by maximum)
        for r in g.itertuples():
            sg = 1 if r.strand == "+" else -1
            t, p0 = int(r.tsn), int(r.pause)
            lo, hi = (t + 1, t + W_PAUSE + 1) if sg == 1 else (t - W_PAUSE, t)
            try:
                iv = bw["pos" if sg == 1 else "neg"].intervals(r.chr, max(0, lo), hi)
            except RuntimeError:
                continue
            if not iv:
                continue
            pos, cnt = [], []
            for a, e, v in iv:
                for q in range(max(a, lo), min(e, hi)):
                    if abs(q - p0) > EXCL:
                        pos.append(q)
                        cnt.append(abs(v))
            if len(pos) < 5:
                continue
            cp = context(fa, r.chr, p0, r.strand)
            if cp is None:
                continue
            p = np.array(cnt, dtype=float)
            draws = [context(fa, r.chr, q, r.strand) for q in rng.choice(pos, DRAWS, p=p / p.sum())]
            draws = [d for d in draws if d]
            if len(draws) < DRAWS // 2:
                continue
            pause_m.append(onehot(cp))
            ctrl_m.append(np.mean([onehot(d) for d in draws], axis=0))
            # control 2: the strongest 3' end (>= 3 reads) 200 .. 350 nt after the +1 nt, the same selection by maximum in the same gene
            lo2, hi2 = (t + 201, t + 351) if sg == 1 else (t - 350, t - 200)
            try:
                iv2 = bw["pos" if sg == 1 else "neg"].intervals(r.chr, max(0, lo2), hi2)
            except RuntimeError:
                iv2 = None
            if iv2:
                best = max(iv2, key=lambda x: abs(x[2]))
                if abs(best[2]) >= 3:
                    c2 = context(fa, r.chr, max(best[0], lo2), r.strand)
                    if c2:
                        pause_m2.append(onehot(cp))
                        ctrl_m2.append(onehot(c2))
        for name, pm, cm in (("read_weighted_same_window", pause_m, ctrl_m), ("argmax_early_body", pause_m2, ctrl_m2)):
            P, C = np.array(pm), np.array(cm)
            diff = P - C
            idx = rng.integers(0, len(diff), (N_BOOT, len(diff)))
            boot = np.array([diff[i].mean(axis=0) for i in idx])
            lo_, hi_ = np.percentile(boot, [2.5, 97.5], axis=0)
            for i in range(2 * CTX + 1):
                for j, b in enumerate(BASES):
                    rows.append(dict(dataset=ds, control=name, n_genes=len(P), position=i - CTX, base=b, freq_pause=float(P[:, i, j].mean()),
                                     freq_control=float(C[:, i, j].mean()), diff=float(diff[:, i, j].mean()), ci_lo=float(lo_[i, j]), ci_hi=float(hi_[i, j])))
            print(ds, name, len(P), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ana.DATA / "pause_context_control.tsv", sep="\t", index=False)
    sig = out[(out.position != 0) & ((out.ci_lo > 0) | (out.ci_hi < 0))]
    print(sig.groupby(["dataset", "control"]).size().rename("positions_x_bases_with_CI_excluding_0").to_string())
    print(out[(out.position == 0) & (out.base == "C")].round(3).to_string(index=False))
    print(out[(out.position.isin([-1, 1])) & (out.base == "G")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
