#!/usr/bin/env python3
"""
pause_peak_contrast.py -- does heat shock change how sharp the pause peak is, and does it differ between induced and repressed genes?

Heat shock is expected to raise promoter-proximal Pol II genome wide and to lower gene body Pol II at repressed genes. At induced genes the pause
region can rise too, because the gene is strongly induced, so the share of signal in the gene body (release_wave.py) cannot tell release from
initiation. The height of the pause peak relative to its own surroundings is a ratio inside one gene and one track: it needs no size factor and does
not grow with induction as such, and release into the gene body lowers it.

Per animal dataset (PRO-seq, merged baseline and heat shock tracks): at each gene's baseline pause position p0 (strongest 3' end called by gene_calls.py,
at least 10 reads) the peak is the sum of raw 3' end reads in p0 +- 5 nt, the flank is the sum in 10 to 160 nt downstream of p0 (into the gene;
'both flanks' adds the same stretch upstream). Density ratio r = ((peak + 1) / 11) / ((flank + 1) / length of flank); change = log2(r heat shock / r baseline).
Genes need at least 10 reads in the peak and in the flank at baseline and at least 10 reads in both together after heat shock. Classes are the
response classes of lib/ana (nominal p and fold change). Reported per class: median change with a bootstrap 95% interval over genes, the change of the
pooled ratio (sums over genes), and the induced minus repressed difference. A positive change means a sharper peak; the unchanged class is the
reference for a genome-wide shift.

Inputs : data/<dataset>/calls_genes.tsv.gz (gene_calls.py), raw 3' bigWigs (lib/ana), response classes (lib/ana.gene_classes)
Outputs: data/pause_peak_contrast.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

HALF = 5            # peak = p0 +- HALF
GAP, LEN = 10, 150  # flank = GAP .. GAP + LEN nt away from p0
MIN_PEAK, MIN_FLANK, MIN_HS = 10, 10, 10
N_BOOT = 500


def total(bw, chrom, lo, hi):
    if lo < 0 or hi <= lo or chrom not in bw.chroms():
        return 0.0
    v = bw.stats(chrom, int(lo), int(min(hi, bw.chroms()[chrom])), type="sum", exact=True)[0]
    return abs(v) if v is not None else 0.0


def counts(bw, chrom, p0, sg, both):
    peak = total(bw, chrom, p0 - HALF, p0 + HALF + 1)
    a, b = (p0 + GAP, p0 + GAP + LEN) if sg == 1 else (p0 - GAP - LEN + 1, p0 - GAP + 1)
    flank, length = total(bw, chrom, a, b), LEN
    if both:
        a2, b2 = (p0 - GAP - LEN + 1, p0 - GAP + 1) if sg == 1 else (p0 + GAP, p0 + GAP + LEN)
        flank, length = flank + total(bw, chrom, a2, b2), 2 * LEN
    return peak, flank, length


def boot_median(x, rng):
    b = [np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    import pyBigWig
    rng = np.random.default_rng(0)
    rows = []
    for s in ana.samples(heat_shock_only=True):
        ds = s["dataset"]
        if ana.signal_end(ds) != "3p" or s["species"] in ("maize", "cassava", "rice"):
            continue
        tp = ana.hs_minutes(s)
        cls, _ = ana.gene_classes(ds, tp)
        g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t")
        g = g[g["pause"].notna() & (g["pause_reads"] >= MIN_PEAK)].drop_duplicates("gene_id")
        g = g[g["gene_id"].isin(cls.index)]
        bw = {(c, st): pyBigWig.open(str(ana.raw_track_path(ds, s[c], ana.signal_end(ds), st))) for c in ("baseline", "treated") for st in ("pos", "neg")}
        for variant, both in (("downstream", False), ("both flanks", True)):
            res = []
            for r in g.itertuples():
                st = "pos" if r.strand == "+" else "neg"
                sg = 1 if r.strand == "+" else -1
                p0 = int(r.pause)
                pb, fb, L = counts(bw[("baseline", st)], r.chr, p0, sg, both)
                ph, fh, _ = counts(bw[("treated", st)], r.chr, p0, sg, both)
                if pb < MIN_PEAK or fb < MIN_FLANK or ph + fh < MIN_HS:
                    continue
                rb, rh = ((pb + 1) / (2 * HALF + 1)) / ((fb + 1) / L), ((ph + 1) / (2 * HALF + 1)) / ((fh + 1) / L)
                res.append(dict(gene_id=r.gene_id, cls=cls[r.gene_id], delta=np.log2(rh / rb), pb=pb, fb=fb, ph=ph, fh=fh))
            d = pd.DataFrame(res)
            med = {}
            for c in ("induced", "repressed", "unchanged"):
                x = d[d["cls"] == c]
                if len(x) < 30:
                    continue
                lo, hi = boot_median(x["delta"].to_numpy(), rng)
                pooled = np.log2(((x.ph.sum() + 1) / (x.fh.sum() + 1)) / ((x.pb.sum() + 1) / (x.fb.sum() + 1)))   # sums over genes; flank length cancels
                med[c] = float(x["delta"].median())
                rows.append(dict(dataset=ds, flank=variant, group=c, n_genes=len(x), median_change_log2=med[c], ci_lo=lo, ci_hi=hi, pooled_change_log2=float(pooled)))
            if "induced" in med and "repressed" in med:
                xi, xr = d[d["cls"] == "induced"]["delta"].to_numpy(), d[d["cls"] == "repressed"]["delta"].to_numpy()
                b = [np.median(rng.choice(xi, len(xi))) - np.median(rng.choice(xr, len(xr))) for _ in range(N_BOOT)]
                rows.append(dict(dataset=ds, flank=variant, group="induced minus repressed", n_genes=len(xi) + len(xr),
                                 median_change_log2=med["induced"] - med["repressed"], ci_lo=float(np.percentile(b, 2.5)), ci_hi=float(np.percentile(b, 97.5))))
            print(ds, variant, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ana.DATA / "pause_peak_contrast.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
