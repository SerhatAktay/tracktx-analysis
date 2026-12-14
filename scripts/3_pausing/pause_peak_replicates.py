#!/usr/bin/env python3
"""
pause_peak_replicates.py -- pause_peak_contrast.py per replicate pair, from the replicate BAMs.

27 compares merged baseline and heat shock tracks, so its intervals are over genes. Here the change in the ratio of the pause peak to its downstream
flank is computed for each replicate pair on its own (baseline replicate i against heat shock replicate i; same peak position, window sizes and
response classes as 27), the 3' ends being counted from the replicate BAMs (mapping quality >= 10; paired-end: mate 2, which carries the Pol II
3' end). Per dataset, replicate pair and class: median change, bootstrap 95% interval over genes and the induced minus repressed difference. The two
pairs are then compared: if the sign and size of the induced minus repressed difference agree between pairs, the contrast is a property of the data
and not of one pairing. Gene-level agreement of the change between the two pairs (Spearman rho) is reported next to it.
Genes need at least 5 reads in the peak and in the flank at baseline and at least 5 in both together after heat shock (half the merged thresholds).

Inputs : data/<dataset>/calls_genes.tsv.gz, response classes (lib/ana.gene_classes), replicate BAMs (02_alignments/<sample>/<sample>.bam), samtools
Outputs: data/pause_peak_replicates.tsv, data/pause_peak_replicate_agreement.tsv
"""
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

HALF, GAP, LEN = 5, 10, 150
MIN_PEAK, MIN_FLANK, MIN_HS = 5, 5, 5
N_BOOT = 500
CIG = re.compile(r"(\d+)([MDN=X])")
ARM = {"mouse_MEF_GSE183243": "_WT_"}


def sample_dirs(ds):
    """{('base' | 'trt', replicate): bam path} from the sample folders of 02_alignments."""
    out = {}
    for d in sorted((ana.RES / ds / "02_alignments").iterdir()):
        n = d.name
        if n.startswith("_") or not d.is_dir() or (ds in ARM and ARM[ds] not in n):
            continue
        m = re.search(r"rep(\d+)", n)
        if not m:
            continue
        kind = "base" if ("NHS" in n or "_C_" in n) else ("trt" if "HS" in n else None)
        if kind and "_MD_" not in n:
            out[(kind, int(m.group(1)))] = d / f"{n}.bam"
    return out


def three_prime_ends(bam, windows):
    """{(chrom, strand): sorted positions of 3' ends of reads} inside the windows (samtools -L)."""
    with tempfile.NamedTemporaryFile("w", suffix=".bed") as bed:
        for c, lo, hi in windows:
            bed.write(f"{c}\t{lo}\t{hi}\n")
        bed.flush()
        out = subprocess.run(["samtools", "view", "-F", "4", "-q", "10", "-L", bed.name, str(bam)], capture_output=True, text=True, check=True).stdout
    pos = defaultdict(list)
    for line in out.split("\n"):
        if not line:
            continue
        f = line.split("\t")
        flag = int(f[1])
        if flag & 1 and not flag & 128:
            continue
        start = int(f[3]) - 1
        end = start + sum(int(n) for n, _ in CIG.findall(f[5])) - 1
        rev = bool(flag & 16)
        pos[(f[2], "-" if rev else "+")].append(start if rev else end)
    return {k: np.sort(np.array(v)) for k, v in pos.items()}


def n_in(a, lo, hi):
    return int(np.searchsorted(a, hi, side="left") - np.searchsorted(a, lo, side="left")) if a is not None else 0


def gene_counts(ends, g):
    peak, flank = [], []
    for r in g.itertuples():
        a = ends.get((r.chr, r.strand))
        p0, sg = int(r.pause), 1 if r.strand == "+" else -1
        peak.append(n_in(a, p0 - HALF, p0 + HALF + 1))
        lo, hi = (p0 + GAP, p0 + GAP + LEN) if sg == 1 else (p0 - GAP - LEN + 1, p0 - GAP + 1)
        flank.append(n_in(a, lo, hi))
    return np.array(peak), np.array(flank)


def boot_median(x, rng):
    b = [np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    rng = np.random.default_rng(0)
    rows, agree = [], []
    for s in ana.samples(heat_shock_only=True):
        ds = s["dataset"]
        if ana.signal_end(ds) != "3p" or s["species"] in ("maize", "cassava", "rice"):
            continue
        cls, _ = ana.gene_classes(ds, ana.hs_minutes(s))
        g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t")
        g = g[g["pause"].notna() & (g["pause_reads"] >= 10)].drop_duplicates("gene_id")
        g = g[g["gene_id"].isin(cls.index)].reset_index(drop=True)
        wins = []
        for r in g.itertuples():
            p0 = int(r.pause)
            lo, hi = (p0 - HALF, p0 + GAP + LEN) if r.strand == "+" else (p0 - GAP - LEN + 1, p0 + HALF + 1)
            wins.append((r.chr, max(0, lo), hi))
        bams = sample_dirs(ds)
        reps = sorted({k[1] for k in bams if k[0] == "base"} & {k[1] for k in bams if k[0] == "trt"})
        counts = {}
        for k, bam in bams.items():
            if k[1] in reps:
                print(ds, k, bam.name, flush=True)
                counts[k] = gene_counts(three_prime_ends(bam, wins), g)
        deltas = {}
        for pair in reps + ["pooled"]:
            kb = [("base", r) for r in reps] if pair == "pooled" else [("base", pair)]
            kt = [("trt", r) for r in reps] if pair == "pooled" else [("trt", pair)]
            pb, fb = (sum(counts[k][i] for k in kb) for i in (0, 1))
            ph, fh = (sum(counts[k][i] for k in kt) for i in (0, 1))
            thr = (MIN_PEAK, MIN_FLANK, MIN_HS) if pair != "pooled" else (2 * MIN_PEAK, 2 * MIN_FLANK, 2 * MIN_HS)
            ok = (pb >= thr[0]) & (fb >= thr[1]) & (ph + fh >= thr[2])
            delta = np.log2((((ph + 1) / (2 * HALF + 1)) / ((fh + 1) / LEN)) / (((pb + 1) / (2 * HALF + 1)) / ((fb + 1) / LEN)))
            d = pd.DataFrame({"gene_id": g["gene_id"], "cls": cls.reindex(g["gene_id"]).to_numpy(), "delta": delta})[ok]
            deltas[pair] = d.set_index("gene_id")["delta"]
            med = {}
            for c in ("induced", "repressed", "unchanged"):
                x = d[d["cls"] == c]["delta"].to_numpy()
                if len(x) < 30:
                    continue
                lo, hi = boot_median(x, rng)
                med[c] = float(np.median(x))
                rows.append(dict(dataset=ds, pair=pair, group=c, n_genes=len(x), median_change_log2=med[c], ci_lo=lo, ci_hi=hi))
            if "induced" in med and "repressed" in med:
                xi, xr = d[d["cls"] == "induced"]["delta"].to_numpy(), d[d["cls"] == "repressed"]["delta"].to_numpy()
                b = [np.median(rng.choice(xi, len(xi))) - np.median(rng.choice(xr, len(xr))) for _ in range(N_BOOT)]
                rows.append(dict(dataset=ds, pair=pair, group="induced minus repressed", n_genes=len(xi) + len(xr), median_change_log2=med["induced"] - med["repressed"],
                                 ci_lo=float(np.percentile(b, 2.5)), ci_hi=float(np.percentile(b, 97.5))))
        if len(reps) >= 2:
            sh = deltas[reps[0]].index.intersection(deltas[reps[1]].index)
            agree.append(dict(dataset=ds, n_genes=len(sh), spearman_rho_between_pairs=float(spearmanr(deltas[reps[0]].loc[sh], deltas[reps[1]].loc[sh])[0])))
    out = pd.DataFrame(rows)
    out.to_csv(ana.DATA / "pause_peak_replicates.tsv", sep="\t", index=False)
    pd.DataFrame(agree).to_csv(ana.DATA / "pause_peak_replicate_agreement.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    print(pd.DataFrame(agree).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
