#!/usr/bin/env python3
"""
pause_base_simulation.py -- can the assay's base efficiency alone put the pause call on a C?

incorporated_nucleotide.py shows that the read yield differs between the bases (mid gene body, K562: C 2.5-fold over its sequence share, T 0.29-fold; positions of C carry
a read about six times as often as positions of T). The pause call is the maximum of the 3' end signal in +1 .. +150, so if Pol II density is spread over several nucleotides the maximum falls on
the base with the highest yield, whatever Pol II prefers. Null model per gene of the annotation-anchored set (+1 within 5 nt of the annotated start, at least 10 reads):
  1. the observed read count of every position of +1 .. +150 is divided by the yield of its base (mean reads per position of that base in the mid gene body of the same dataset,
     incorporated_nucleotide.py), giving a Pol II density profile in arbitrary units;
  2. the density is smoothed with a box window of width W nt (W = 1: no smoothing, a sharp position-specific density; 5, 11, 21);
  3. the expected count of each position is smoothed density x yield of its base, scaled to the observed total of the window; counts are drawn from a Poisson distribution
     (20 draws per gene) and the pause is called as the position of the maximum (at least 3 reads, ties at random).
Reported per dataset and W: share of C (and A, G, T) at the observed pause and at the simulated pause, and the position of the pause (median distance from the +1 nt) for both.
If the simulated C share equals the observed one at a smoothing width that is plausible for a pause peak, the assay explains the C. If the observed share is higher at every width, Pol II or sequence adds to it.

Inputs : data/<dataset>/calls_genes.tsv.gz, data/incorporated_nucleotide.tsv (37), raw 3' bigWigs and genome FASTA (lib/ana)
Outputs: data/pause_base_simulation.tsv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

import os

COMP = str.maketrans("ACGT", "TGCA")
BASES = "ACGT"
# yield of the bases from the sense strand of the mid gene body (default) or from its antisense strand, where there is no engaged Pol II structure and the yield is the assay's alone:
# EFF_REGION="mid gene body, antisense" python3 pause_base_simulation.py  -> data/pause_base_simulation_antisense_yield.tsv
EFF_REGION = os.environ.get("EFF_REGION", "mid gene body, sense")
OUT_NAME = "pause_base_simulation.tsv" if EFF_REGION == "mid gene body, sense" else "pause_base_simulation_antisense_yield.tsv"
WIDTHS = (1, 5, 11, 21)
DRAWS, WIN = 20, 150


def smooth(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def main():
    import pyBigWig
    from pyfaidx import Fasta
    rng = np.random.default_rng(0)
    inc = pd.read_csv(ana.DATA / "incorporated_nucleotide.tsv", sep="\t")
    rows = []
    for s in ana.samples():
        ds = s["dataset"]
        if ds not in set(inc["dataset"]):
            continue
        y = inc[(inc.dataset == ds) & (inc.region == EFF_REGION)].set_index("base")["mean_reads_per_position"]
        eff = np.array([y[b] for b in BASES])
        eff = eff / eff.mean()
        build, _ = ana.genes_for(ds)
        fa = Fasta(str(ana.fasta_for(ds, build)))
        g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
        sgn = np.where(g["strand"] == "+", 1, -1)
        g["dd"], g["off"] = (g["pause"] - g["tsn"]) * sgn, (g["tsn"] - g["tss"]) * sgn
        g = g[g["dd"].between(1, 150) & (g["tsn_reads"] >= 10) & (g["pause_reads"] >= 10) & (g["off"].abs() <= 5) & ((g["tes"] - g["tsn"]).abs() >= 900)]      # the annotation-anchored set of pause_anchored_null.py (genes of at least 900 nt)
        bw = {st: pyBigWig.open(str(ana.raw_track_path(ds, s["baseline"], ana.signal_end(ds), st))) for st in ("pos", "neg")}
        obs = {b: 0 for b in BASES}
        sim = {w: {b: 0 for b in BASES} for w in WIDTHS}
        sim_d = {w: [] for w in WIDTHS}
        obs_d, n_obs, n_sim = [], 0, {w: 0 for w in WIDTHS}
        for r in g.itertuples():
            sg = 1 if r.strand == "+" else -1
            t, p0 = int(r.tsn), int(r.pause)
            lo, hi = (t + 1, t + WIN + 1) if sg == 1 else (t - WIN, t)
            if lo < 0 or r.chr not in fa:
                continue
            seq = str(fa[r.chr][lo:hi]).upper()
            if len(seq) != WIN or set(seq) - set(BASES):
                continue
            try:
                iv = bw["pos" if sg == 1 else "neg"].intervals(r.chr, lo, hi)
            except RuntimeError:
                continue
            c = np.zeros(WIN)
            for a, e, v in iv or []:
                c[max(a, lo) - lo:min(e, hi) - lo] = abs(v)
            if sg == -1:                      # orient 5' -> 3' along the transcript
                c, seq = c[::-1], seq.translate(COMP)[::-1]
            idx = np.array([BASES.index(b) for b in seq])
            e_pos = eff[idx]
            ob = seq[(p0 - t - 1) if sg == 1 else (t - 1 - p0)]      # oriented 5' -> 3': index 0 is t + 1 (plus) or t - 1 (minus)
            obs[ob] += 1
            n_obs += 1
            obs_d.append(r.dd)
            dens = c / e_pos
            for w in WIDTHS:
                d = smooth(dens, w)
                mu = d * e_pos
                if mu.sum() <= 0:
                    continue
                mu = mu * c.sum() / mu.sum()
                for _ in range(DRAWS):
                    x = rng.poisson(mu)
                    if x.max() < 3:
                        continue
                    k = rng.choice(np.flatnonzero(x == x.max()))
                    sim[w][seq[k]] += 1
                    sim_d[w].append(k + 1)
                    n_sim[w] += 1
        for w in WIDTHS:
            rows.append(dict(dataset=ds, smoothing_nt=w, n_genes=n_obs, n_simulated=n_sim[w],
                             **{f"observed_{b}": obs[b] / n_obs for b in BASES}, **{f"simulated_{b}": sim[w][b] / max(n_sim[w], 1) for b in BASES},
                             observed_median_distance=float(np.median(obs_d)), simulated_median_distance=float(np.median(sim_d[w])) if sim_d[w] else np.nan))
        print(ds, n_obs, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ana.DATA / OUT_NAME, sep="\t", index=False)
    pd.set_option("display.width", 220)
    print(out[["dataset", "smoothing_nt", "n_genes", "observed_C", "simulated_C", "observed_G", "simulated_G", "observed_T", "simulated_T", "observed_median_distance", "simulated_median_distance"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
