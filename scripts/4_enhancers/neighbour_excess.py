#!/usr/bin/env python3
"""
neighbour_excess.py -- are enhancers closer together than their local density predicts, measured without a cluster rule? (Fig. 6A)

For each distance bin, the number of enhancer pairs (midpoint distance) is divided by the mean number after every enhancer is moved at
random within +-W (42's moved_starts: never within 1 kb of a transcript start; 200 draws). Cluster counts need at least five enhancers and
are often 0, 1 or 2; this ratio uses every pair, and removing enhancers at random leaves it unchanged on average. Pairs below 2 kb are left
out because the caller joins neighbouring sites. How far an excess can be seen, and its size, depend on W: moves of +-W keep the density
at larger scales, so W = 50 kb is the main model and 100 and 500 kb are reported beside it.

The rule set before the first run: the excess "holds" if the observed number is above the 97.5th percentile of the draws at 2-5 and
5-12.5 kb in every species, at all six caller settings (dog, 60) and without the enhancers flagged at R >= 0.5 (49). Arabidopsis shows no
excess, so the rule as stated failed; the four animals pass every part of it.

Output: data/ecluster_biology/neighbour_excess.tsv, one row per set, species, W and distance bin: observed and chance pair numbers, fold =
observed / chance mean, fold_lo and fold_hi = observed / the 97.5th and 2.5th percentile of chance, chance_hi = 97.5th percentile / mean.
Run after 42, 49 and 60.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lib"), str(HERE.parent / "lib")]


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


c60 = _mod("c60", HERE / "caller_settings.py")
e42, ana = c60.e42, c60.ana
import common  # noqa: E402

BINS = [(2000, 5000), (5000, 12500), (12500, 25000), (25000, 50000)]
DRAWS, MAIN_W = 200, 50000
CUTS = (1.0, 0.5, 0.25)


def pairs_per_bin(chrom, mid):
    """number of pairs on one chromosome whose midpoints are lo < d <= hi apart, for every bin"""
    out = np.zeros(len(BINS))
    for c in np.unique(chrom):
        m = np.sort(mid[chrom == c])
        upto = {x: np.searchsorted(m, m + x, side="right").sum() for x in {v for b in BINS for v in b}}
        out += [upto[hi] - upto[lo] for lo, hi in BINS]
    return out


def excess(e, starts, w, **labels):
    chrom = e.chr.to_numpy().astype(str)
    observed = pairs_per_bin(chrom, ((e.start + e.end) // 2).to_numpy())
    rng, redraw = np.random.default_rng(0), np.random.default_rng(12345)
    half = (e.end - e.start).to_numpy() // 2
    null = np.array([pairs_per_bin(chrom, e42.moved_starts(e, w, rng, redraw, starts) + half) for _ in range(DRAWS)])
    lo_q, hi_q = np.quantile(null, [0.025, 0.975], axis=0)
    return [dict(labels, window_kb=w // 1000, lo_kb=a / 1000, hi_kb=b / 1000, n_enhancers=len(e), observed=int(observed[k]), chance=null[:, k].mean(),
                 fold=observed[k] / null[:, k].mean(), fold_lo=observed[k] / hi_q[k], fold_hi=observed[k] / lo_q[k] if lo_q[k] else np.nan,
                 chance_hi=hi_q[k] / null[:, k].mean(), above_chance=bool(observed[k] > hi_q[k])) for k, (a, b) in enumerate(BINS)]


def main():
    # check of the pair counter on a case that can be counted by hand: distances 3, 6, 9, 31, 37, 40 kb
    assert pairs_per_bin(np.array(["a"] * 4), np.array([0, 3000, 9000, 40000])).tolist() == [1, 2, 0, 3]
    R = pd.read_csv(e42.OUT / "runthrough_ratio.tsv", sep="\t", dtype={"chr": str})
    rows = []
    for sp in e42.SPECIES:
        ds, e = e42.enhancers(sp)
        starts = ana.transcript_starts(ana.RES, ds)
        assert ana.enhancer_mask(ds, e).all(), f"{sp}: a real enhancer breaks the 1 kb rule of the random moves"
        for w in (MAIN_W, 100000, 500000):
            rows += excess(e, starts, w, species=sp, set="all enhancers")
        t = R[R.species == sp].reset_index(drop=True)
        assert (t.start.to_numpy() == e.start.to_numpy()).all(), f"{sp}: run 49 again"
        for cut in CUTS:
            keep = ~(np.nan_to_num(t.R.to_numpy(), nan=0.0) >= cut)
            rows += excess(e[keep].reset_index(drop=True), starts, MAIN_W, species=sp, set=f"without flagged, R>={cut}")
        print(sp, "done", flush=True)
    s = e42.sample("dog")
    ds, conds = s["dataset"], (s["baseline"], s["treated"])
    _, genes = ana.genes_for(ds)
    starts = ana.transcript_starts(ana.RES, ds)
    for key, *_ in c60.SETTINGS:
        calls = [c60.read_bed(ana.DATA / "caller_settings" / key / f"{cond}.bed") for cond in conds]
        rows += excess(c60.paper_enhancers(ds, calls, genes), starts, MAIN_W, species="dog", set=f"caller {key}")
        print(key, "done", flush=True)
    common.atomic_write_csv(pd.DataFrame(rows), e42.OUT / "neighbour_excess.tsv", sep="\t")


if __name__ == "__main__":
    main()
