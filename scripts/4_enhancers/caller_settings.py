#!/usr/bin/env python3
"""
caller_settings.py -- how do enhancer calls, cluster counts and the co-response of neighbours depend on how the divergent-transcription
caller pairs peaks and joins candidate pairs? Dog only, the one dataset with a published enhancer catalogue to compare with.

For every setting the TrackTx caller is run on the merged baseline and heat shock 3' tracks of the pipeline (nothing in the pipeline
results is changed), and the paper's enhancer set is rebuilt the same way: calls that do not overlap a promoter window (transcript start of
every gene +- 500 nt, as in the pipeline's functional regions), at least 1 kb from every annotated transcript start, baseline and heat shock
calls combined by merging overlaps (enhancer_de.union_regions). Clusters use the same read filter (at least
8 raw reads on both strands in one condition), rule and 50-kb random moves as Fig. 6A, and the correlation of neighbouring enhancers is
measured with different replicate pairs as in Fig. 6B. Two checks run before the alternatives are used: with the pipeline's settings the
calls must equal the pipeline's own, and the number of enhancers and clusters is printed next to the values of the paper.

Outputs: data/ecluster_biology/{caller_settings,caller_settings_pairs}.tsv; calls in data/caller_settings/<setting>/
"""
import importlib.util
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "lib"), str(ROOT / "scripts/lib"), str(HERE), str(ROOT / "scripts/4_enhancers")]


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


e42 = _mod("e42", HERE / "ecluster_biology.py")
ede = _mod("ede", ROOT / "scripts/4_enhancers/enhancer_de.py")
ana, ecp = e42.ana, e42.ecp
import common  # noqa: E402
from tracks import bw_sum  # noqa: E402
import pyBigWig  # noqa: E402

CALLER = ana.RES.parent / "bin/detect_divergent_transcription.py"
PROMOTER_PM = 500
SETTINGS = [  # key, label, pairing window, merge gap
    ("w500_g150", "pipeline: window 500, merge 150", 500, 150),
    ("w500_g1", "window 500, merge overlapping or touching", 500, 1),
    ("w500_g0", "window 500, no merging", 500, 0),
    ("w300_g150", "window 300, merge 150", 300, 150),
    ("w300_g1", "window 300, merge overlapping or touching", 300, 1),
    ("w150_g1", "window 150, merge overlapping or touching", 150, 1),
]


def call(ds, cond, key, window, gap):
    out = ana.DATA / "caller_settings" / key
    out.mkdir(parents=True, exist_ok=True)
    tracks = ana.RES / ds / "03_genome_tracks" / cond / "3p"
    bed = out / f"{cond}.bed"
    subprocess.run([sys.executable, "-B", str(CALLER), "--sample", cond, "--pos", str(tracks / f"{cond}.3p.pos.bedgraph"), "--neg", str(tracks / f"{cond}.3p.neg.bedgraph"),
                    "--out", str(bed), "--nt-window", str(window), "--merge-gap", str(gap), "--bin-gap", "50", "--calibration-sum-multiplier", "1.5",
                    "--fdr", "0.7", "--balance", "0.0", *common.pipeline_caller_args(ana.RES, ds), "--no-report", "--quiet"], check=True, cwd=out, capture_output=True)
    return read_bed(bed)


def read_bed(path):
    c = pd.read_csv(path, sep="\t", comment="#", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"], dtype={"chrom": str})
    return c[~c.chrom.map(ana.skip_chrom)].sort_values(["chrom", "start", "end"]).reset_index(drop=True)


def outside_promoters(calls, genes):
    """calls that overlap no window transcript start +- PROMOTER_PM of any gene (half-open intervals, as bedtools intersect -v)"""
    keep = np.ones(len(calls), bool)
    for chrom, g in calls.groupby("chrom"):
        t = np.sort(genes.tss.to_numpy()[genes.chr.astype(str).to_numpy() == chrom])
        if not len(t):
            continue
        lo = np.searchsorted(t, g.start.to_numpy() - PROMOTER_PM, side="right")      # first start whose window ends after the call begins
        hi = np.searchsorted(t, g.end.to_numpy() + PROMOTER_PM, side="left")         # starts whose window begins before the call ends
        keep[g.index] = hi <= lo
    return calls[keep].reset_index(drop=True)


def strand_reads(ds, conds, reg):
    """frame base_pos, base_neg, hs_pos, hs_neg: raw 3' end reads per region (as enhancer_strand_counts.py)"""
    res = {}
    for tag, cond in zip(("base", "hs"), conds):
        for strand in ("pos", "neg"):
            f = next(p for p in (ana.RES / ds / "03_genome_tracks" / cond / "3p").glob(f"*.3p.{strand}.bw") if "allMap" not in p.name)
            bw = pyBigWig.open(str(f.resolve()))
            (v,) = bw_sum(bw, reg.chr.to_numpy(), [(reg.start.to_numpy(), reg.end.to_numpy())])
            res[f"{tag}_{strand}"] = np.abs(np.nan_to_num(v))
            bw.close()
    return pd.DataFrame(res)


def paper_enhancers(ds, calls, genes):
    """The paper's enhancer set from the baseline and heat shock calls of one caller setting: outside promoter windows, at least 1 kb from
    every transcript start, both conditions combined by merging overlaps."""
    cat = []
    for c in calls:
        c = outside_promoters(c, genes)
        cat.append(c[ana.enhancer_mask(ds, c.rename(columns={"chrom": "chr"}))].reset_index(drop=True))
    u = ede.union_regions(*cat).rename(columns={"chrom": "chr"})
    return u[["chr", "start", "end"]].sort_values(["chr", "start"]).reset_index(drop=True)


def main():
    s = e42.sample("dog")
    ds, conds = s["dataset"], (s["baseline"], s["treated"])
    _, genes = ana.genes_for(ds)
    pub = pd.read_csv(ana.TT / "results/tables/cross_species/eclusters_published/published_enhancer_counts.tsv", sep="\t")
    pub["chr"] = pub.chr.astype(str)
    pub["mid"] = (pub.start + pub.end) // 2
    strong = (np.minimum(pub.base_pos + pub.hs_pos, pub.base_neg + pub.hs_neg) >= 50).to_numpy()

    sets, raw_n = {}, {}
    for key, label, window, gap in SETTINGS:
        per = {}
        for cond in conds:
            per[cond] = call(ds, cond, key, window, gap)
            if key == "w500_g150":                                   # check 1: the pipeline's own calls come back
                own = read_bed(ana.RES / ds / "06_divergent_tx" / cond / "divergent_transcription.bed")
                assert own.equals(per[cond]), f"{cond}: the pipeline's settings do not reproduce its calls"
                print("check 1 passed:", cond, len(own), "calls identical to the pipeline's", flush=True)
        raw_n[key] = {c: len(v) for c, v in per.items()}
        sets[key] = paper_enhancers(ds, [per[c] for c in conds], genes)
        print(key, "calls", raw_n[key], "-> enhancer regions", len(sets[key]), flush=True)

    # one pass over each of the four libraries for the regions of all settings
    every = pd.concat(sets.values(), ignore_index=True)
    bams = {k: v for k, v in e42.r28.sample_dirs(ds).items() if k[1] in (1, 2)}
    assert len(bams) == 4
    with Pool(4) as pool:
        lib = pool.map(e42.count_lib, [(b, every.chr.tolist(), every.start.to_numpy(), every.end.to_numpy()) for b in bams.values()])
    lib = pd.DataFrame({f"{k}{r}": c for (k, r), c in zip(bams, lib)})

    ROWS, PAIRS, at = [], [], 0
    for key, label, window, gap in SETTINGS:
        u = sets[key]
        counts = lib.iloc[at:at + len(u)].reset_index(drop=True)
        at += len(u)
        sc = strand_reads(ds, conds, u)
        u = u.assign(**{"pass": ((sc.base_pos >= e42.FILTER_READS) & (sc.base_neg >= e42.FILTER_READS)) | ((sc.hs_pos >= e42.FILTER_READS) & (sc.hs_neg >= e42.FILTER_READS))})
        real = ecp.sort_enh(u[["chr", "start", "end", "pass"]])
        obs = len([m for m in ecp.members(ecp.eclusters(real[["chr", "start", "end"]], real["pass"].to_numpy(bool)), real) if len(m)])
        moved, _ = e42.local_null(u, 50000, np.random.default_rng(0), ana.transcript_starts(ana.RES, ds))

        n_pub, covered = np.zeros(len(u), int), np.zeros(len(pub), bool)
        overlaps_pub = np.zeros(len(u), bool)
        for chrom, g in u.groupby("chr"):
            q = pub[pub.chr == chrom]
            if not len(q):
                continue
            m = np.sort(q.mid.to_numpy())
            n_pub[g.index] = np.searchsorted(m, g.end, side="right") - np.searchsorted(m, g.start)
            st, en = g.start.to_numpy(), np.maximum.accumulate(g.end.to_numpy())
            k = np.searchsorted(st, q.end.to_numpy()) - 1
            covered[q.index] = (k >= 0) & (en[np.maximum(k, 0)] > q.start.to_numpy())
            qs = q.sort_values("start")
            st, en = qs.start.to_numpy(), np.maximum.accumulate(qs.end.to_numpy())
            k = np.searchsorted(st, g.end.to_numpy()) - 1
            overlaps_pub[g.index] = (k >= 0) & (en[np.maximum(k, 0)] > g.start.to_numpy())
        e1 = u[(u.chr == "chr13") & (u.end > 25527170) & (u.start < 25530260)]      # the stretch of three published enhancers (Fig. 7A, e1)
        ROWS.append(dict(setting=key, label=label, calls_baseline=raw_n[key][conds[0]], calls_heat_shock=raw_n[key][conds[1]], enhancers=len(u),
                         median_width=float((u.end - u.start).median()), pct_with_2plus_published=100 * (n_pub >= 2).sum() / max((n_pub > 0).sum(), 1),
                         pct_matching_published=100 * overlaps_pub.mean(), pct_published_found=100 * covered.mean(), pct_strong_published_found=100 * covered[strong].mean(),
                         pieces_at_e1_stretch=len(e1), pass_read_filter=int(u["pass"].sum()), clusters=obs, chance_mean=moved.mean(),
                         chance_q975=np.quantile(moved, 0.975), p=(1 + (moved >= obs).sum()) / (len(moved) + 1)))

        v = {r: np.log2((counts[f"trt{r}"] + 1) / (counts[f"base{r}"] + 1)).to_numpy() for r in (1, 2)}
        eok = (counts[["base1", "base2", "trt1", "trt2"]].sum(axis=1) >= 20).to_numpy()
        E = {r: e42.ranked(v[r]) for r in (1, 2)}
        mid, ch = ((u.start + u.end) // 2).to_numpy(), u.chr.to_numpy().astype(str)
        P = e42.all_pairs(mid, ch, mid, ch, e42.BINS[-1], True)
        i, j, d = P[:, 0], P[:, 1], P[:, 2]
        rng = np.random.default_rng(0)
        for a, b in zip(e42.BINS[:-1], e42.BINS[1:]):
            k = (d > a) & (d <= b) & eok[i] & eok[j]
            if k.sum() < 40:
                continue
            r, lo, hi = e42.corr_ci(np.r_[E[1][i[k]], E[2][i[k]]], np.r_[E[2][j[k]], E[1][j[k]]], np.r_[i[k], i[k]], rng)
            PAIRS.append(dict(setting=key, label=label, lo_kb=a / 1000, hi_kb=b / 1000, n=int(k.sum()), r=r, r_lo=lo, r_hi=hi))
        print(key, "done", flush=True)

    t = pd.DataFrame(ROWS)
    paper = pd.read_csv(e42.OUT / "local_null.tsv", sep="\t")
    paper = paper[(paper.species == "dog") & (paper.window_kb == 50)].iloc[0]
    mine = t[t.setting == "w500_g150"].iloc[0]
    print(f"check 2: pipeline settings give {mine.enhancers} enhancers and {mine.clusters} clusters; the paper has {paper.n_enhancers} and {paper.observed_clusters}", flush=True)
    assert (mine.enhancers, mine.clusters) == (paper.n_enhancers, paper.observed_clusters), "the paper's dog enhancers or clusters are not reproduced"
    common.atomic_write_csv(t, e42.OUT / "caller_settings.tsv", sep="\t")
    common.atomic_write_csv(pd.DataFrame(PAIRS), e42.OUT / "caller_settings_pairs.tsv", sep="\t")


if __name__ == "__main__":
    main()
