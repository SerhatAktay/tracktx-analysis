#!/usr/bin/env python3
"""
ecluster_biology.py -- what enhancer clusters are in these data.

Per heat shock dataset, on the enhancer table of the cluster analysis (all enhancers with a finite heat shock log2 fold change; cluster membership of
the published rule from tables/cross_species/ecluster_figure/ecluster_members.tsv):
  null      number of clusters when every enhancer is moved to a uniform position within +-W of where it is (never within 1 kb of a transcript start) (W = 50, 100, 500 kb), so that the
            regional density of enhancers is kept (200 draws; same widths, same cluster rule)
  pairs     rank correlation of the heat shock log2 fold change of enhancer pairs by centre distance: both in one cluster, neither clustered;
            also with the two enhancers measured in different replicate pairs (enhancer A: libraries of pair 1, B: pair 2, and the reverse), so that
            no library is shared; counts of 3' ends of both strands per replicate library
  genes     the same for enhancer-gene pairs (enhancer centre to gene TSS; genes whose body +-1 kb does not contain the enhancer)
  boundary  pairs 5 to 50 kb apart with and without the start of an expressed gene between them
  stitched  super-enhancer-style ranking: enhancers stitched across gaps of at most 12.5 kb, ranked by summed baseMean, cut where the slope of the
            scaled ranked curve reaches 1 (the rule of ROSE); size, signal share, response and within-region co-response of the top group
Outputs: data/ecluster_biology/*.tsv   (enhancer tables enh_<species>.tsv and replicate counts rep_<species>.tsv are caches)
Run: TRACKTX_RESULTS=... python3 ecluster_biology.py
"""
import importlib.util
import re
import subprocess
import sys
from array import array
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "lib"))
import ana


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


r28 = _mod("r28", HERE.parent / "3_pausing/pause_peak_replicates.py")
ecp = _mod("ecp", ana.TT / "scripts/4_enhancers/eclusters_published.py")
OUT = ana.DATA / "ecluster_biology"
CIG = re.compile(r"(\d+)([MDN=X])")
FILTER_READS = 8
BINS = [0, 2000, 5000, 12500, 25000, 50000, 100000, 200000]
MEMBERS = ana.TT / "results/tables/cross_species/ecluster_figure/ecluster_members.tsv"
SPECIES = ["human", "mouse", "dog", "drosophila", "arabidopsis"]


def sample(sp):
    return next(s for s in ana.samples(heat_shock_only=True) if s["species"] == sp)


def enhancers(sp):
    s = sample(sp)
    ds = s["dataset"]
    e = ana.enhancer_de(ds, ana.hs_minutes(s))
    e = e[np.isfinite(e.log2FoldChange) & e.baseMean.notna()].rename(columns={"chrom": "chr"})
    mem = pd.read_csv(MEMBERS, sep="\t", dtype={"chr": str})
    e = e.merge(mem[mem.dataset == ds][["chr", "start", "end", "cluster"]], on=["chr", "start", "end"], how="left")
    e["cluster"] = e.cluster.fillna(-1).astype(int)
    e["mid"] = (e.start + e.end) // 2
    e = e.sort_values(["chr", "mid"]).reset_index(drop=True)
    _, g = ana.genes_for(ds)
    lo, hi = np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()
    host = np.full(len(e), "", dtype=object)
    for c, ix in e.groupby("chr").groups.items():
        sel = (g.chr == c).to_numpy()
        gl, gh, gid = lo[sel], hi[sel], g.gene_id.to_numpy()[sel]
        for i in ix:
            host[i] = "|".join(sorted(gid[(gl <= e.mid[i]) & (gh >= e.mid[i])]))
    e["host"] = host
    return ds, e[["chr", "start", "end", "mid", "baseMean", "log2FoldChange", "pvalue", "padj", "cluster", "host"]]


def count_lib(job):
    """3' ends of both strands inside every enhancer, one library."""
    bam, chrom, start, end = job
    pos = {}
    p = subprocess.Popen(["samtools", "view", "-F", "4", "-q", "10", str(bam)], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        x = line.split("\t", 6)
        flag = int(x[1])
        if flag & 1 and not flag & 128:
            continue
        a = int(x[3]) - 1
        three = a if flag & 16 else a + sum(int(n) for n, _ in CIG.findall(x[5])) - 1
        if x[2] not in pos:
            pos[x[2]] = array("i")
        pos[x[2]].append(three)
    assert p.wait() == 0
    pos = {c: np.sort(np.frombuffer(v, dtype=np.int32)) for c, v in pos.items()}
    return np.array([0 if c not in pos else np.searchsorted(pos[c], b) - np.searchsorted(pos[c], a) for c, a, b in zip(chrom, start, end)])


def replicate_lfc(sp, ds, e, pool):
    f = OUT / f"rep_{sp}.tsv"
    key = e[["chr", "start", "end"]].reset_index(drop=True)
    cached = pd.read_csv(f, sep="\t", dtype={"chr": str}) if f.exists() else None
    # the counts are matched to the enhancers by row, so the cache is used only when it holds exactly these regions in this order
    if cached is None or "chr" not in cached or not cached[["chr", "start", "end"]].equals(key.astype({"chr": str})):
        bams = {k: v for k, v in r28.sample_dirs(ds).items() if k[1] in (1, 2)}
        assert len(bams) == 4, (ds, bams)
        jobs = [(v, e.chr.tolist(), e.start.to_numpy(), e.end.to_numpy()) for v in bams.values()]
        pd.concat([key, pd.DataFrame({f"{k}{r}": c for (k, r), c in zip(bams, pool.map(count_lib, jobs))})], axis=1).to_csv(f, sep="\t", index=False)
    d = pd.read_csv(f, sep="\t", dtype={"chr": str})
    assert len(d) == len(e), (sp, len(d), len(e))
    out = {}
    for r in (1, 2):
        v = np.log2((d[f"trt{r}"] + 1) / (d[f"base{r}"] + 1)).to_numpy()
        out[r] = v - np.median(v)
    return out, (d.base1 + d.base2 + d.trt1 + d.trt2).to_numpy() >= 20


def ranked(x):
    r = pd.Series(x).rank().to_numpy()
    return (r - r.mean()) / r.std()


def corr_ci(x, y, anchor, rng, n=200):
    """Pearson r of rank-transformed values with an interval from resampling anchors."""
    r = float(np.corrcoef(x, y)[0, 1])
    o = np.argsort(anchor, kind="stable")
    x, y, anchor = x[o], y[o], anchor[o]
    _, first = np.unique(anchor, return_index=True)
    sums = np.add.reduceat(np.c_[x, y, x * x, y * y, x * y, np.ones_like(x)], first)
    bs = []
    for _ in range(n):
        sx, sy, sxx, syy, sxy, k = sums[rng.integers(0, len(first), len(first))].sum(axis=0)
        den = np.sqrt((k * sxx - sx * sx) * (k * syy - sy * sy))
        bs.append((k * sxy - sx * sy) / den if den > 0 else np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return r, float(lo), float(hi)


def all_pairs(posa, chra, posb, chrb, maxd, same_set):
    out = []
    for c in np.unique(chra):
        ia = np.flatnonzero(chra == c)
        ib = np.flatnonzero(chrb == c)
        if not len(ib):
            continue
        ib = ib[np.argsort(posb[ib])]
        pb = posb[ib]
        for i in ia:
            j = ib[np.searchsorted(pb, posa[i] - maxd):np.searchsorted(pb, posa[i] + maxd, side="right")]
            if same_set:
                j = j[j > i]
            if len(j):
                out.append(np.c_[np.full(len(j), i), j, np.abs(posb[j] - posa[i])])
    return np.vstack(out)


def moved_starts(e, w, rng, redraw, starts):
    """New start of every enhancer after a random move of up to +-w, never within ENH_MIN_TSS of an annotated transcript start: real
    enhancers cannot lie there, so moved ones must not either. The first draw comes from rng; moves into a blocked position are drawn again
    from redraw (a generator of their own, so that the other random results of a script do not depend on how many redraws were needed).
    An enhancer with no allowed position after 60 tries stays where it is."""
    chrom, old, wid = e.chr.to_numpy().astype(str), e.start.to_numpy(), (e.end - e.start).to_numpy()
    new = np.maximum(0, old + rng.integers(-w, w + 1, len(e)))
    todo = np.flatnonzero(~ana.far_from_starts(starts, chrom, new, new + wid, ana.ENH_MIN_TSS))
    for _ in range(60):
        if not len(todo):
            break
        new[todo] = np.maximum(0, old[todo] + redraw.integers(-w, w + 1, len(todo)))
        todo = todo[~ana.far_from_starts(starts, chrom[todo], new[todo], new[todo] + wid[todo], ana.ENH_MIN_TSS)]
    new[todo] = old[todo]
    return new


def local_null(e, w, rng, starts, draws=200):
    """Number of clusters and of cluster members after random local moves (moved_starts), for each of the draws."""
    counts, members = [], []
    wid = (e.end - e.start).to_numpy()
    redraw = np.random.default_rng(12345)
    for _ in range(draws):
        st = moved_starts(e, w, rng, redraw, starts)
        sh = ecp.sort_enh(pd.DataFrame({"chr": e.chr, "start": st, "end": st + wid, "pass": e["pass"]}))
        mm = [m for m in ecp.members(ecp.eclusters(sh[["chr", "start", "end"]], sh["pass"].to_numpy(bool)), sh) if len(m)]
        counts.append(len(mm))
        members.append(sum(len(m) for m in mm))
    return np.array(counts), np.array(members)


def read_filter(sp, ds, e):
    """The published read filter as used for the cluster membership: at least FILTER_READS raw reads on both strands at baseline or after heat shock.
    Only Drosophila has enhancers that fail it among the mammals and the fly; Arabidopsis is not filtered (too few reads)."""
    if sp == "arabidopsis":
        return np.ones(len(e), bool)
    sc = pd.read_csv(ana.TT / "results/tables/cross_species/enhancer_strand_counts" / f"{ds}.tsv", sep="\t", dtype={"chrom": str}).rename(columns={"chrom": "chr"})
    sc["ok"] = ((sc.base_pos >= FILTER_READS) & (sc.base_neg >= FILTER_READS)) | ((sc.hs_pos >= FILTER_READS) & (sc.hs_neg >= FILTER_READS))
    return e.merge(sc[["chr", "start", "end", "ok"]], on=["chr", "start", "end"], how="left").ok.fillna(False).to_numpy(bool)


def stitch(e):
    sid, k, prev_c, prev_end = np.zeros(len(e), int), -1, None, -10 ** 12
    for i, (c, a, b) in enumerate(zip(e.chr, e.start, e.end)):
        if c != prev_c or a - prev_end > 12500:
            k += 1
            prev_end = b
        sid[i], prev_c, prev_end = k, c, max(prev_end, b)
    s = e.assign(sid=sid).groupby("sid").agg(chr=("chr", "first"), start=("start", "min"), end=("end", "max"), n=("mid", "size"), signal=("baseMean", "sum"))
    v = np.sort(s.signal.to_numpy())
    cut = v[np.argmin(v / v.max() - np.arange(len(v)) / (len(v) - 1))]          # tangent point of slope 1
    s["top"] = s.signal > cut
    return sid, s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    NULL, PAIR, GENE, BOUND, STITCH, STPAIR = [], [], [], [], [], []
    with Pool(4) as pool:
        for sp in SPECIES:
            ds, e = enhancers(sp)
            e.to_csv(OUT / f"enh_{sp}.tsv", sep="\t", index=False)
            rep, rep_ok = replicate_lfc(sp, ds, e, pool)
            cl, mid, ch, host = e.cluster.to_numpy(), e.mid.to_numpy(), e.chr.to_numpy().astype(str), e.host.to_numpy()
            obs_n, obs_m = len(set(cl[cl >= 0])), int((cl >= 0).sum())
            e["pass"] = read_filter(sp, ds, e)
            real = ecp.sort_enh(e[["chr", "start", "end", "pass"]])
            n_real = len([m for m in ecp.members(ecp.eclusters(real[["chr", "start", "end"]], real["pass"].to_numpy(bool)), real) if len(m)])
            assert n_real == obs_n, (sp, n_real, obs_n)      # observed and moved enhancers go through the same rule and filter
            print(sp, "enhancers passing the read filter:", int(e["pass"].sum()), "of", len(e), flush=True)
            for w in (50000, 100000, 500000):
                c, m = local_null(e, w, rng, ana.transcript_starts(ana.RES, ds))
                NULL.append(dict(species=sp, window_kb=w // 1000, observed_clusters=obs_n, null_mean=c.mean(), null_q975=np.quantile(c, 0.975),
                                 p=(1 + (c >= obs_n).sum()) / (len(c) + 1), observed_members=obs_m, null_members=m.mean(), n_enhancers=len(e)))
                print(NULL[-1], flush=True)
            R, R1, R2 = ranked(e.log2FoldChange), ranked(rep[1]), ranked(rep[2])
            P = all_pairs(mid, ch, mid, ch, BINS[-1], True)
            i, j, d = P[:, 0], P[:, 1], P[:, 2]
            same = (cl[i] >= 0) & (cl[i] == cl[j])
            none = (cl[i] < 0) & (cl[j] < 0)
            nohost = ~((host[i] != "") & (host[i] == host[j]))
            okr = rep_ok[i] & rep_ok[j]
            every = np.ones(len(d), bool)
            for a, b in zip(BINS[:-1], BINS[1:]):
                inbin = (d > a) & (d <= b)
                for group, g in (("all", every), ("same cluster", same), ("unclustered", none)):
                    for filt, ff in (("all", every), ("different genes", nohost)):
                        k = inbin & g & ff
                        if k.sum() < 40:
                            continue
                        r, lo, hi = corr_ci(R[i[k]], R[j[k]], i[k], rng)
                        PAIR.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, group=group, filter=filt, measure="same libraries", n=int(k.sum()), r=r, r_lo=lo, r_hi=hi))
                        k2 = k & okr
                        if k2.sum() >= 40:
                            r, lo, hi = corr_ci(np.r_[R1[i[k2]], R2[i[k2]]], np.r_[R2[j[k2]], R1[j[k2]]], np.r_[i[k2], i[k2]], rng)
                            PAIR.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, group=group, filter=filt, measure="different replicate pairs", n=int(k2.sum()), r=r, r_lo=lo, r_hi=hi))
            # enhancer - gene
            s = sample(sp)
            _, de = ana.gene_classes(ds, ana.hs_minutes(s))
            _, g = ana.genes_for(ds)
            g = g[g.gene_id.isin(de.index[de.log2FoldChange.notna()])].reset_index(drop=True)
            Rg = ranked(de.log2FoldChange.reindex(g.gene_id).to_numpy())
            gl, gh = np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()
            gch = g.chr.to_numpy().astype(str)
            Q = all_pairs(mid, ch, g.tss.to_numpy(), gch, BINS[-1], False)
            ei, gi, dq = Q[:, 0], Q[:, 1], Q[:, 2]
            outside = (mid[ei] < gl[gi] - 1000) | (mid[ei] > gh[gi] + 1000)
            for a, b in zip(BINS[:-1], BINS[1:]):
                for group, gg in (("all", np.ones(len(dq), bool)), ("clustered", cl[ei] >= 0), ("unclustered", cl[ei] < 0)):
                    k = (dq > a) & (dq <= b) & outside & gg
                    if k.sum() >= 40:
                        r, lo, hi = corr_ci(R[ei[k]], Rg[gi[k]], ei[k], rng)
                        GENE.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, group=group, n=int(k.sum()), r=r, r_lo=lo, r_hi=hi))
            # a gene start between the two enhancers
            between = np.zeros(len(d), int)
            for c in np.unique(gch):
                t = np.sort(g.tss.to_numpy()[gch == c])
                k = ch[i] == c
                between[k] = np.searchsorted(t, np.maximum(mid[i[k]], mid[j[k]])) - np.searchsorted(t, np.minimum(mid[i[k]], mid[j[k]]), side="right")
            for a, b in zip(BINS[2:5], BINS[3:6]):
                for lab, bb in (("no gene start between", between == 0), ("gene start between", between > 0)):
                    k = (d > a) & (d <= b) & bb & nohost
                    if k.sum() >= 40:
                        r, lo, hi = corr_ci(R[i[k]], R[j[k]], i[k], rng)
                        BOUND.append(dict(species=sp, boundary="expressed gene start", lo_kb=a / 1000, hi_kb=b / 1000, group=lab, n=int(k.sum()), r=r, r_lo=lo, r_hi=hi))
            # stitched, ranked regions
            sid, st = stitch(e)
            top = st.top.to_numpy()[sid]
            cen = e.log2FoldChange.to_numpy() - np.median(e.log2FoldChange)
            STITCH.append(dict(species=sp, regions=len(st), top_regions=int(st.top.sum()), top_enhancer_share=top.mean(),
                               top_signal_share=e.baseMean[top].sum() / e.baseMean.sum(), median_n_top=float(st.n[st.top].median()),
                               median_n_rest=float(st.n[~st.top].median()), top_with_cluster=int(sum(((sid == k) & (cl >= 0)).any() for k in st.index[st.top])),
                               median_lfc_top=float(np.median(cen[top])), median_lfc_rest=float(np.median(cen[~top])),
                               frac_down_top=float(np.mean(cen[top] < 0)), frac_down_rest=float(np.mean(cen[~top] < 0))))
            print(STITCH[-1], flush=True)
            st.assign(species=sp).to_csv(OUT / f"stitched_{sp}.tsv", sep="\t")
            for a, b in zip(BINS[:4], BINS[1:5]):
                for lab, gg in (("same top region", (sid[i] == sid[j]) & top[i]), ("same other region", (sid[i] == sid[j]) & ~top[i]), ("different regions", sid[i] != sid[j])):
                    k = (d > a) & (d <= b) & gg
                    if k.sum() >= 40:
                        r, lo, hi = corr_ci(R[i[k]], R[j[k]], i[k], rng)
                        STPAIR.append(dict(species=sp, lo_kb=a / 1000, hi_kb=b / 1000, group=lab, n=int(k.sum()), r=r, r_lo=lo, r_hi=hi))
    for name, rows in (("local_null", NULL), ("pair_coresponse", PAIR), ("enhancer_gene", GENE), ("boundary", BOUND), ("stitched_summary", STITCH), ("stitched_pairs", STPAIR)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.tsv", sep="\t", index=False)
    print("ALL DONE")


if __name__ == "__main__":
    main()
