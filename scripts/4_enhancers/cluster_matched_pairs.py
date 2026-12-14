#!/usr/bin/env python3
"""
cluster_matched_pairs.py -- are enhancers of one cluster more alike than unclustered enhancers at the same distance and read depth?
Also rebuilds the matched controls of the dog study (Himanen 2025, Methods) with per-enhancer responses from our tracks.
Inputs: ecluster_figure/ecluster_members.tsv, eclusters_published/ (published dog tables and our counts at them), enhancer_de tables.
Writes results/figure_data/ecluster_biology/{matched_pairs,dog_controls_as_published}.tsv and the same two tables to results/tables/supplement.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib")); import ana
T = ana.TT / "results/tables/cross_species"
OUTS = [ana.DATA / "ecluster_biology", ana.TT / "results/tables/supplement"]

def run(e, label, hostcol=None, nboot=500, seed=0):
    """e: chr, start, end, cl (-1 unclustered), lfc, depth (reads, both conditions)."""
    rng = np.random.default_rng(seed)
    e = e.assign(mid=(e.start + e.end) // 2).sort_values(["chr", "mid"]).reset_index(drop=True)
    R = e.lfc.rank().to_numpy(); R = (R - R.mean()) / R.std()
    mid, cl, dep = e.mid.to_numpy(), e.cl.to_numpy(), e.depth.to_numpy(float)
    I, J = [], []
    for _, ix in e.groupby("chr").indices.items():
        m = mid[ix]; hi = np.searchsorted(m, m + 50000, side="right")
        for a in range(len(ix)):
            if hi[a] > a + 1:
                I.append(np.full(hi[a] - a - 1, ix[a])); J.append(ix[a + 1:hi[a]])
    I, J = np.concatenate(I), np.concatenate(J); D = mid[J] - mid[I]
    weak = np.minimum(dep[I], dep[J])
    qd = np.digitize(weak, np.quantile(weak, np.linspace(.1, .9, 9)))
    block = pd.factorize(e.chr.astype(str).to_numpy()[I] + ":" + (mid[I] // 2_000_000).astype(str))[0]
    nb = block.max() + 1
    same = (cl[I] == cl[J]) & (cl[I] >= 0); none = (cl[I] < 0) & (cl[J] < 0)
    host = np.zeros(len(I), int)
    if hostcol:
        h = e[hostcol].to_numpy(); host = ((h[I] != "") & (h[I] == h[J])).astype(int)
    out = []
    for a, b in ((0, 2000), (2000, 5000), (5000, 12500), (12500, 25000), (25000, 50000)):
        inb = (D > a) & (D <= b)
        s, n = np.flatnonzero(inb & same), np.flatnonzero(inb & none)
        row = dict(dataset=label, from_kb=a / 1000, to_kb=b / 1000, same_pairs=len(s), other_pairs=len(n))
        if len(s) >= 40 and len(n) >= 40:
            strat = (np.digitize(D, np.linspace(a, b, 6)[1:-1]) * 100 + qd * 2 + host)
            cs = pd.Series(strat[s]).value_counts(); cn = pd.Series(strat[n]).value_counts()
            keep = cs.index.intersection(cn.index)
            s = s[np.isin(strat[s], keep)]
            n = n[np.isin(strat[n], keep)]
            w = (cs.reindex(strat[n]).to_numpy() / cn.reindex(strat[n]).to_numpy()).astype(float)
            def wcorr(idx, wt):
                x, y = R[I[idx]], R[J[idx]]; wt = wt / wt.sum()
                mx, my = wt @ x, wt @ y
                return (wt @ ((x - mx) * (y - my))) / np.sqrt((wt @ (x - mx) ** 2) * (wt @ (y - my) ** 2))
            rs, rn = wcorr(s, np.ones(len(s))), wcorr(n, w)
            diffs = []
            for _ in range(nboot):
                m = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
                ms, mn = m[block[s]], w * m[block[n]]
                if ms.sum() > 0 and mn.sum() > 0:
                    diffs.append(wcorr(s, ms) - wcorr(n, mn))
            row.update(same_matched=len(s), rho_cluster=rs, rho_matched_other=rn, diff=rs - rn,
                       diff_lo=np.nanpercentile(diffs, 2.5), diff_hi=np.nanpercentile(diffs, 97.5),
                       effective_other_pairs=w.sum() ** 2 / (w ** 2).sum())
        out.append(row)
    return out

def load(s):
    ds = s["dataset"]
    e = ana.enhancer_de(ds, ana.hs_minutes(s))
    e = e[np.isfinite(e.log2FoldChange) & e.baseMean.notna()].rename(columns={"chrom": "chr"})
    m = mem[mem.dataset == ds][["chr", "start", "end", "cluster"]]
    e = e.merge(m, on=["chr", "start", "end"], how="left")
    e["cluster"] = e.cluster.fillna(-1).astype(int)
    e["mid"] = (e.start + e.end) // 2
    e = e.sort_values(["chr", "mid"]).reset_index(drop=True)
    _, g = ana.genes_for(ds)
    lo, hi = np.minimum(g.start, g.end), np.maximum(g.start, g.end)
    host = np.full(len(e), "", dtype=object)
    for c, ix in e.groupby("chr").groups.items():
        sel = (g.chr == c).to_numpy()
        gl, gh, gid = lo.to_numpy()[sel], hi.to_numpy()[sel], g.gene_id.to_numpy()[sel]
        for i in ix:
            hit = gid[(gl <= e.mid[i]) & (gh >= e.mid[i])]
            host[i] = "|".join(sorted(hit))
    e["host"] = host
    return ds, e, g

rows = []
# published dog catalog and clusters, our DH82 counts
o = pd.read_csv(T / "eclusters_published/published_enhancer_counts.tsv", sep="\t")
pc = pd.read_csv(T / "eclusters_published/published/SupplementaryData3_eClusters_PROseq.txt", sep="\t")
o["cl"] = pd.factorize((o.chr + ":" + o.start.astype(str) + "-" + o.end.astype(str)).map(dict(zip(pc.eCoords, pc.eCluster))))[0]
b, h = o.base_pos + o.base_neg, o.hs_pos + o.hs_neg
o["lfc"] = np.log2((h + 1) / h.sum()) - np.log2((b + 1) / b.sum()); o["depth"] = b + h
for minr in (20, 100):
    rows += run(o[o.depth >= minr], f"published dog catalog, >={minr} reads")
# our calls, same enhancers and clusters as the paper
mem = pd.read_csv(T / "ecluster_figure/ecluster_members.tsv", sep="\t", dtype={"chr": str})
for sp in ["human", "mouse", "dog", "drosophila", "arabidopsis"]:
    _, e, _ = load([x for x in ana.samples(heat_shock_only=True) if x["species"] == sp][0])
    e = e.rename(columns={"log2FoldChange": "lfc", "cluster": "cl", "baseMean": "depth"})
    e["host"] = e.host.fillna("")
    rows += run(e, "our calls " + sp)
    rows += run(e, "our calls " + sp + ", also host-gene matched", hostcol="host")
out = pd.DataFrame(rows)
for d in OUTS:
    out.to_csv(d / "matched_pairs.tsv", sep="\t", index=False)
print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


# ---- controls of the dog study ----
rng = np.random.default_rng(0)

def controls(d, cl, lfc, base, label):
    """d sorted by chr,start; cl: cluster id per row, -1 unclustered. Direction = sign relative to zero (as published) after median centring."""
    ch = d.chr.to_numpy(); mid = ((d.start + d.end) // 2).to_numpy()
    groups = [np.flatnonzero(cl == k) for k in np.unique(cl[cl >= 0])]
    free = np.flatnonzero(cl < 0)
    pos = []
    for g in groups:
        n = len(g); same = free[ch[free] == ch[g[0]]]
        after = same[same > g.max()][:n]
        pos.append(after if len(after) == n else same[same < g.min()][-n:])
    dec = np.digitize(base, np.quantile(base, np.linspace(.1, .9, 9)))
    bydec = {k: free[dec[free] == k] for k in range(10)}
    exp = [[np.array([rng.choice(bydec[dec[j]] if len(bydec[dec[j]]) else free) for j in g]) for g in groups] for _ in range(1000)]
    conc = lambda g, v: np.mean(np.sign(v[g]) == np.sign(v[g].mean()))
    for scaling, v in (("as scaled", lfc), ("median-centred", lfc - np.median(lfc))):
        o = np.array([conc(g, v) for g in groups]); p = np.array([conc(g, v) for g in pos])
        x = np.array([np.mean([conc(g, v) for g in draw]) for draw in exp])
        d_op = o - p
        boot = [d_op[rng.integers(0, len(d_op), len(d_op))].mean() for _ in range(2000)]
        yield dict(dataset=label, scaling=scaling, clusters=len(groups), cluster=o.mean(), position=p.mean(),
                   minus_position_lo=np.percentile(boot, 2.5), minus_position_hi=np.percentile(boot, 97.5),
                   expression=x.mean(), p_vs_expression=(1 + (x >= o.mean()).sum()) / 1001,
                   cluster_span_kb=np.median([np.ptp(mid[g]) for g in groups]) / 1e3,
                   position_span_kb=np.median([np.ptp(mid[g]) for g in pos if len(g) > 1]) / 1e3)

rows = []
# controls as published, A
o = pd.read_csv(T / "eclusters_published/published_enhancer_counts.tsv", sep="\t")
pc = pd.read_csv(T / "eclusters_published/published/SupplementaryData3_eClusters_PROseq.txt", sep="\t")
key = o.chr + ":" + o.start.astype(str) + "-" + o.end.astype(str)
names = key.map(dict(zip(pc.eCoords, pc.eCluster)))
o["cl"] = pd.factorize(names)[0]
o["b"], o["h"] = o.base_pos + o.base_neg, o.hs_pos + o.hs_neg
for lab, minr in (("A published dog catalog, all enhancers", 0), ("A published dog catalog, >=20 reads both conditions pooled", 20)):
    q = o[(o.b + o.h >= minr)].reset_index(drop=True)
    l = np.log2((q.h + 1) / q.h.sum()) - np.log2((q.b + 1) / q.b.sum())
    rows += list(controls(q, q.cl.to_numpy(), l.to_numpy(), (q.b + q.h).to_numpy(float), lab))
# B
mem = pd.read_csv(T / "ecluster_figure/ecluster_members.tsv", sep="\t", dtype={"chr": str})
for s in ana.samples(heat_shock_only=True):
    ds = s["dataset"]
    e = ana.enhancer_de(ds, ana.hs_minutes(s))
    e = e[np.isfinite(e.log2FoldChange) & e.baseMean.notna()].rename(columns={"chrom": "chr"})
    e = e.merge(mem[mem.dataset == ds][["chr", "start", "end", "cluster"]], on=["chr", "start", "end"], how="left")
    e = e.sort_values(["chr", "start"]).reset_index(drop=True)
    rows += list(controls(e, e.cluster.fillna(-1).astype(int).to_numpy(), e.log2FoldChange.to_numpy(), e.baseMean.to_numpy(), "B " + s["species"]))
R = pd.DataFrame(rows)
for d in OUTS:
    R.to_csv(d / "dog_controls_as_published.tsv", sep="\t", index=False)
print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
