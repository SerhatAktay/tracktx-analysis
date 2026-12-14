#!/usr/bin/env python3
"""
Intervals and WT-versus-knockout tests for the mouse heat shock contrasts. Run after extension_contrasts.py.
pause   median change of log2 promoter/body ratio, induced-unchanged and repressed-unchanged, classes picked from one replicate pair of
        the same genotype and measured in the other (both directions averaged); interval from resampling genes (not replicates).
        Also: classes picked in WT replicate a, measured in replicate b of WT and of the knockout (same genes in both).
pairs   enhancer pair correlation / reliability, genotype minus WT on the same enhancers; interval from resampling 2-Mb blocks.
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("x", HERE / "extension_contrasts.py"); x = importlib.util.module_from_spec(spec); spec.loader.exec_module(x)
MM = x.MM; rng = np.random.default_rng(0); NB = 1000
G = {"WT": "_WT_", "KO1": "_HSF1KO_", "KO2": "_HSF2KO_"}
D = {}
for k, g in G.items():
    b, t = x.libs(MM, g + "C_"), x.libs(MM, g + "HS_")
    D[k] = {(c, r): np.load(x.CACHE / f"{MM}__{n}.npz") for c, m in (("b", b), ("t", t)) for r, n in m.items()}
_, L, _ = x.windows(MM, None); blen = np.maximum(L - 1000, 0)

def delta(k, r):
    bp, bb, tp, tb = (D[k][(c, r)][w] for c in "bt" for w in ("prox", "body"))
    ok = (bp >= 5) & (bb >= 5) & (tp + tb >= 5) & (blen >= 1000)
    with np.errstate(all="ignore"):
        d = np.log2((tp + 1) / (tb + 1)) - np.log2((bp + 1) / (bb + 1))
    return d, ok

def classes(k, r):
    b, t = D[k][("b", r)]["body"], D[k][("t", r)]["body"]
    ok = (blen >= 1000) & (b + t >= 20)
    l = np.log2((t + 1) / (b + 1)); l = l - np.median(l[ok]); lim = np.log2(1.25)
    return np.where(~ok, "x", np.where(l > lim, "induced", np.where(l < -lim, "repressed", np.where(np.abs(l) < lim / 2, "unchanged", "x"))))

def contrast(sel):     # sel: list of (genotype measured, genotype classes, class rep, measured rep)
    out = []
    for k, ck, a, b in sel:
        d, ok = delta(k, b); c = classes(ck, a)
        out.append((d, ok, c))
    return out

def med(parts, idx, name):
    vals = []
    for d, ok, c in parts:
        i = idx[(ok[idx]) & (c[idx] == name)]
        vals.append(np.median(d[i]))
    return np.mean(vals)

def stats(parts, idx):
    u = med(parts, idx, "unchanged")
    i, r = med(parts, idx, "induced"), med(parts, idx, "repressed")
    return np.array([i - u, r - u, i - r])

n = len(blen); every = np.arange(n); boots = [rng.integers(0, n, n) for _ in range(NB)]
rows = []
for design, cg in (("own genotype classes", None), ("WT classes", "WT")):
    res, bs = {}, {}
    for k in G:
        parts = contrast([(k, cg or k, 1, 2), (k, cg or k, 2, 1)])
        res[k] = stats(parts, every); bs[k] = np.array([stats(parts, i) for i in boots])
    for k in list(G) + ["KO1-WT", "KO2-WT"]:
        v = res[k] if k in res else res[k[:3]] - res["WT"]
        b = bs[k] if k in bs else bs[k[:3]] - bs["WT"]
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        for j, m in enumerate(("induced-unchanged", "repressed-unchanged", "induced-repressed")):
            rows.append(dict(design=design, group=k, measure=m, value=v[j], lo=lo[j], hi=hi[j]))
P = pd.DataFrame(rows); P.to_csv(x.OUT / "hsf1_pause_tests.tsv", sep="\t", index=False)
for _, r in P.iterrows(): print(f"{r.design:22} {r.group:7} {r.measure:20} {r.value:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]")

e = x.enhancers(MM); PR = x.pairs(e)
block = pd.factorize(e.chr.astype(str) + ":" + (e.mid // 2_000_000).astype(str))[0]; nb = block.max() + 1
V = {}
for k, g in G.items():
    z = {kk: v["enh"] for kk, v in D[k].items()}
    ok = sum(z.values()) >= 20
    v = [np.log2((z[("t", r)] + 1) / (z[("b", r)] + 1)) for r in (1, 2)]
    V[k] = (ok, v)
okall = V["WT"][0] & V["KO1"][0] & V["KO2"][0]     # same enhancers in all genotypes
R = {}
for k, (_, v) in V.items():
    rk = [np.full(len(e), np.nan) for _ in v]
    for a, b in zip(rk, v): a[okall] = pd.Series(b[okall]).rank()
    R[k] = rk
draws = [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(NB)]
def wcorr(a, b, w):
    w = w / w.sum(); ma, mb = (w * a).sum(), (w * b).sum()
    return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
idx = np.flatnonzero(okall)
def rel(k, w): return wcorr(R[k][0][idx], R[k][1][idx], w[block[idx]].astype(float))
one = np.ones(nb)
rels = {k: (rel(k, one), np.array([rel(k, w) for w in draws])) for k in G}
rows = []
for n_, pr in enumerate(PR):
    i, j = pr[:, 0], pr[:, 1]; keep = okall[i] & okall[j]; i, j = i[keep], j[keep]
    val = {}
    for k in G:
        a, b = np.r_[R[k][0][i], R[k][1][i]], np.r_[R[k][1][j], R[k][0][j]]
        blk = np.r_[block[i], block[i]]
        val[k] = (wcorr(a, b, np.ones(len(a))) / rels[k][0], np.array([wcorr(a, b, w[blk].astype(float)) for w in draws]) / rels[k][1])
    for k in list(G) + ["KO1-WT", "KO2-WT"]:
        v, b = val[k] if k in val else (val[k[:3]][0] - val["WT"][0], val[k[:3]][1] - val["WT"][1])
        rows.append(dict(group=k, lo_kb=x.BINS[n_] / 1000, hi_kb=x.BINS[n_ + 1] / 1000, n=len(i), value=v, lo=np.nanpercentile(b, 2.5), hi=np.nanpercentile(b, 97.5)))
Q = pd.DataFrame(rows); Q.to_csv(x.OUT / "hsf1_pair_tests.tsv", sep="\t", index=False)
print("reliability", {k: round(float(v[0]), 2) for k, v in rels.items()}, "enhancers", int(okall.sum()))
for _, r in Q.iterrows(): print(f"{r.group:7} {r.lo_kb:g}-{r.hi_kb:g} n={r.n} {r.value:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]")
