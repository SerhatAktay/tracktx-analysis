#!/usr/bin/env python3
"""
ecluster_motifs.py -- do clustered enhancers differ in sequence?  400 nt around each enhancer centre, scanned on both strands with JASPAR 2024
CORE matrices of a panel chosen beforehand (21 vertebrate, 13 insect). Hit: above the score reached at 1 in 10,000 positions of random sequence with
the base composition of the enhancers. Fisher's exact test, Benjamini-Hochberg within each comparison: all enhancers against GC-matched random
genome; clustered against single enhancers matched on GC content and width; rising against falling clusters; induced against repressed enhancers, the last also without enhancers inside a
responding gene or up to 10 kb past an induced one.
Matrices: data/ecluster_biology/external/ (jaspar.elixir.no/download/data/2024/CORE/). Needs ecluster_biology.py. Writes motif_stats.tsv.
"""
import numpy as np, pandas as pd, sys, re
from pathlib import Path
from scipy.stats import fisher_exact, false_discovery_control
from pyfaidx import Fasta
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib")); import ana
OUT = ana.DATA / "ecluster_biology"; JD = OUT / "external"
VERT = {"HSF1": "MA0486.2", "AP-1 (FOS::JUN)": "MA0099.4", "GATA1::TAL1": "MA0140.3", "PU.1 (SPI1)": "MA0080.7", "CEBPB": "MA0466.4", "RUNX1": "MA0002.3",
        "TEAD4": "MA0809.3", "ETS (ELK1)": "MA0028.3", "SP1": "MA0079.5", "KLF4": "MA0039.5", "NFY": "MA0060.4", "CREB1": "MA0018.5", "NRF1": "MA0506.3", "MYC E-box": "MA0147.4",
        "YY1": "MA0095.4", "CTCF": "MA0139.2", "NF-kB (RELA)": "MA0107.1", "p53": "MA0106.3", "STAT3": "MA0144.3", "SRF": "MA0083.3", "FOXO3": "MA0157.4"}
FLY = {"HSF": "MA1458.2", "GAF (Trl)": "MA0205.3", "M1BP": "MA1459.2", "DREF": "MA1456.2", "AP-1 (kay)": "MA2248.1", "AP-1 (Jra)": "MA2246.1", "GATA (srp)": "MA2283.1",
       "EcR::usp": "MA0534.1", "Zelda (vfl)": "MA1462.2", "ETS (pnt)": "MA2262.1", "CTCF": "MA0531.2", "BEAF-32": "MA0529.3", "sd (TEAD)": "MA0243.2"}
W = 200
def read_jaspar(f):
    out, key = {}, None
    for line in open(f):
        if line.startswith(">"): key = line[1:].split()[0]; out[key] = []
        else: out[key].append([float(x) for x in re.findall(r"[\d.]+", line.split("[")[1])])
    return {k: np.array(v) for k, v in out.items()}
def encode(seqs):
    lut = np.full(256, 4, np.uint8)
    for i, b in enumerate(b"ACGT"): lut[b] = i
    return np.vstack([lut[np.frombuffer(s.encode(), np.uint8)] for s in seqs])
def best(X, M):   # best log-odds score per sequence over both strands
    L = M.shape[1]; res = np.full(len(X), -1e9)
    for mat in (M, M[::-1, ::-1]):
        T = np.vstack([mat, np.full(L, -50.0)])
        sc = np.zeros((len(X), X.shape[1] - L + 1), np.float32)
        for k in range(L): sc += T[X[:, k:k + sc.shape[1]], k]
        res = np.maximum(res, sc.max(axis=1))
    return res
def scan(X, mats, bg):
    rng = np.random.default_rng(1)
    R = rng.choice(4, size=(2000, 1000), p=bg).astype(np.uint8)
    hits = {}
    for name, pfm in mats.items():
        p = (pfm + 0.8 * bg[:, None]) / (pfm.sum(axis=0) + 0.8)
        M = np.log2(p / bg[:, None]).astype(np.float32)
        L = M.shape[1]; sc = np.zeros((len(R), R.shape[1] - L + 1), np.float32)
        for k in range(L): sc += M[R[:, k:k + sc.shape[1]], k]
        thr = np.quantile(sc, 1 - 1e-4)
        hits[name] = best(X, M) > thr
    return pd.DataFrame(hits)
def matched(target, pool, key, rng, k=3):
    groups = pd.Series(pool).groupby(key[pool]).apply(lambda s: s.to_numpy()).to_dict()
    out = []
    for i in target:
        g = groups.get(key[i])
        if g is not None: out += list(rng.choice(g, min(k, len(g)), replace=False))
    return np.array(out, int)
def compare(H, a, b, title):
    rows = []
    for m in H:
        x, y = H[m].to_numpy()[a], H[m].to_numpy()[b]
        OR, p = fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])
        rows.append((title, m, len(x), len(y), x.mean(), y.mean(), OR, p))
    t = pd.DataFrame(rows, columns=["test", "motif", "n_a", "n_b", "frac_a", "frac_b", "OR", "p"]); t["q"] = false_discovery_control(t.p)
    sig = t[(t.q < 0.05)].sort_values("OR", ascending=False)
    print(f"  {title} (n={len(a)} vs {len(b)}):", "; ".join(f"{r.motif} {100*r.frac_a:.0f}% vs {100*r.frac_b:.0f}% (OR {r.OR:.2f}, q={r.q:.1e})" for r in sig.itertuples()) or "no motif at q<0.05")
    return t

vm, fm = read_jaspar(JD / "JASPAR2024_CORE_vertebrates.txt"), read_jaspar(JD / "JASPAR2024_CORE_insects.txt")
ALL = []
for s in ana.samples(heat_shock_only=True):
    sp, ds = s["species"], s["dataset"]
    if sp == "arabidopsis": continue
    e = pd.read_csv(OUT / f"enh_{sp}.tsv", sep="\t", dtype={"chr": str})
    build, _ = ana.genes_for(ds); fa = Fasta(str(ana.fasta_for(ds, build)))
    get = lambda c, m: str(fa[c][m - W:m + W]).upper() if c in fa and m - W >= 0 and m + W <= len(fa[c]) else "N" * 2 * W
    rng = np.random.default_rng(0)
    seqs = [get(c, int(m)) for c, m in zip(e.chr, e.mid)]
    # random genomic windows (same chromosomes), for "what marks these enhancers at all"
    rnd = [get(c, int(rng.integers(W, len(fa[c]) - W))) for c in e.chr for _ in range(6)]
    rnd = [q for q in rnd if q.count("N") == 0]
    X = encode(seqs + rnd); n = len(seqs)
    acgt = np.bincount(X[:n].ravel(), minlength=5)[:4]; gc_ = (acgt[1] + acgt[2]) / acgt.sum()
    bg = np.array([(1 - gc_) / 2, gc_ / 2, gc_ / 2, (1 - gc_) / 2])
    mats = {k: (fm if sp == "drosophila" else vm)[v].astype(float) for k, v in (FLY if sp == "drosophila" else VERT).items()}
    H = scan(X, mats, bg)
    gc = np.isin(X, [1, 2]).mean(axis=1)
    wid = np.r_[pd.qcut(e.end - e.start, 4, labels=False, duplicates="drop").to_numpy(), np.zeros(len(rnd))]
    gckey = np.round(gc / 0.025).astype(int)
    key = np.array([f"{a}_{int(b)}" for a, b in zip(gckey, wid)])
    cl = e.cluster.to_numpy(); clustered = np.flatnonzero(cl >= 0); single = np.flatnonzero(cl < 0)
    v = e.log2FoldChange.to_numpy(); cen = v - np.median(v)
    p = e.pvalue.to_numpy()
    ind = np.flatnonzero((p < 0.05) & (v > np.log2(1.25))); rep = np.flatnonzero((p < 0.05) & (v < np.log2(0.8)))
    med = e[cl >= 0].assign(c=cen[cl >= 0]).groupby("cluster").c.median()
    up = np.flatnonzero((cl >= 0) & (pd.Series(cl).map(med).fillna(0) > 0).to_numpy()); dn = np.flatnonzero((cl >= 0) & (pd.Series(cl).map(med).fillna(0) < 0).to_numpy())
    print(f"\n######## {sp}: GC of enhancers {gc_:.2f}")
    allenh = np.arange(n)
    T = [compare(H, allenh, matched(allenh, np.arange(n, len(gc)), gckey, rng, 2), "all enhancers vs GC-matched random genome"),
         compare(H, clustered, matched(clustered, single, key, rng), "clustered vs single enhancers (GC, width matched)"),
         compare(H, up, dn, "members of rising vs falling clusters"),
         compare(H, ind, rep, "induced vs repressed enhancers (all)")]
    # the same without enhancers inside a responding gene (or up to 10 kb past an induced one), the filter of Fig. 6B, C
    cls_g, _ = ana.gene_classes(ds, ana.hs_minutes(s))
    free = (ana.host_gene_class(ds, e, cls_g) == "none").to_numpy()
    T.append(compare(H, ind[free[ind]], rep[free[rep]], "induced vs repressed, outside responding genes"))
    # do members of one cluster share motifs more than other clustered enhancers?
    obs, null = {}, {}
    groups = [np.flatnonzero(cl == c) for c in np.unique(cl[cl >= 0])]
    for m in H:
        h = H[m].to_numpy().astype(float)
        stat = lambda gs: np.sum([h[g].sum() * (h[g].sum() - 1) / 2 for g in gs])
        o = stat(groups); flat = np.concatenate(groups); sizes = np.cumsum([len(g) for g in groups])[:-1]
        sh = []
        for _ in range(2000):
            sh.append(stat(np.split(rng.permutation(flat), sizes)))
        obs[m] = o / max(np.mean(sh), 1e-9); null[m] = (1 + np.sum(np.array(sh) >= o)) / 2001
    q = dict(zip(null, false_discovery_control(list(null.values()))))
    print("  motif shared within clusters more than between (ratio of same-cluster pairs both carrying it; permutation):",
          "; ".join(f"{m} x{obs[m]:.2f} q={q[m]:.3f}" for m in obs if q[m] < 0.05) or "no motif at q<0.05")
    ALL.append(pd.concat(T).assign(species=sp))
pd.concat(ALL).to_csv(OUT / "motif_stats.tsv", sep="\t", index=False)
