#!/usr/bin/env python3
"""
pause_body_ratio.py -- heat shock change of the promoter-to-gene-body ratio (and of the pause peak against windows further and further downstream)
by response class, per replicate pair and pooled, with held-out classes (classes picked from the gene-body change of one replicate pair, the ratio
measured in the other). Counts per replicate library are cached in data/pause_body/. Writes pause_stats.tsv and pause_decomposition.tsv there.
"""
import os, sys, re, subprocess, importlib.util
from array import array
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lib")); import ana
spec = importlib.util.spec_from_file_location("r28", REPO / "3_pausing/pause_peak_replicates.py")
r28 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r28)
OUT = ana.DATA / "pause_body"
CIG = re.compile(r"(\d+)([MDN=X])")
WIN = ["peak", "prox", "f10_160", "f160_500", "body", "body2k"]

def genes(ds):
    s = next(s for s in ana.samples(heat_shock_only=True) if s["dataset"] == ds)
    cls, _ = ana.gene_classes(ds, ana.hs_minutes(s))
    g = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
    g = g[g.pause.notna() & (g.pause_reads >= 10)].drop_duplicates("gene_id")
    g = g[g.gene_id.isin(cls.index)].reset_index(drop=True)
    g["cls"] = cls.reindex(g.gene_id).to_numpy()
    return g

def windows(g):
    """per gene {name: (lo, hi)} in transcript coordinates relative to the anchor (+1 nt, else annotated start)"""
    sg = np.where(g.strand == "+", 1, -1)
    a = np.where(g.tsn.notna(), g.tsn, g.tss).astype(np.int64)
    p = ((g.pause.to_numpy().astype(np.int64) - a) * sg)
    end = (g.tes.to_numpy() - a) * sg - 500
    n = len(g); c = lambda x: np.full(n, x, np.int64)
    w = {"peak": (p - 5, p + 6), "prox": (c(-50), c(251)), "f10_160": (p + 10, p + 160), "f160_500": (p + 160, p + 500),
         "body": (c(500), end), "body2k": (c(500), np.minimum(end, 2000))}
    return a, sg, w

def count_bam(job):
    ds, key, bam = job
    f = OUT / f"counts_{ds}_{key[0]}{key[1]}.tsv"
    if f.exists(): return
    g = genes(ds); a, sg, w = windows(g)
    pos = {}
    p = subprocess.Popen(["samtools", "view", "-F", "4", "-q", "10", str(bam)], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        x = line.split("\t", 6)
        flag = int(x[1])
        if flag & 1 and not flag & 128: continue
        start = int(x[3]) - 1
        rev = bool(flag & 16)
        three = start if rev else start + sum(int(n) for n, _ in CIG.findall(x[5])) - 1
        k = (x[2], "-" if rev else "+")
        if k not in pos: pos[k] = array("i")
        pos[k].append(three)
    assert p.wait() == 0
    pos = {k: np.sort(np.frombuffer(v, dtype=np.int32)) for k, v in pos.items()}
    out = {n: np.zeros(len(g), np.int64) for n in WIN}
    for i, (chrom, strand) in enumerate(zip(g.chr, g.strand)):
        v = pos.get((chrom, strand))
        if v is None: continue
        for n in WIN:
            lo, hi = w[n][0][i], w[n][1][i]
            if hi <= lo: continue
            g0, g1 = (a[i] + lo, a[i] + hi) if sg[i] == 1 else (a[i] - hi + 1, a[i] - lo + 1)
            out[n][i] = np.searchsorted(v, g1) - np.searchsorted(v, g0)
    pd.DataFrame({"gene_id": g.gene_id, **out}).to_csv(f, sep="\t", index=False)
    print("done", ds, key, flush=True)


B = 1000
DS = {"human_K562_GSE89230_2017": "human", "mouse_MEF_GSE183243": "mouse", "dog_DH82_GSE274105": "dog", "drosophila_S2Rplus_GSE244231": "drosophila"}
# (name, numerator window, denominator window)
METRICS = [("peak/10-160", "peak", "f10_160"), ("peak/160-500", "peak", "f160_500"), ("peak/body2k", "peak", "body2k"),
           ("peak/body", "peak", "body"), ("promoter/body (PI)", "prox", "body")]
rng = np.random.default_rng(0)

def med_ci(x):
    b = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return np.median(x), *np.percentile(b, [2.5, 97.5])
def diff_ci(x, y):
    bx = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1); by = np.median(y[rng.integers(0, len(y), (B, len(y)))], axis=1)
    return np.median(x) - np.median(y), *np.percentile(bx - by, [2.5, 97.5])



def count_all():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s["dataset"], k, bam) for s in ana.samples(heat_shock_only=True) if ana.signal_end(s["dataset"]) == "3p"
            for k, bam in r28.sample_dirs(s["dataset"]).items()]
    with Pool(5) as pool:
        pool.map(count_bam, jobs, chunksize=1)


def stats_all():
    rows, dens = [], []
    for ds, sp in DS.items():
        g = genes(ds); a, sg, w = windows(g)
        length = {n: np.maximum(w[n][1] - w[n][0], 0) for n in w}
        okgene = (length["body"] >= 1000)
        C = {(k, r): pd.read_csv(OUT / f"counts_{ds}_{k}{r}.tsv", sep="\t").set_index("gene_id").loc[g.gene_id] for k in ("base", "trt") for r in (1, 2)}
        def pool(k, reps): return sum(C[(k, r)] for r in reps)
        def metric(reps, num, den):
            b, t = pool("base", reps), pool("trt", reps); n = len(reps)
            nb, db, nt, dt = (x.to_numpy() for x in (b[num], b[den], t[num], t[den]))
            ok = (nb >= 5 * n) & (db >= 5 * n) & (nt + dt >= 5 * n) & (length[den] >= 100)
            if num in ("body",) or den in ("body", "body2k"): ok &= okgene
            with np.errstate(all="ignore"):
                d = np.log2(((nt + 1) / length[num]) / ((dt + 1) / length[den])) - np.log2(((nb + 1) / length[num]) / ((db + 1) / length[den]))
            return d, ok
        def bodyfc(reps):   # body fold change of one replicate pair, centred on the median gene; used only to pick classes
            b, t = pool("base", reps)["body"].to_numpy(), pool("trt", reps)["body"].to_numpy()
            lfc = np.log2((t + 1) / (b + 1)); ok = okgene & (b + t >= 20)
            lfc = lfc - np.median(lfc[ok]); lim = np.log2(1.25)
            return np.where(~ok, "x", np.where(lfc > lim, "induced", np.where(lfc < -lim, "repressed", np.where(np.abs(lfc) < lim / 2, "unchanged", "x"))))
        designs = [("published classes, both pairs", [1, 2], g.cls.to_numpy()),
                   ("published classes, pair 1", [1], g.cls.to_numpy()), ("published classes, pair 2", [2], g.cls.to_numpy()),
                   ("held out: classes pair1, measured pair2", [2], bodyfc([1])), ("held out: classes pair2, measured pair1", [1], bodyfc([2])),
                   ("same pair (biased): pair1 both", [1], bodyfc([1])), ("same pair (biased): pair2 both", [2], bodyfc([2]))]
        for design, reps, cls in designs:
            for name, num, den in METRICS:
                d, ok = metric(reps, num, den)
                x = {c: d[ok & (cls == c)] for c in ("induced", "repressed", "unchanged")}
                if min(len(v) for v in x.values()) < 30: continue
                r = dict(species=sp, design=design, metric=name, **{f"n_{c[:3]}": len(v) for c, v in x.items()})
                for c, v in x.items(): r[c[:3]], r[c[:3] + "_lo"], r[c[:3] + "_hi"] = med_ci(v)
                for lab, (p, q) in {"ind-rep": ("induced", "repressed"), "ind-unc": ("induced", "unchanged"), "rep-unc": ("repressed", "unchanged")}.items():
                    r[lab], r[lab + "_lo"], r[lab + "_hi"] = diff_ci(x[p], x[q])
                rows.append(r)
        # decomposition: change of promoter and body signal per class, each relative to the unchanged genes (removes library size)
        b, t = pool("base", [1, 2]), pool("trt", [1, 2])
        ok = okgene & (b["prox"].to_numpy() >= 10) & (b["body"].to_numpy() >= 10)
        for win in ("peak", "prox", "body"):
            lfc = np.log2((t[win].to_numpy() + 1) / (b[win].to_numpy() + 1))
            ref = np.median(lfc[ok & (g.cls == "unchanged").to_numpy()])
            for c in ("induced", "repressed"):
                v = lfc[ok & (g.cls == c).to_numpy()] - ref
                m, lo, hi = med_ci(v)
                dens.append(dict(species=sp, window=win, cls=c, n=len(v), log2_vs_unchanged=m, lo=lo, hi=hi))
    res, dn = pd.DataFrame(rows), pd.DataFrame(dens)
    res.to_csv(OUT / "pause_stats.tsv", sep="\t", index=False); dn.to_csv(OUT / "pause_decomposition.tsv", sep="\t", index=False)
    for design in res.design.unique():
        print("\n#####", design)
        s = res[res.design == design]
        for _, r in s.iterrows():
            f = lambda k: f"{r[k]:+.2f} [{r[k+'_lo']:+.2f},{r[k+'_hi']:+.2f}]"
            print(f"{r.species:10} {r.metric:19} ind {r.ind:+.2f} rep {r.rep:+.2f} unc {r.unc:+.2f} | ind-rep {f('ind-rep')} | ind-unc {f('ind-unc')} | rep-unc {f('rep-unc')} | n {r.n_ind}/{r.n_rep}/{r.n_unc}")
    print("\n##### decomposition (log2 change relative to unchanged genes)")
    print(dn.round(2).to_string(index=False))


if __name__ == "__main__":
    count_all()
    stats_all()
