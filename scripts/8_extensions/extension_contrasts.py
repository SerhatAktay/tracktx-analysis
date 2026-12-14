#!/usr/bin/env python3
"""
extension_contrasts.py -- the same heat shock measurements on contrasts the main figures do not use: mouse Hsf1/Hsf2 knockouts, mouse
menadione and the K562 celastrol series. Mouse WT and K562 2017 heat shock are run
as controls. Reads TrackTx results only; writes results/tables/extensions/.

Per contrast
  de        DESeq2 on per-replicate gene-body counts (median of ratios), classes by ana.classify
  ratio     change of the promoter (-50..+250 from the ANNOTATED start) over gene-body (+500..end-500) 3' end density, median per class.
            "held out": classes from one replicate pair's gene-body change, ratio measured in the other pair (both directions, averaged)
  pairs     Pearson r of ranked enhancer fold changes by distance, the two enhancers measured in different replicate pairs
Counting differs from pause_body_ratio.py in the anchor (annotated start, no pause-call filter), so values are comparable
within this table, not digit for digit with the main figures.
"""
import importlib.util, re, subprocess, sys
from array import array
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); import ana
spec = importlib.util.spec_from_file_location("de", HERE.parent / "2_expression/differential_expression.py")
de = importlib.util.module_from_spec(spec); spec.loader.exec_module(de)
OUT = ana.TT / "results/tables/extensions"; CACHE = OUT / "counts"; RES = Path(ana.RES)
CIG = re.compile(r"(\d+)([MDN=X])")
MM, K17, CEL = "mouse_MEF_GSE183243", "human_K562_GSE89230_2017", "human_K562_GSE96869_celastrol"

# name, dataset, baseline sample regex, treated sample regex, enhancer source
C = []
for g in ("WT", "HSF1KO", "HSF2KO"):
    for lab, code in (("heat", "HS"), ("menadione", "MD")):
        C.append((f"mouse {g} {lab}", MM, rf"_{g}_C_", rf"_{g}_{code}_", MM))
C.append(("K562 2017 heat 30", K17, r"_NHS_", r"_HS30min_", K17))
for t in (10, 20, 40, 60, 160):
    C.append((f"K562 celastrol {t}", CEL, r"_NHS_", rf"_CEL_{t}min_", K17))

def libs(ds, rx):
    d = RES / ds / "02_alignments"
    out = {}
    for p in sorted(d.iterdir()):
        if p.is_dir() and not p.name.startswith("_") and re.search(rx, p.name):
            r = int(re.search(r"rep(\d+)", p.name).group(1))
            assert r not in out, (ds, rx, r)
            out[r] = p.name
    assert len(out) >= 2, (ds, rx, out)
    return out

def body_counts(ds, name):
    t = pd.read_csv(RES / ds / "08_pol_metrics" / name / "pol_gene_metrics.tsv", sep="\t")
    return t.drop_duplicates("gene_id").set_index("gene_id")

def run_de(ds, base, trt):
    tabs = {**{f"baseline_rep{r}": body_counts(ds, n) for r, n in base.items()}, **{f"treated_rep{r}": body_counts(ds, n) for r, n in trt.items()}}
    wide = pd.DataFrame({k: t.body_count for k, t in tabs.items()}).fillna(0).astype(int)
    trunc = set().union(*[set(t.index[t.is_truncated == 1]) for t in tabs.values()])
    cpm = wide / wide.sum() * 1e6
    wide = wide[(~wide.index.isin(trunc)) & (wide.sum(1) >= 10) & (cpm.sum(1) >= 1)]
    meta = pd.DataFrame({"group": [k.split("_")[0] for k in wide.columns]}, index=wide.columns)
    return de.run_deseq2_contrast(wide.T, meta, 0.05)

def windows(ds, enh):
    _, g = ana.genes_for(ds)
    g = g.drop_duplicates("gene_id").reset_index(drop=True)
    tss = np.where(g.strand == "+", np.minimum(g.start, g.end), np.maximum(g.start, g.end))
    tes = np.where(g.strand == "+", np.maximum(g.start, g.end), np.minimum(g.start, g.end))
    sg = np.where(g.strand == "+", 1, -1)
    L = (tes - tss) * sg
    def span(lo, hi):   # transcript coordinates -> genome
        return np.where(sg == 1, tss + lo, tss - hi + 1), np.where(sg == 1, tss + hi, tss - lo + 1)
    return g, L, {"prox": span(-50, 251), "body": span(500, np.maximum(L - 500, 500))}

def count_lib(job):
    ds, name, enh_ds = job
    f = CACHE / f"{ds}__{name}.npz"
    if f.exists(): return
    bam = RES / ds / "02_alignments" / name / f"{name}.bam"
    p = subprocess.Popen(["samtools", "view", "-F", "4", "-q", "10", str(bam)], stdout=subprocess.PIPE, text=True)
    pos = {}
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
    def cnt(chrom, strand, lo, hi):
        v = pos.get((chrom, strand))
        return 0 if v is None or hi <= lo else int(np.searchsorted(v, hi) - np.searchsorted(v, lo))
    g, L, w = windows(ds, None)
    out = {}
    for n, (lo, hi) in w.items():
        out[n] = np.array([cnt(c, s, a, b) for c, s, a, b in zip(g.chr.astype(str), g.strand, lo, hi)])
        out[n + "_anti"] = np.array([cnt(c, "-" if s == "+" else "+", a, b) for c, s, a, b in zip(g.chr.astype(str), g.strand, lo, hi)])
    if enh_ds:
        e = enhancers(enh_ds)
        out["enh"] = np.array([cnt(c, "+", a, b) + cnt(c, "-", a, b) for c, a, b in zip(e.chr, e.start, e.end)])
    np.savez(f, **out)
    print("counted", ds, name, flush=True)

def enhancers(ds):
    t = pd.read_csv(ana.TT / f"results/tables/{ds}/enhancer_de/enhancer_de_replicate_{ds}.tsv", sep="\t", dtype={"chrom": str}, low_memory=False)
    t = t[(t.rule == "all") & (t.norm_variant == "primary")]
    t = t.drop_duplicates(["chrom", "start", "end"]).rename(columns={"chrom": "chr"})
    return t.assign(mid=(t.start + t.end) // 2).sort_values(["chr", "mid"]).reset_index(drop=True)

BINS = [0, 2000, 5000, 12500, 25000, 50000, 100000, 200000]
def pairs(e):
    P = [[] for _ in BINS[1:]]
    for _, ix in e.groupby("chr").indices.items():
        ix = ix[np.argsort(e.mid.to_numpy()[ix])]; m = e.mid.to_numpy()[ix]
        for p in range(len(ix)):
            q = np.arange(p + 1, np.searchsorted(m, m[p] + BINS[-1], "right"))
            d = m[q] - m[p]
            for n, (lo, hi) in enumerate(zip(BINS, BINS[1:])):
                P[n] += [(ix[p], ix[z]) for z in q[(d > lo) & (d <= hi)]]
    return [np.array(x) for x in P]

def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for name, ds, b, t, enh in C:
        for n in list(libs(ds, b).values()) + list(libs(ds, t).values()):
            jobs[(ds, n)] = (ds, n, enh)
    with Pool(8) as pool:
        pool.map(count_lib, list(jobs.values()), chunksize=1)
    summ, ratio, pair, strand = [], [], [], []
    PAIRS = {}
    wtcls = {}
    for name, ds, brx, trx, enh in C:
        base, trt = libs(ds, brx), libs(ds, trx)
        load = lambda n: np.load(CACHE / f"{ds}__{n}.npz")
        for n in list(base.values()) + list(trt.values()):
            z = load(n); s, a = z["body"].sum(), z["body_anti"].sum()
            strand.append(dict(dataset=ds, library=n, sense_fraction=s / (s + a)))
        res = run_de(ds, base, trt)
        res = res[0] if isinstance(res, tuple) else res
        if "gene_id" in res: res = res.set_index("gene_id")
        res.to_csv(OUT / f"de_{name.replace(' ', '_').replace('.', 'p')}.tsv", sep="\t")
        cls = ana.classify(res.pvalue, res.log2FoldChange)
        summ.append(dict(contrast=name, n_tested=len(res), up=int(((res.padj < .05) & (res.log2FoldChange > 0)).sum()),
                         down=int(((res.padj < .05) & (res.log2FoldChange < 0)).sum()), induced=int((cls == "induced").sum()), repressed=int((cls == "repressed").sum())))
        g, L, _ = windows(ds, None)
        ids = g.gene_id.to_numpy()
        reps = sorted(set(base) & set(trt))
        B = {r: load(base[r]) for r in reps}; T = {r: load(trt[r]) for r in reps}
        plen, blen = 301, np.maximum(L - 1000, 0)
        def delta(rr):
            bp, bb, tp, tb = (sum(X[r][k] for r in rr) for X, k in ((B, "prox"), (B, "body"), (T, "prox"), (T, "body")))
            m = 5 * len(rr)
            ok = (bp >= m) & (bb >= m) & (tp + tb >= m) & (blen >= 1000)
            with np.errstate(all="ignore"):
                d = np.log2((tp + 1) / plen / ((tb + 1) / blen)) - np.log2((bp + 1) / plen / ((bb + 1) / blen))
            return d, ok
        def bodyclass(r):
            b, t = B[r]["body"], T[r]["body"]
            ok = (blen >= 1000) & (b + t >= 20)
            lfc = np.log2((t + 1) / (b + 1)); lfc = lfc - np.median(lfc[ok]); lim = np.log2(1.25)
            return np.where(~ok, "x", np.where(lfc > lim, "induced", np.where(lfc < -lim, "repressed", np.where(np.abs(lfc) < lim / 2, "unchanged", "x"))))
        published = cls.reindex(ids).fillna("excluded").to_numpy()
        if ds == MM and name.startswith("mouse WT"):
            wtcls[name.split()[-1]] = published
        designs = [("own classes", reps, published)]
        if ds == MM and "KO" in name:
            designs.append(("WT classes", reps, wtcls[name.split()[-1]]))
        designs += [(f"held out {a}->{b}", [b], bodyclass(a)) for a in reps[:2] for b in reps[:2] if a != b]
        for design, rr, c in designs:
            d, ok = delta(rr)
            row = dict(contrast=name, design=design)
            for k in ("induced", "unchanged", "repressed"):
                v = d[ok & (c == k)]
                row[k] = np.median(v) if len(v) >= 30 else np.nan; row["n_" + k] = len(v)
            row["ind_minus_rep"] = row["induced"] - row["repressed"]
            ratio.append(row)
        if enh:
            e = enhancers(enh)
            if enh not in PAIRS: PAIRS[enh] = pairs(e)
            r1, r2 = reps[:2]
            ok = (B[r1]["enh"] + B[r2]["enh"] + T[r1]["enh"] + T[r2]["enh"]) >= 20
            v = [pd.Series(np.log2((T[r]["enh"] + 1) / (B[r]["enh"] + 1))).rank().to_numpy() for r in (r1, r2)]
            for n, pr in enumerate(PAIRS[enh]):
                i, j = pr[:, 0], pr[:, 1]; k = ok[i] & ok[j]; i, j = i[k], j[k]
                x, y = np.r_[v[0][i], v[1][i]], np.r_[v[1][j], v[0][j]]
                # block bootstrap over the first enhancer of the pair
                rng = np.random.default_rng(0); u, inv = np.unique(np.r_[i, i], return_inverse=True)
                S = np.array([np.bincount(inv, w) for w in (x, y, x * x, y * y, x * y, np.ones_like(x))]).T
                bs = []
                for _ in range(300):
                    sx, sy, sxx, syy, sxy, m = S[rng.integers(0, len(u), len(u))].sum(0)
                    bs.append((m * sxy - sx * sy) / np.sqrt((m * sxx - sx * sx) * (m * syy - sy * sy)))
                pair.append(dict(contrast=name, lo_kb=BINS[n] / 1000, hi_kb=BINS[n + 1] / 1000, n=len(i), r=np.corrcoef(x, y)[0, 1],
                                 lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
        print("done", name, flush=True)
    for n, rows in (("summary", summ), ("pause_ratio", ratio), ("enhancer_pairs", pair), ("strand_check", strand)):
        pd.DataFrame(rows).drop_duplicates().to_csv(OUT / f"{n}.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()
