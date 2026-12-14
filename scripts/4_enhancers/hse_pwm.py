#!/usr/bin/env python3
"""
hse_pwm.py -- HSE enrichment with a position weight matrix instead of the strict repeat string.

The three-repeat string is strict, and fly HSEs are degenerate. For every dataset with a heat shock contrast this scans +/-300 nt
around the +1 nucleotide of each promoter (both strands) with the JASPAR matrix of the organism's HSF and keeps the best log-odds
score per promoter (background 0.25 per base, pseudocount 0.5 on the counts). It reports, induced against unchanged promoters
(the paper's response rule) and induced against expression-matched unchanged promoters (baseMean decile, 100 draws):
  auc            P(score of a random induced promoter > score of a random reference promoter) (Mann-Whitney U / (n1 n2))
  share_above    share of promoters above a fixed score: 80% of the best possible score of the matrix
and, as a positive control, the percentile of the known HSF targets among all promoters.

Matrices: Drosophila MA1458.2 (Hsf); human, dog, mouse MA0486.2 (HSF1). Arabidopsis is skipped (no matrix used).
Output: data/hse_pwm.tsv, data/hse_pwm_matrices.json
"""
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import ana  # noqa: E402

spec = importlib.util.spec_from_file_location("hse08c", HERE / "hse_adjusted.py")
h8c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h8c)

MATRICES = {"drosophila": "MA1458.2", "human": "MA0486.2", "dog": "MA0486.2", "mouse": "MA0486.2"}
W = 300
RNG = np.random.default_rng(0)


def fetch(mid):
    cache = ana.DATA / "hse_pwm_matrices.json"
    store = json.loads(cache.read_text()) if cache.exists() else {}
    if mid not in store:
        url = f"https://jaspar.elixir.no/api/v1/matrix/{mid}/?format=json"
        store[mid] = json.load(urllib.request.urlopen(url, timeout=60))["pfm"]
        cache.write_text(json.dumps(store))
    pfm = store[mid]
    counts = np.array([pfm[b] for b in "ACGT"], float) + 0.5
    return np.log2(counts / counts.sum(axis=0) / 0.25)        # 4 x L log-odds


def best_score(seq, lo, lo_rc):
    L = lo.shape[1]
    idx = np.frombuffer(seq.encode(), dtype=np.uint8)
    code = np.full(len(idx), -1, int)
    for i, b in enumerate(b"ACGT"):
        code[idx == b] = i
    if len(code) < L:
        return np.nan
    best = -np.inf
    ar = np.arange(L)
    for k in range(len(code) - L + 1):
        c = code[k:k + L]
        if (c < 0).any():
            continue
        best = max(best, lo[c, ar].sum(), lo_rc[c, ar].sum())
    return best


def main():
    from pyfaidx import Fasta
    hs = [s for s in ana.samples() if s["treated"] and ana.ready(s) and s["species"] in MATRICES]
    rows = []
    for s in hs:
        print(s["species"], flush=True)
        lo = fetch(MATRICES[s["species"]])
        lo_rc = lo[::-1, ::-1]                                  # reverse complement of the matrix
        thr = 0.8 * lo.max(axis=0).sum()
        g, _ = ana.load(s)
        _, de = ana.gene_classes(s["dataset"], ana.hs_minutes(s))
        g = g.set_index("gene_id")
        g = g[g.index.isin(de.index)].copy()
        g["baseMean"] = de.loc[g.index, "baseMean"]
        g = g[g.has_tsn] if g.has_tsn.mean() > 0.3 else g
        g["pos"] = np.where(g.tsn.notna(), g.tsn, g.tss)
        g = g[~g.outlier]
        build, _ = ana.genes_for(s["dataset"])
        fa = Fasta(str(ana.fasta_for(s["dataset"], build)))
        low = {n.lower() for n in (h8c.FLY if s["species"] == "drosophila" else h8c.MAM)}
        need = g[g.cls.isin(["induced", "unchanged"]) | g.index.str.lower().isin(low)]
        sc = {}
        for gid, r in need.iterrows():
            lo_i = int(r.pos) - W
            if lo_i < 0 or r.chr not in fa:
                continue
            sc[gid] = best_score(str(fa[r.chr][lo_i:int(r.pos) + W]).upper(), lo, lo_rc)
        g = g.assign(score=pd.Series(sc)).dropna(subset=["score"])
        ind, ref = g[g.cls == "induced"], g[g.cls == "unchanged"]
        dec = pd.qcut(g.baseMean.rank(method="first"), 10, labels=False)
        aucs, shares = [], []
        for _ in range(100):
            pick = []
            for k in range(10):
                n = int(((g.cls == "induced") & (dec == k)).sum())
                pool = g[(g.cls == "unchanged") & (dec == k)]
                if n and len(pool):
                    pick.append(pool.iloc[RNG.integers(0, len(pool), n)])
            m = pd.concat(pick)
            aucs.append(mannwhitneyu(ind.score, m.score).statistic / (len(ind) * len(m)))
            shares.append((m.score >= thr).mean())
        u = mannwhitneyu(ind.score, ref.score)
        tg = g[g.index.str.lower().isin(low)]
        allsc = g[g.cls.isin(["induced", "unchanged", "repressed", "excluded"])].score.to_numpy()
        pct = [float((allsc < v).mean()) for v in tg.score]
        rows.append({"species": s["species"], "matrix": MATRICES[s["species"]], "n_induced": len(ind), "n_unchanged": len(ref),
                     "auc_vs_unchanged": u.statistic / (len(ind) * len(ref)), "p_vs_unchanged": u.pvalue,
                     "auc_vs_expression_matched": float(np.mean(aucs)),
                     "share_induced_above": float((ind.score >= thr).mean()), "share_unchanged_above": float((ref.score >= thr).mean()),
                     "share_matched_above": float(np.mean(shares)), "score_threshold": thr,
                     "n_known_targets": len(tg), "known_target_median_percentile_among_scored": float(np.median(pct)) if pct else np.nan,
                     "known_targets_above_threshold": int((tg.score >= thr).sum())})
        print(pd.DataFrame(rows[-1:]).round(3).T.to_string(), flush=True)
    pd.DataFrame(rows).to_csv(ana.DATA / "hse_pwm.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
