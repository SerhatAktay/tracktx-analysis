#!/usr/bin/env python3
"""
runthrough_sensitivity.py -- do the enhancer results (Figs. 5B and 6A-D) hold without enhancers that sit in strong surrounding transcription?

Enhancers are flagged by R, the density of the signal arriving from the sides relative to the signal at the enhancer (runthrough_ratio.py),
at R >= 0.5, and at 0.25 and 1.0 to show how much the cut-off matters. A flag does not show run-through: a transcribed host gene or other
nearby activity raises R as well. The first version of the filter (any continuous signal upstream) flagged 93% of the human enhancers and was
replaced before any correlation was recalculated; the replacement was designed after the Drosophila induced example had been looked at.

Every result is recalculated with the code that produced it (42: pairs, cluster rule, random moves; 47: matched pairs; 08: profile scaling).
Because removing enhancers lowers counts by itself, cluster counts, and correlations at R >= 0.5, are also compared with removal of the same
number of enhancers at random.

Outputs in data/ecluster_biology/:
  runthrough_flagged.tsv     share of enhancers flagged, by cut-off, for cluster members and others
  runthrough_clusters.tsv    Fig. 6A: observed clusters, the number after random moves within 50 kb, and counts after random removal
  runthrough_pairs.tsv       Fig. 6B (enhancer pairs) and 6C (enhancer-gene), different replicate pairs
  runthrough_membership.tsv  Fig. 6D: published dog enhancers and clusters (20+ reads), pairs in one cluster against matched pairs
  runthrough_profiles.tsv    Fig. 5B: log2 heat shock / baseline within 200 nt of the centre and 1,000-2,000 nt away
Run after 42, 47 and 49.
"""
import ast
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "lib"), str(ROOT / "scripts/lib")]


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e42 = _mod("e42", HERE / "ecluster_biology.py")
e49 = _mod("e49", HERE / "runthrough_ratio.py")
e08 = _mod("e08", HERE / "enhancer_profiles.py")
ana, ecp = e42.ana, e42.ecp
import common  # noqa: E402
oc = _mod("oc", ROOT / "scripts/5_cross_species/ortholog_conservation.py")

CUTS = (0.25, 0.5, 1.0)
MAIN_CUT = 0.5
N_RANDOM_CLUSTERS, N_RANDOM_CORR = 200, 20


def flagged(R, cut):
    return np.nan_to_num(R, nan=0.0) >= cut


def n_clusters(e):
    real = ecp.sort_enh(e[["chr", "start", "end", "pass"]])
    return len([m for m in ecp.members(ecp.eclusters(real[["chr", "start", "end"]], real["pass"].to_numpy(bool)), real) if len(m)])


def matched_pairs_function():
    """run() of cluster_matched_pairs.py; only its functions are loaded, because importing the script would rewrite its tables"""
    src = (HERE / "cluster_matched_pairs.py").read_text()
    ns = {"np": np, "pd": pd}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef):
            exec(ast.get_source_segment(src, node), ns)
    return ns["run"]


def published_dog():
    base = ana.TT / "results/tables/cross_species/eclusters_published"
    o = pd.read_csv(base / "published_enhancer_counts.tsv", sep="\t")
    pc = pd.read_csv(base / "published/SupplementaryData3_eClusters_PROseq.txt", sep="\t")
    o["cl"] = pd.factorize((o.chr + ":" + o.start.astype(str) + "-" + o.end.astype(str)).map(dict(zip(pc.eCoords, pc.eCluster))))[0]
    b, h = o.base_pos + o.base_neg, o.hs_pos + o.hs_neg
    o["lfc"] = np.log2((h + 1) / h.sum()) - np.log2((b + 1) / b.sum())
    o["depth"] = b + h
    return o.sort_values(["chr", "start"]).reset_index(drop=True)


def main():
    man = common.load_datasets_manifest(str(ana.TT / "config"))
    allR = pd.read_csv(e42.OUT / "runthrough_ratio.tsv", sep="\t", dtype={"chr": str})
    FLAG, CLUST, PAIRS, PROF = [], [], [], []
    for sp in e42.SPECIES:
        ds, e = e42.enhancers(sp)
        t = allR[allR.species == sp].reset_index(drop=True)
        assert len(t) == len(e) and (t.start.to_numpy() == e.start.to_numpy()).all(), f"{sp}: run 49 again"
        R, n = t.R.to_numpy(), len(e)
        member = (e.cluster >= 0).to_numpy()
        e["pass"] = e42.read_filter(sp, ds, e)

        # ---- flagged shares and cluster counts
        every = np.ones(n, bool)
        for cut in CUTS:
            F = flagged(R, cut)
            FLAG.append(dict(species=sp, cutoff=cut, n_enhancers=n, pct_flagged=100 * F.mean(), pct_members=100 * F[member].mean(),
                             pct_others=100 * F[~member].mean()))
        rr = np.random.default_rng(2)
        for cut in (None,) + CUTS:
            keep = every if cut is None else ~flagged(R, cut)
            s = e[keep].reset_index(drop=True)
            obs = n_clusters(s)
            moved, _ = e42.local_null(s, 50000, np.random.default_rng(0), ana.transcript_starts(ana.RES, ds))
            row = dict(species=sp, cutoff="none" if cut is None else cut, n_enhancers=len(s), observed=obs, chance_mean=moved.mean(),
                       chance_q975=np.quantile(moved, 0.975), p=(1 + (moved >= obs).sum()) / (len(moved) + 1))
            if cut is not None:
                rnd = []
                for _ in range(N_RANDOM_CLUSTERS):
                    k = every.copy()
                    k[rr.choice(n, int((~keep).sum()), replace=False)] = False
                    rnd.append(n_clusters(e[k].reset_index(drop=True)))
                row.update(random_removal_mean=np.mean(rnd), random_removal_q025=np.quantile(rnd, 0.025), random_removal_q975=np.quantile(rnd, 0.975))
            CLUST.append(row)
        print(sp, "clusters done", flush=True)

        # ---- correlations with different replicate pairs: enhancer pairs (6B) and enhancer-gene (6C)
        cache = pd.read_csv(e42.OUT / f"rep_{sp}.tsv", sep="\t", dtype={"chr": str})
        assert cache[["chr", "start", "end"]].equals(e[["chr", "start", "end"]].astype({"chr": str})), f"{sp}: run 42 again"
        v = {r: np.log2((cache[f"trt{r}"] + 1) / (cache[f"base{r}"] + 1)).to_numpy() for r in (1, 2)}
        eok = (cache[["base1", "base2", "trt1", "trt2"]].sum(axis=1) >= 20).to_numpy()
        E = {r: e42.ranked(v[r]) for r in (1, 2)}
        mid, ch = e.mid.to_numpy(), e.chr.to_numpy().astype(str)
        P = e42.all_pairs(mid, ch, mid, ch, e42.BINS[-1], True)
        i, j, d = P[:, 0], P[:, 1], P[:, 2]

        mins = ana.hs_minutes(e42.sample(sp))
        _, de = ana.gene_classes(ds, mins)
        _, g = ana.genes_for(ds)
        g = g[g.gene_id.isin(de.index[de.log2FoldChange.notna()])].reset_index(drop=True)
        row_ = man[(man.dataset_dir == ds) & man.arm_label.fillna("").isin(["", "WT"])].iloc[0]
        counts = common.load_replicate_counts(str(ana.RES), ds)
        sub = counts[(counts.condition == row_.baseline_condition) | ((counts.condition == row_.treated_condition) & (counts.timepoint == mins))]
        h = oc.split_half_halves(counts, row_.baseline_condition, row_.treated_condition, mins, set(de.loc[g.gene_id].gene_name))
        h = h[~h.index.duplicated()]
        gok = (h.reindex(g.gene_id).h1.notna() & (sub.groupby("gene_id").body_count.sum().reindex(g.gene_id) >= 20)).to_numpy()
        G = {k: e42.ranked(h.reindex(g.gene_id)[f"h{k}"].fillna(0).to_numpy()) for k in (1, 2)}
        gl, gh = np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()
        Q = e42.all_pairs(mid, ch, g.tss.to_numpy(), g.chr.to_numpy().astype(str), e42.BINS[-1], False)
        ei, gi, dq = Q[:, 0], Q[:, 1], Q[:, 2]
        outside = (mid[ei] < gl[gi] - 1000) | (mid[ei] > gh[gi] + 1000)

        def enhancer_pairs(keep, a, b):
            k = (d > a) & (d <= b) & keep[i] & keep[j] & eok[i] & eok[j]
            if k.sum() < 40:
                return None
            return np.r_[E[1][i[k]], E[2][i[k]]], np.r_[E[2][j[k]], E[1][j[k]]], np.r_[i[k], i[k]], int(k.sum())

        def enhancer_gene(keep, a, b):
            k = (dq > a) & (dq <= b) & outside & keep[ei] & eok[ei] & gok[gi]
            if k.sum() < 40:
                return None
            return np.r_[E[1][ei[k]], E[2][ei[k]]], np.r_[G[2][gi[k]], G[1][gi[k]]], np.r_[ei[k], ei[k]], int(k.sum())

        rng, rr = np.random.default_rng(0), np.random.default_rng(1)
        n_flag = int(flagged(R, MAIN_CUT).sum())
        randoms = []
        for _ in range(N_RANDOM_CORR):
            k = every.copy()
            k[rr.choice(n, n_flag, replace=False)] = False
            randoms.append(k)
        for panel, fn in (("6B enhancer pairs", enhancer_pairs), ("6C enhancer-gene", enhancer_gene)):
            for a, b in zip(e42.BINS[:-1], e42.BINS[1:]):
                for cut in (None,) + CUTS:
                    q = fn(every if cut is None else ~flagged(R, cut), a, b)
                    if q is None:
                        continue
                    r, lo, hi = e42.corr_ci(q[0], q[1], q[2], rng)
                    rec = dict(panel=panel, species=sp, lo_kb=a / 1000, hi_kb=b / 1000, cutoff="none" if cut is None else cut, n=q[3], r=r, r_lo=lo, r_hi=hi)
                    if cut == MAIN_CUT:
                        vals = [float(np.corrcoef(x[0], x[1])[0, 1]) for x in (fn(k, a, b) for k in randoms) if x is not None]
                        rec["random_removal_mean"] = np.mean(vals) if vals else np.nan
                    PAIRS.append(rec)
        print(sp, "correlations done", flush=True)

        # ---- profiles (5B)
        resp = e08.enhancer_sets(e42.sample(sp))[1]
        z = np.load(ana.DATA / ds / "enh_mat.npz", allow_pickle=True)
        assert len(resp) == len(z["resp_cls"])
        Rr = resp[["chr", "start", "end"]].astype({"chr": str}).merge(t[["chr", "start", "end", "R"]], on=["chr", "start", "end"], how="left").R.to_numpy()
        for cls in ("induced", "unchanged", "repressed"):
            for cut in (None,) + CUTS:
                sel = z["resp_cls"] == cls
                if cut is not None:
                    sel = sel & ~flagged(Rr, cut)
                bp, bn, hp, hn = e08.cap_loci(*[np.nan_to_num(z[k][sel].astype(float)) for k in ("resp_b_pos", "resp_b_neg", "resp_s_pos", "resp_s_neg")])
                B, H = (bp + bn).mean(0), (hp + hn).mean(0)
                centre, flank = (float(np.log2(H[q].mean() / B[q].mean())) for q in (np.abs(e08.X) <= 200, np.abs(e08.X) >= 1000))
                PROF.append(dict(species=sp, cls=cls, cutoff="none" if cut is None else cut, n=len(bp), within_200nt=centre, at_1000_to_2000nt=flank))

    # ---- membership in the published dog catalog (6D)
    run = matched_pairs_function()
    o = published_dog()
    s = e42.sample("dog")
    o["R"] = e49.ratio(s["dataset"], [s["baseline"], s["treated"]], o)
    deep = o.depth >= 20
    MEMB = []
    for cut in (None,) + CUTS:
        keep = deep if cut is None else deep & ~flagged(o.R.to_numpy(), cut)
        for rec in run(o[keep], "published dog catalog, >=20 reads"):
            MEMB.append(dict(rec, cutoff="none" if cut is None else cut,
                             pct_flagged=0.0 if cut is None else 100 * flagged(o.R[deep].to_numpy(), cut).mean()))
    print("membership done", flush=True)

    for name, rows in (("flagged", FLAG), ("clusters", CLUST), ("pairs", PAIRS), ("membership", MEMB), ("profiles", PROF)):
        common.atomic_write_csv(pd.DataFrame(rows), e42.OUT / f"runthrough_{name}.tsv", sep="\t")


if __name__ == "__main__":
    main()
