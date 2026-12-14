#!/usr/bin/env python3
"""
ecluster_controls.py -- Do enhancers in an eCluster respond in unison, more than control enhancers do?

Idea (Himanen 2025, dog): enhancers inside an eCluster gain or lose Pol II together, and the clearest gains
and losses sit in eClusters. The paper compares them with position-matched and expression-matched controls.
Here the claim is tested on the enhancer_de table (per-replicate DESeq2 over the union enhancer set).

Clusters: the published eClusterer rule, as ported in eclusters_published.py (neighbours within 12.5 kb,
extension 2 kb, >= 5 enhancers), run on all tested enhancers of the sample (finite log2FC), sorted by position.

Per cluster with n member enhancers:
  concordance   share of members whose log2FC has the sign of the cluster's median log2FC (0.5 to 1)
  spread        standard deviation of member log2FC
  magnitude     absolute median log2FC of the members
Controls draw, for every cluster, a group of the same n non-clustered enhancers:
  position-matched    n consecutive non-clustered enhancers on one chromosome (a random run)
  expression-matched  n random non-clustered enhancers, each from the same baseMean decile as one member
Each draw repeats over all clusters; the mean of each statistic is one control value. 1000 draws.
One-sided empirical p: (1 + draws at least as extreme) / 1001; extreme is higher for concordance and
magnitude, lower for spread.

Needs outdir/tables/<ds>/enhancer_de/enhancer_de_replicate_<ds>.tsv for the sample (run enhancer_de first).
Samples with fewer than 5 clusters are skipped.

Outputs: tables/cross_species/ecluster_controls/{summary,clusters}.tsv,
         figures/cross_species/ecluster_controls/ecluster_controls.png
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import cohort_samples  # noqa: E402
from tracks import find_genome_build_dir, load_gene_catalog  # noqa: E402
import common  # noqa: E402
from style import apply_style, savefig  # noqa: E402

_spec = importlib.util.spec_from_file_location("ecp", Path(__file__).resolve().parent / "eclusters_published.py")
ecp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ecp)

DRAWS, MIN_CLUSTERS = 1000, 5


def random_cluster_count(enh, rng, n=40):
    """Mean and sd of the number of clusters when the same enhancers (same widths, same number per chromosome) are placed uniformly at random over the
    span they occupy on their chromosome. The cluster rule counts clusters in any dense call set, so the observed number is only meaningful against this."""
    out = []
    for _ in range(n):
        rows = []
        for c, g in enh.groupby("chr"):
            lo, hi = g.start.min(), g.end.max()
            w = (g.end - g.start).to_numpy()
            st = rng.integers(lo, max(lo + 1, hi - int(w.max())), len(g))
            rows.append(pd.DataFrame({"chr": c, "start": st, "end": st + w, "pass": g["pass"].to_numpy() if "pass" in g else True}))
        sh = ecp.sort_enh(pd.concat(rows))
        out.append(len(ecp.eclusters(sh[["chr", "start", "end"]], sh["pass"].to_numpy(bool) if "pass" in sh else None)))
    return float(np.mean(out)), float(np.std(out))


def genic_mask(results_dir, ds, ed):
    """True for enhancers that overlap the body of any annotated gene (either strand). Such enhancers can follow the transcription of their host
    gene, so the cluster analysis is also run on intergenic enhancers only (--intergenic)."""
    _, gpath = find_genome_build_dir(results_dir, ds)
    g = load_gene_catalog(gpath)
    out = np.zeros(len(ed), bool)
    chrom = ed["chrom"].astype(str).to_numpy()
    st, en = ed["start"].to_numpy(), ed["end"].to_numpy()
    for c in np.unique(chrom):
        ge = g[g["chr"] == c]
        if not len(ge):
            continue
        gs, gend = ge["start"].to_numpy(), ge["end"].to_numpy()
        o = np.argsort(gs)
        gs, gend = gs[o], gend[o]
        cm = np.maximum.accumulate(gend)
        idx = np.flatnonzero(chrom == c)
        j = np.searchsorted(gs, en[idx], side="right")           # genes starting before the enhancer end
        out[idx] = (j > 0) & (cm[np.maximum(j - 1, 0)] > st[idx])
    return out
METRICS = [("concordance", "higher"), ("spread", "lower"), ("magnitude", "higher")]


def stats(x):
    med = np.median(x)
    conc = np.mean(np.sign(x) == np.sign(med)) if med != 0 else max((x > 0).mean(), (x < 0).mean())
    return conc, np.std(x), abs(med)


def run_sample(ed, rng):
    enh = ecp.sort_enh(ed.rename(columns={"chrom": "chr"}).reset_index(drop=True))
    cl = ecp.eclusters(enh[["chr", "start", "end"]], enh["pass"].to_numpy(bool) if "pass" in enh else None)
    mem = [m for m in ecp.members(cl, enh) if len(m)]
    if len(mem) < MIN_CLUSTERS:
        return None
    lfc = enh["log2FoldChange"].to_numpy()
    base = np.log10(enh["baseMean"].to_numpy() + 1)
    inc = np.zeros(len(enh), bool)
    for m in mem:
        inc[m] = True
    obs = np.array([stats(lfc[m]) for m in mem])
    # position-matched: starts of runs of n non-clustered enhancers on one chromosome
    chrom = enh["chr"].to_numpy()
    cs = np.concatenate([[0], np.cumsum(inc.astype(int))])
    change = np.concatenate([[0], np.cumsum(chrom[1:] != chrom[:-1])])

    def run_starts(n):
        i = np.arange(len(enh) - n + 1)
        ok = (cs[i + n] - cs[i] == 0) & (change[i + n - 1] == change[i])
        return i[ok]

    starts = {n: run_starts(n) for n in {len(m) for m in mem}}
    pool = np.where(~inc)[0]
    dec = np.digitize(base, np.quantile(base, np.linspace(0, 1, 11)[1:-1]))
    pool_by_dec = {d: pool[dec[pool] == d] for d in range(10)}
    ctrl = {"position": [], "expression": []}
    for _ in range(DRAWS):
        pos, exp = [], []
        for m in mem:
            n = len(m)
            if len(starts[n]):
                s = rng.choice(starts[n])
                pos.append(stats(lfc[s:s + n]))
            idx = np.array([rng.choice(pool_by_dec[dec[j]]) if len(pool_by_dec[dec[j]]) else rng.choice(pool) for j in m])
            exp.append(stats(lfc[idx]))
        if len(pos) == len(mem):
            ctrl["position"].append(np.mean(pos, axis=0))
        ctrl["expression"].append(np.mean(exp, axis=0))
    ctrl = {k: np.array(v) for k, v in ctrl.items() if len(v)}
    cl_tab = pd.DataFrame({"chr": [enh["chr"].iloc[m[0]] for m in mem], "start": [int(enh["start"].iloc[m].min()) for m in mem],
                           "end": [int(enh["end"].iloc[m].max()) for m in mem], "n_enhancers": [len(m) for m in mem],
                           "concordance": obs[:, 0], "spread": obs[:, 1], "magnitude": obs[:, 2]})
    return obs.mean(axis=0), ctrl, cl_tab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--min-reads", type=float, default=0.0, help="the published expression filter: a cluster is kept when at least five of its enhancers have at least this many raw reads on both strands, at baseline or after heat shock (enhancer_strand_counts.py; 8 reproduces the dog catalog best); outputs go to ecluster_controls_r<reads>")
    ap.add_argument("--quantile", type=float, default=0.0, help="keep only enhancers whose baseMean is at least this quantile of their dataset (a stand-in for the published expression filter); outputs go to ecluster_controls_q<quantile>")
    ap.add_argument("--intergenic", action="store_true", help="drop enhancers that overlap an annotated gene before clustering; outputs go to ecluster_controls_intergenic")
    a = ap.parse_args()
    out = Path(a.outdir)
    figdir, tabdir = common.script_output_dirs(out, "ecluster_controls" + ("_intergenic" if a.intergenic else "") + (f"_q{int(100 * a.quantile)}" if a.quantile else "") + (f"_r{int(a.min_reads)}" if a.min_reads else ""))
    rng = np.random.default_rng(1)
    rows, clusters, plots = [], [], []
    for smp in cohort_samples.samples(a.results_dir, a.manifest_dir):
        ds = smp["dataset"]
        if (a.dataset and ds not in a.dataset) or smp["treated"] is None:
            continue
        tpath = out / "tables" / ds / "enhancer_de" / f"enhancer_de_replicate_{ds}.tsv"
        if not tpath.exists():
            print(f"{smp['label']}: no enhancer_de table; skipped")
            continue
        tp = float(smp["treated"].rsplit("_merged", 1)[0].rsplit("_", 1)[1].replace("_", "."))
        ed = pd.read_csv(tpath, sep="\t", dtype={"chrom": str}, low_memory=False)
        ed = ed[(ed["rule"] == "all") & (ed["norm_variant"] == "primary") & (ed["treated_timepoint_min"].astype(float) == tp)]
        ed = ed[np.isfinite(ed["log2FoldChange"]) & ed["baseMean"].notna()][["chrom", "start", "end", "baseMean", "log2FoldChange"]]
        n_all = len(ed)
        if a.min_reads:
            sc = pd.read_csv(out / "tables" / "cross_species" / "enhancer_strand_counts" / f"{ds}.tsv", sep="\t", dtype={"chrom": str})
            sc["pass"] = ((sc.base_pos >= a.min_reads) & (sc.base_neg >= a.min_reads)) | ((sc.hs_pos >= a.min_reads) & (sc.hs_neg >= a.min_reads))
            ed = ed.merge(sc[["chrom", "start", "end", "pass"]], on=["chrom", "start", "end"], how="left")
            ed["pass"] = ed["pass"].fillna(False).astype(bool)
            print(f"{smp['label']}: {int(ed['pass'].sum())} of {len(ed)} enhancers pass {a.min_reads:g} reads on both strands", flush=True)
        if a.quantile:
            ed = ed[ed["baseMean"] >= ed["baseMean"].quantile(a.quantile)].reset_index(drop=True)
        if a.intergenic:
            ed = ed[~genic_mask(a.results_dir, ds, ed)]
            print(f"{smp['label']}: {n_all - len(ed)} of {n_all} enhancers overlap a gene and are dropped ({100 * (n_all - len(ed)) / n_all:.0f}%)", flush=True)
        r = run_sample(ed, rng)
        if r is None:
            print(f"{smp['label']}: fewer than {MIN_CLUSTERS} eClusters; skipped")
            continue
        obs, ctrl, cl_tab = r
        row = {"sample": smp["label"], "n_enhancers_all": n_all, "n_enhancers_tested": len(ed), "n_clusters": len(cl_tab),
               "median_enhancers_per_cluster": float(cl_tab["n_enhancers"].median())}
        for j, (met, better) in enumerate(METRICS):
            row[f"{met}_observed"] = obs[j]
            for k, c in ctrl.items():
                row[f"{met}_{k}_control_mean"] = float(c[:, j].mean())
                hit = (c[:, j] >= obs[j]) if better == "higher" else (c[:, j] <= obs[j])
                row[f"{met}_{k}_p"] = (1 + int(hit.sum())) / (len(c) + 1)
        enh_sorted = ecp.sort_enh(ed.rename(columns={"chrom": "chr"}).reset_index(drop=True))
        rm, rsd = random_cluster_count(enh_sorted, rng)
        row["clusters_random_placement_mean"], row["clusters_random_placement_sd"] = rm, rsd
        rows.append(row)
        clusters.append(cl_tab.assign(sample=smp["label"]))
        plots.append((smp["label"], obs, ctrl))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    if not rows:
        print("nothing to report")
        return
    common.atomic_write_csv(pd.DataFrame(rows), tabdir / "summary.tsv", sep="\t")
    common.atomic_write_csv(pd.concat(clusters), tabdir / "clusters.tsv", sep="\t")
    apply_style()
    fig, axes = plt.subplots(len(plots), 3, figsize=(10, 2.6 * len(plots)), squeeze=False)
    colors = {"position": "#2c7fb8", "expression": "#e69f00"}
    for i, (name, obs, ctrl) in enumerate(plots):
        for j, (met, _) in enumerate(METRICS):
            ax = axes[i, j]
            for k, c in ctrl.items():
                ax.hist(c[:, j], bins=30, alpha=0.6, color=colors[k], label=f"{k}-matched controls")
            ax.axvline(obs[j], color="#c0392b", lw=1.6, label="eClusters")
            ax.set_xlabel(met)
            if j == 0:
                ax.set_ylabel(f"{name}\ndraws")
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    savefig(fig, figdir / "ecluster_controls.png")


if __name__ == "__main__":
    main()
