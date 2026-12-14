#!/usr/bin/env python3
"""
ecluster_figure_data.py -- per-enhancer and per-cluster tables behind the enhancer-cluster figure (the plots of the dog study, Fig. 6D, 6E, 6B).

Clusters are called as in ecluster_controls.py (published eClusterer rule, ported in eclusters_published.py) on all enhancers with a finite log2 fold change.
Per sample:
  ecluster_members.tsv    one row per member enhancer: cluster id, enhancer log2 fold change, cluster mean and median log2 fold change, and its reads
                          in the merged baseline BAM (all primary alignments, and those with MAPQ >= 10)
  ecluster_histogram.tsv  one row per cluster: concordance (share of members whose change has the sign of the cluster median, as in the dog study's
                          'fraction of enhancers with matched change') for the cluster, for one position-matched and one expression-matched control group of
                          the same size (seeded draw), and the cluster's size and mean change
  ecluster_examples.tsv   per sample the strongest induced and strongest repressed cluster among clusters with at least 5 enhancers and concordance of at
                          least 0.8 whose member reads are mostly unique (at least half with MAPQ >= 10; clusters in repeats are not drawn): coordinates, member enhancers (start, end, log2 fold change, baseMean) in position order
Outputs: tables/cross_species/ecluster_figure/*.tsv
Run: python3 ecluster_figure_data.py --results-dir R --manifest-dir M --outdir O
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import cohort_samples  # noqa: E402
import common  # noqa: E402

spec = importlib.util.spec_from_file_location("ecc", HERE / "ecluster_controls.py")
ecc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ecc)
ecp = ecc.ecp


MIN_UNIQUE = 0.5      # example clusters only: share of the members' reads with MAPQ >= MIN_MAPQ
MIN_MAPQ = 10


def read_counts(bam, scratch, regions):
    """(primary reads, reads with MAPQ >= MIN_MAPQ) of every region in `bam`; the BAM is linked and indexed in `scratch`."""
    import pysam
    link = scratch / bam.parents[2].name / bam.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(bam)
    if not common.is_fresh(Path(f"{link}.bai"), bam):
        pysam.index(str(link))
    out = []
    with pysam.AlignmentFile(str(link)) as sam:
        for r in regions.itertuples():
            mapq = [x.mapping_quality for x in sam.fetch(r.chr, r.start, r.end) if not x.flag & 0x904]
            out.append((len(mapq), sum(q >= MIN_MAPQ for q in mapq)))
    return np.array(out).reshape(-1, 2)


def one_sample(ed, rng, counts):
    enh = ecp.sort_enh(ed.rename(columns={"chrom": "chr"}).reset_index(drop=True))
    cl = ecp.eclusters(enh[["chr", "start", "end"]], enh["pass"].to_numpy(bool) if "pass" in enh else None)
    mem = [m for m in ecp.members(cl, enh) if len(m)]
    if len(mem) < ecc.MIN_CLUSTERS:
        return None
    lfc = enh["log2FoldChange"].to_numpy()
    genic = enh["genic"].to_numpy() if "genic" in enh else np.zeros(len(enh), bool)
    base = np.log10(enh["baseMean"].to_numpy() + 1)
    inc = np.zeros(len(enh), bool)
    for m in mem:
        inc[m] = True
    chrom = enh["chr"].to_numpy()
    cs = np.concatenate([[0], np.cumsum(inc.astype(int))])
    change = np.concatenate([[0], np.cumsum(chrom[1:] != chrom[:-1])])
    pool = np.where(~inc)[0]
    dec = np.digitize(base, np.quantile(base, np.linspace(0, 1, 11)[1:-1]))
    pool_by_dec = {d: pool[dec[pool] == d] for d in range(10)}

    def run_starts(n):
        i = np.arange(len(enh) - n + 1)
        ok = (cs[i + n] - cs[i] == 0) & (change[i + n - 1] == change[i])
        return i[ok]

    starts = {n: run_starts(n) for n in {len(m) for m in mem}}
    members, hist, examples = [], [], []
    for cid, m in enumerate(mem):
        n = len(m)
        x = lfc[m]
        conc, _, _ = ecc.stats(x)
        if len(starts[n]):
            s = rng.choice(starts[n])
            pos = ecc.stats(lfc[s:s + n])[0]
        else:
            pos = np.nan
        idx = np.array([rng.choice(pool_by_dec[dec[j]]) if len(pool_by_dec[dec[j]]) else rng.choice(pool) for j in m])
        exp = ecc.stats(lfc[idx])[0]
        hist.append({"cluster": cid, "n_enhancers": n, "mean_log2fc": float(x.mean()), "median_log2fc": float(np.median(x)), "concordance": float(conc),
                     "concordance_position_control": float(pos), "concordance_expression_control": float(exp)})
        for j in m:
            members.append({"cluster": cid, "chr": chrom[j], "start": int(enh["start"].iloc[j]), "end": int(enh["end"].iloc[j]), "log2fc": float(lfc[j]),
                            "baseMean": float(enh["baseMean"].iloc[j]), "genic": bool(genic[j]), "cluster_mean_log2fc": float(x.mean()), "cluster_median_log2fc": float(np.median(x))})
    h = pd.DataFrame(hist)
    mm_all = pd.DataFrame(members)
    mm_all[["reads", "reads_unique"]] = counts(mm_all)
    span = mm_all.groupby("cluster").agg(lo=("start", "min"), hi=("end", "max"), signal=("baseMean", "sum"), genic_frac=("genic", "mean"),
                                         reads=("reads", "sum"), reads_unique=("reads_unique", "sum"))
    h = h.join(span, on="cluster")
    h["span"] = h.hi - h.lo
    h["unique_frac"] = h.reads_unique / h.reads.clip(lower=1)
    mappable = h.unique_frac >= MIN_UNIQUE
    # readable examples: compact (at most 16 kb), at least 5 enhancers, concordance of at least 0.8, ranked by the baseMean (signal) of the members
    ok = h[mappable & (h.n_enhancers >= 5) & (h.concordance >= 0.8) & (h.span <= 16000) & (h.mean_log2fc.abs() >= 0.7)]
    ok_all = ok
    loose = h[mappable & (h.n_enhancers >= 5) & (h.concordance >= 0.7) & (h.span <= 25000) & (h.mean_log2fc.abs() >= 0.5)]

    def pick_dir(sign):
        c = ok_all[(ok_all.median_log2fc > 0) if sign > 0 else (ok_all.median_log2fc < 0)]
        if not len(c):                                   # no cluster meets the strict rule: relax concordance, span and fold change
            c = loose[(loose.median_log2fc > 0) if sign > 0 else (loose.median_log2fc < 0)]
        if not len(c):
            return c
        lim = 0.2 if (c.genic_frac <= 0.2).any() else c.genic_frac.min() + 0.2        # as intergenic as the data allow
        return c[c.genic_frac <= lim].sort_values("signal", ascending=False)
    for direction, pick in (("induced", pick_dir(1)), ("repressed", pick_dir(-1))):
        if len(pick):
            c = int(pick.iloc[0].cluster)
            mm = mm_all[mm_all.cluster == c].sort_values("start")
            examples.append({"direction": direction, "cluster": c, "chr": mm.chr.iloc[0], "start": int(mm.start.min()), "end": int(mm.end.max()), "n_enhancers": len(mm),
                             "mean_log2fc": float(mm.cluster_mean_log2fc.iloc[0]), "genic_frac": float(mm.genic.mean()),
                             "enhancers": json.dumps([[int(a), int(b), round(float(l), 2), round(float(bm), 1)] for a, b, l, bm in zip(mm.start, mm.end, mm.log2fc, mm.baseMean)])})
    return mm_all, h, examples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--min-reads", type=float, default=0.0, help="published expression filter: a cluster keeps its enhancers with at least this many raw reads on both strands (baseline or heat shock) and needs five of them")
    ap.add_argument("--no-filter", action="append", default=[], help="datasets that keep all enhancers although --min-reads is set (Arabidopsis: a shallow GRO-seq dataset, outside the calibration of the filter on dog PRO-seq)")
    ap.add_argument("--quantile", action="append", default=[], metavar="DATASET=Q", help="keep only the enhancers of DATASET with baseMean at least the Q quantile (dense call sets: Drosophila)")
    ap.add_argument("--intergenic", action="store_true", help="cluster only enhancers that overlap no annotated gene (same as ecluster_controls.py --intergenic)")
    a = ap.parse_args()
    out = Path(a.outdir)
    figdir, tabdir = common.script_output_dirs(out, "ecluster_figure_intergenic" if a.intergenic else "ecluster_figure")
    rng = np.random.default_rng(7)
    mem_all, hist_all, ex_all = [], [], []
    for smp in cohort_samples.samples(a.results_dir, a.manifest_dir):
        ds = smp["dataset"]
        if smp["treated"] is None:
            continue
        tpath = out / "tables" / ds / "enhancer_de" / f"enhancer_de_replicate_{ds}.tsv"
        if not tpath.exists():
            continue
        tp = float(smp["treated"].rsplit("_merged", 1)[0].rsplit("_", 1)[1].replace("_", "."))
        ed = pd.read_csv(tpath, sep="\t", dtype={"chrom": str}, low_memory=False)
        ed = ed[(ed["rule"] == "all") & (ed["norm_variant"] == "primary") & (ed["treated_timepoint_min"].astype(float) == tp)]
        ed = ed[np.isfinite(ed["log2FoldChange"]) & ed["baseMean"].notna()][["chrom", "start", "end", "baseMean", "log2FoldChange"]].reset_index(drop=True)
        n_all = len(ed)
        if a.min_reads and ds not in a.no_filter:
            sc = pd.read_csv(out / "tables" / "cross_species" / "enhancer_strand_counts" / f"{ds}.tsv", sep="\t", dtype={"chrom": str})
            sc["pass"] = ((sc.base_pos >= a.min_reads) & (sc.base_neg >= a.min_reads)) | ((sc.hs_pos >= a.min_reads) & (sc.hs_neg >= a.min_reads))
            ed = ed.merge(sc[["chrom", "start", "end", "pass"]], on=["chrom", "start", "end"], how="left")
            ed["pass"] = ed["pass"].fillna(False).astype(bool)
        qd = dict(x.split("=") for x in a.quantile)
        if ds in qd:
            ed = ed[ed["baseMean"] >= ed["baseMean"].quantile(float(qd[ds]))].reset_index(drop=True)
        ed = ed.assign(genic=ecc.genic_mask(a.results_dir, ds, ed))
        if a.intergenic:
            ed = ed[~ed.genic].reset_index(drop=True)
        bam = Path(a.results_dir) / ds / "02_alignments" / "_merged" / f"{smp['baseline']}.bam"
        r = one_sample(ed, rng, lambda m: read_counts(bam, out / "tmp" / "bam_index", m))
        if r is None:
            print(smp["label"], "fewer than 5 clusters; skipped")
            continue
        mem, hist, ex = r
        mem_all.append(mem.assign(sample=smp["label"], dataset=ds, n_enhancers_all=n_all, n_enhancers_tested=len(ed)))
        hist_all.append(hist.assign(sample=smp["label"], dataset=ds))
        ex_all += [dict(e, sample=smp["label"], dataset=ds) for e in ex]
        print(smp["label"], "clusters", len(hist), "examples", [e["direction"] for e in ex], flush=True)
    common.atomic_write_csv(pd.concat(mem_all), tabdir / "ecluster_members.tsv", sep="\t")
    common.atomic_write_csv(pd.concat(hist_all), tabdir / "ecluster_histogram.tsv", sep="\t")
    common.atomic_write_csv(pd.DataFrame(ex_all), tabdir / "ecluster_examples.tsv", sep="\t")


if __name__ == "__main__":
    main()
