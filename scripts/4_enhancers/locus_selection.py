#!/usr/bin/env python3
"""
locus_selection.py -- the loci shown as genome tracks, and the shared y range of each (baseline and heat shock).

Per organism with a heat shock arm: four loci
  hsp        the most induced heat shock protein gene (name starts with HSP / DNAJ / SERPINH / CRYAB / BAG3)
  induced    the most induced other gene among the better expressed ones
  repressed  the most repressed gene among the better expressed ones (shorter than 60 kb)
  enhancer   the most induced enhancer of the pipeline's enhancer table
One y range for both conditions: 99.5th percentile of the binned signal of each strand, so a tall pause peak is clipped
rather than flattening the body. Signal is the policy-normalised 3' end track (spike-in siCPM or gene-end).
Options: --eclusters (the example enhancer clusters and the cluster nearest to MYC), --hsp70 (the HSP70 locus of every species).
Outputs: results/figure_data/tracks_summary.tsv, tracks_summary_ecluster.tsv, tracks_summary_hsp70.tsv (input of the track figures)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana

NAMED = re.compile(r"^(HSP|DNAJ|SERPINH|BAG3|CRYAB)", re.I)
UNNAMED = re.compile(r"^(Gm\d|LOC|LINC|lncRNA|ENS|MIR|SNOR)|Rik$|-AS\d")
BIN = 4
HSP70 = {"human": "HSPA1A", "dog": "HSP70", "mouse": "Hspa1a", "drosophila": "Hsp70Ab", "arabidopsis": "HSP70"}


def read(ds, cond, end, strand, chrom, lo, hi):
    kind, scale = ana.norm_scale(ds, cond)
    bw = pyBigWig.open(str(ana.track_path(ds, cond, end, strand, kind)))
    iv = bw.intervals(chrom, max(0, lo), min(hi, bw.chroms()[chrom])) or []
    bw.close()
    return [(a, b, v * scale) for a, b, v in iv]


def binned(iv, lo, hi):
    v = np.zeros(-(-(hi - lo) // BIN) * BIN)
    for a, b, x in iv:
        v[max(a, lo) - lo:min(b, hi) - lo] = abs(x)
    return v.reshape(-1, BIN).mean(axis=1)


def pick_loci(s):
    ds, m = s["dataset"], ana.hs_minutes(s)
    g, _ = ana.load(s)
    cls, de = ana.gene_classes(ds, m)
    d = de.join(cls.rename("cls")).reset_index()
    d = d.merge(g[["gene_id", "chr", "tss", "tes", "strand", "len"]], on="gene_id")
    d = d[(d.len < 60000) & (d.baseMean > d.baseMean.quantile(0.5)) & ~d.gene_name.astype(str).str.contains(UNNAMED)]
    out = []
    ind = d[d.cls == "induced"].sort_values("log2FoldChange", ascending=False)
    hsp = ind[ind.gene_name.astype(str).str.match(NAMED)]
    if len(hsp):
        out.append(("hsp", hsp.iloc[0]))
    other = ind[~ind.gene_name.astype(str).str.match(NAMED)]
    if len(other):
        out.append(("induced", other.iloc[0]))
    rep = d[d.cls == "repressed"].sort_values("log2FoldChange")
    if len(rep):
        out.append(("repressed", rep.iloc[0]))
    return out


def window_of(row, pad=3000):
    lo, hi = min(row.tss, row.tes), max(row.tss, row.tes)
    return row.chr, int(lo - pad), int(hi + pad)


def enhancer_locus(s):
    """Strongest induced enhancer that is a divergent pair: + strand signal downstream and - strand signal upstream of the centre
    (smaller of the two, heat shock), among the induced enhancers of 08 (cached matrices, same rows)."""
    import importlib
    ds, m = s["dataset"], ana.hs_minutes(s)
    if not s["treated"]:
        return None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    resp = importlib.import_module("enhancer_profiles").enhancer_sets(s)[1]
    f = ana.DATA / ds / "enh_mat.npz"
    if resp is None or not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    if len(z["resp_cls"]) != len(resp):
        return None
    c = z["resp_s_pos"].shape[1] // 2
    k = max(2, c // 10)
    div = np.minimum(z["resp_s_pos"][:, c:c + k].sum(1), z["resp_s_neg"][:, c - k:c].sum(1))
    e = resp.assign(div=div)
    e = e[(e.cls == "induced") & (e.baseMean > e.baseMean.quantile(0.7))]
    if e.empty:
        return None
    r = e.sort_values("div", ascending=False).iloc[0]
    c0 = int((r.start + r.end) // 2)
    return str(r["chr"]), c0 - 5000, c0 + 5000, f"enhancer_{r['chr']}_{c0}"


def locus_range(s, chrom, lo, hi):
    """(bottom, top) of the y axis shared by baseline and heat shock; room below only as far as the minus strand needs."""
    ds = s["dataset"]
    end = ana.signal_end(ds)
    vals = {"pos": [], "neg": []}
    for cond in (s["baseline"], s["treated"]):
        for strand in vals:
            vals[strand].append(binned(read(ds, cond, end, strand, chrom, lo, hi), lo, hi))

    def pct(strand):
        v = np.concatenate(vals[strand])
        return float(np.percentile(v[v > 0], 99.5)) if (v > 0).any() else 0.0
    up, dn = pct("pos"), pct("neg")
    top = max(up, dn, 1e-9)
    bottom = max(dn, 0.2 * top)
    top = max(up, 0.2 * top)
    return bottom, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--kind", help="only this locus kind: hsp, induced, repressed or enhancer")
    ap.add_argument("--eclusters", action="store_true", help="the strongest induced eCluster of each animal (results/figure_data table ecluster_examples.tsv from scripts/4_enhancers/ecluster_figure_data.py)")
    ap.add_argument("--hsp70", action="store_true", help="the HSP70 locus of every species (HSPA1A, HSP70, Hspa1a, Hsp70Ab, HSP70) instead of the automatically picked loci; writes tracks_summary_hsp70.tsv")
    args = ap.parse_args()
    rows = []
    for s in ana.samples(heat_shock_only=True):
        if args.only and s["species"] != args.only:
            continue
        loci = []
        for kind, r in pick_loci(s):
            chrom, lo, hi = window_of(r)
            loci.append((kind, f"{kind}_{r.gene_name}", chrom, lo, hi))
        el = enhancer_locus(s)
        if el:
            loci.append(("enhancer", el[3], el[0], el[1], el[2]))
        if args.kind:
            loci = [l for l in loci if l[0] == args.kind]
        if args.eclusters:
            tdir = Path(__file__).resolve().parents[2] / "results/tables/cross_species/ecluster_figure"
            ex = pd.read_csv(tdir / "ecluster_examples.tsv", sep="\t", dtype={"chr": str})
            ex = ex[ex.dataset == s["dataset"]]
            loci = []
            for _, e in ex.iterrows():
                nm = f"ecluster_{e.direction}"
                loci.append(("ecluster", nm, str(e["chr"]), int(e.start) - 1500, int(e.end) + 1500))
            # the cluster nearest to MYC / Myc within 500 kb, the best-known enhancer cluster (a super-enhancer of the MYC locus)
            mem = pd.read_csv(tdir / "ecluster_members.tsv", sep="\t", dtype={"chr": str})
            mem = mem[mem.dataset == s["dataset"]]
            gt = ana.genes_for(s["dataset"])[1]
            gm = gt[gt.gene_name.astype(str).str.upper() == "MYC"]
            if len(gm) and len(mem):
                gr = gm.iloc[0]
                cl = mem[mem.chr == str(gr.chr)].groupby("cluster").agg(lo=("start", "min"), hi=("end", "max"))
                cl = cl[(cl.lo < gr.end + 500000) & (cl.hi > gr.start - 500000)]
                if len(cl):
                    c = cl.index[0]
                    mm = mem[(mem.cluster == c)].sort_values("start")
                    loci.append(("ecluster", "ecluster_MYC", str(gr.chr), int(mm.start.min()) - 1500, int(mm.end.max()) + 1500))
                    print(s["species"], "MYC cluster", c, len(mm), "enhancers", flush=True)
            if not loci:
                continue
        if args.hsp70:
            gene = HSP70[s["species"]]
            gt = ana.genes_for(s["dataset"])[1]
            gr = gt[gt.gene_name == gene].iloc[0]
            chrom, lo, hi = window_of(gr)
            loci = [("hsp70", f"hsp70_{gene}", chrom, lo, hi)]
        for kind, name, chrom, lo, hi in loci:
            top = locus_range(s, chrom, lo, hi)
            rows.append({"species": s["species"], "locus": name, "kind": kind, "chrom": chrom, "start": lo, "end": hi,
                         "y_range": f"-{top[0]:.4g}..{top[1]:.4g}", "normalisation": ana.norm_label(s["dataset"])})
            print(s["species"], name, flush=True)
    pd.DataFrame(rows).to_csv(ana.DATA / ("tracks_summary_hsp70.tsv" if args.hsp70 else ("tracks_summary_ecluster.tsv" if args.eclusters else "tracks_summary.tsv")), sep="\t", index=False)


if __name__ == "__main__":
    main()
