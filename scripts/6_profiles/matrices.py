#!/usr/bin/env python3
"""
matrices.py -- per-gene signal matrices in transcript coordinates, baseline and stressed.

Anchor of each gene: the +1 nt called in gene_calls.py, or the annotated TSS when no +1 nt was called
(flag has_tsn). All windows use the policy-normalised 3' end track of the merged condition
(spike-in siCPM where the dataset has a spike-in, the pipeline's gene-end track otherwise).

P5s, P5a   600 bins of 5 nt, -1000..+2000 from the anchor; sense and antisense (opposite strand, same window)
P1         250 bins of 1 nt, -50..+200 from the anchor, sense
B          100 bins, the gene body from +1000 to 500 nt before the annotated TES (NaN if shorter than 500 nt)
C          280 bins of 25 nt, -1000..+6000 from the annotated TES, sense (CPS and termination window)
Values are mean signal per nt in the bin.

Writes data/<dataset>/mat_<base|stress>.npz (all genes of calls_genes.tsv.gz, same order).
`--bn` writes only matbn_<base|stress>.npz: BN, the scaled body from the species-specific nt-resolution end (ana.NT_END).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana


def extract(ds, cond, calls):
    """All matrices of one condition, chromosome by chromosome (each bigWig is read once)."""
    sigs = ana.open_condition(ds, cond)
    n = len(calls)
    M = {"P5s": np.full((n, len(ana.P5E) - 1), np.nan, np.float32), "P5a": np.full((n, len(ana.P5E) - 1), np.nan, np.float32),
         "P1": np.full((n, len(ana.P1E) - 1), np.nan, np.float32), "B": np.full((n, ana.NBODY), np.nan, np.float32),
         "C": np.full((n, len(ana.CE) - 1), np.nan, np.float32),
         "B2": np.full((n, ana.NBODY), np.nan, np.float32)}
    anchor = np.where(calls.tsn.notna(), calls.tsn, calls.tss).astype(np.int64)
    for chrom, cg in calls.groupby("chr", sort=False):
        for strand in ("+", "-"):
            idx = cg.index[cg.strand == strand].to_numpy()
            if idx.size == 0:
                continue
            sense, anti = (sigs["pos"], sigs["neg"]) if strand == "+" else (sigs["neg"], sigs["pos"])
            a = anchor[idx]
            st = [strand] * idx.size
            M["P5s"][idx] = sense.bins(chrom, a, st, ana.P5E)
            M["P5a"][idx] = anti.bins(chrom, a, st, ana.P5E)
            M["P1"][idx] = sense.bins(chrom, a, st, ana.P1E)
            tes = calls.tes.to_numpy()[idx].astype(np.int64)
            tes_rel = (tes - a) if strand == "+" else (a - tes)
            b0, b1 = np.full(idx.size, float(ana.BODY_START)), tes_rel + ana.BODY_END_OFF
            ok = (b1 - b0) >= 500
            if ok.any():
                edges = b0[ok, None] + (b1[ok] - b0[ok])[:, None] * np.linspace(0, 1, ana.NBODY + 1)[None, :]
                M["B"][idx[ok]] = sense.bins(chrom, a[ok], [strand] * int(ok.sum()), edges)
            M["C"][idx] = sense.bins(chrom, tes, st, ana.CE)
            # B2: the gene body between the +250 nt and the TES - 400 nt (windows of the symmetric metaprofile)
            c0, c1 = np.full(idx.size, 250.0), tes_rel - 400.0
            ok2 = (c1 - c0) >= 500
            if ok2.any():
                e2 = c0[ok2, None] + (c1[ok2] - c0[ok2])[:, None] * np.linspace(0, 1, ana.NBODY + 1)[None, :]
                M["B2"][idx[ok2]] = sense.bins(chrom, a[ok2], [strand] * int(ok2.sum()), e2)
    for s in sigs.values():
        s.close()
    return M, anchor


def clean_termination(ds, calls, span=6000):
    """True where no other annotated gene overlaps the `span` nt downstream of the gene's annotated TES."""
    _, allg = ana.genes_for(ds)
    out = np.ones(len(calls), bool)
    lim = {c: (np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()) for c, g in allg.groupby("chr")}
    for c, cg in calls.groupby("chr"):
        if c not in lim:
            continue
        s0, e0 = lim[c]
        o = np.argsort(s0)
        s0, pm = s0[o], np.maximum.accumulate(e0[o])
        tes = cg.tes.to_numpy()
        plus = (cg.strand == "+").to_numpy()
        lo = np.where(plus, tes + 1, tes - span)
        hi = np.where(plus, tes + span, tes - 1)
        k = np.searchsorted(s0, hi, side="right")
        out[cg.index.to_numpy()] = ~((k > 0) & (pm[np.maximum(k - 1, 0)] >= lo))
    return out


def extract_bn(ds, cond, calls, start):
    """BN: 100 bins from `start` nt after the anchor to 500 nt before the TES (the scaled body of metaprofiles, which
    starts where the species-specific nt-resolution window ends). NaN if the body is shorter than MIN_BODY."""
    sigs = ana.open_condition(ds, cond)
    bn = np.full((len(calls), ana.NBODY), np.nan, np.float32)
    anchor = np.where(calls.tsn.notna(), calls.tsn, calls.tss).astype(np.int64)
    for chrom, cg in calls.groupby("chr", sort=False):
        for strand in ("+", "-"):
            idx = cg.index[cg.strand == strand].to_numpy()
            if idx.size == 0:
                continue
            sense = sigs["pos"] if strand == "+" else sigs["neg"]
            a = anchor[idx]
            tes = calls.tes.to_numpy()[idx].astype(np.int64)
            b1 = ((tes - a) if strand == "+" else (a - tes)) + ana.BODY_END_OFF
            b0 = np.full(idx.size, float(start))
            ok = (b1 - b0) >= ana.MIN_BODY
            if ok.any():
                e = b0[ok, None] + (b1[ok] - b0[ok])[:, None] * np.linspace(0, 1, ana.NBODY + 1)[None, :]
                bn[idx[ok]] = sense.bins(chrom, a[ok], [strand] * int(ok.sum()), e)
    for x in sigs.values():
        x.close()
    return bn


def run_bn(s):
    ds = s["dataset"]
    start = ana.NT_END[s["species"]]
    calls = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
    for tag, cond in (("base", s["baseline"]), ("stress", s["treated"])):
        if not cond:
            continue
        print(f"{ds} {tag} BN from +{start}", flush=True)
        tmp = ana.DATA / ds / f"matbn_{tag}.tmp.npz"
        np.savez_compressed(tmp, BN=extract_bn(ds, cond, calls, start), start=start)
        tmp.replace(ana.DATA / ds / f"matbn_{tag}.npz")


def run(s, tag_filter=None):
    ds = s["dataset"]
    calls = pd.read_csv(ana.DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
    span = 6000
    clean = clean_termination(ds, calls, span)
    if clean.mean() < 0.15:      # compact genomes (fly, Arabidopsis): shorter clean window, and the plots stop there
        span = 2000
        clean = clean_termination(ds, calls, span)
    clean400 = clean_termination(ds, calls, 400)
    print(f"{ds}: clean {span} nt termination window for {clean.sum()} of {len(calls)} genes; 400 nt: {clean400.sum()}", flush=True)
    for tag, cond in (("base", s["baseline"]), ("stress", s["treated"])):
        if not cond or (tag_filter and tag != tag_filter):
            continue
        print(f"{ds} {tag} {cond}: {len(calls)} genes, normalisation {ana.norm_scale(ds, cond)}", flush=True)
        M, anchor = extract(ds, cond, calls)
        tmp = ana.DATA / ds / f"mat_{tag}.tmp.npz"
        np.savez_compressed(tmp, gene_id=calls.gene_id.to_numpy().astype(str), anchor=anchor,
                            has_tsn=calls.tsn.notna().to_numpy(), clean_cps=clean, clean_cps400=clean400, clean_span=span, **M)
        tmp.replace(ana.DATA / ds / f"mat_{tag}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--tag")
    ap.add_argument("--bn", action="store_true", help="only the scaled body that starts at the species nt-resolution end (matbn_*.npz)")
    args = ap.parse_args()
    if args.bn:
        for s in ana.samples():
            if not args.only or args.only == s["species"]:
                run_bn(s)
        return
    todo = ana.samples()
    todo.append(ana.celastrol_sample())
    for s in todo:
        key = s["species"] if "celastrol" not in s["dataset"] else s["label"]
        if args.only and args.only != key:
            continue
        run(s, args.tag)


if __name__ == "__main__":
    main()
