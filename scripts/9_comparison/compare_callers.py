#!/usr/bin/env python3
"""Score TrackTx and PINTS call sets with one set of rules.

TrackTx call sets: results/figure_data/detector_tuning/beds (orientation-fixed caller, merged baseline and heat shock, one setting at a time).
PINTS call sets:   results/comparison/pints/<species>_<condition>/<point>/p_*_divergent_peaks.bed (run_pints.py).
Both are scored on the union of the two conditions, as tuning_sweep.py does for TrackTx alone.

Two footprints, so that wide merged calls do not win by covering more ground:
  native   the interval each tool reports
  centre   a 1 kb window around the centre of the call (for PINTS, the midpoint of the plus and minus summits)
Evidence (a call is 'supported' when its footprint overlaps it):
  human: ENCODE K562 H3K27ac peaks (lifted to hs1) and K562 GRO-cap divergent initiation sites (cap_evidence.py); dog: published DH82 enhancers.
Recall: share of evidence found by distal calls (cap sites with at least 20 cap reads on both strands; H3K27ac peaks; published enhancers).
Random: calls of the same footprint placed 5 times over the genome outside 1 kb of annotated starts.

usage: compare_callers.py --results <pipeline results>   -> results/comparison/results/caller_scores.tsv
"""
import argparse
import importlib.util
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("COMPARISON_DIR", ROOT / "results/comparison"))   # BAM copies, tool outputs, tables
spec = importlib.util.spec_from_file_location("ts", ROOT / "scripts/4_enhancers/tuning_sweep.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

BEDS = ROOT / "results/figure_data/detector_tuning/beds"
SPECIES = {"human": dict(ds="human_K562_GSE89230_2017", bam="bams/k562_nhs.bam", conds=("nhs",), tcond="no_heat_shock_0_merged"),
           "dog": dict(ds="dog_DH82_GSE274105", bam="bams/dog_nhs.bam", conds=("nhs",), tcond="no_heat_shock_0_merged"),
           "mouse": dict(ds="mouse_MEF_GSE183243", bam="bams/mouse_nhs.bam", conds=("nhs",), tcond="WT_control_0_merged"),
           "fly": dict(ds="drosophila_S2Rplus_GSE244231", bam="bams/fly_nhs.bam", conds=("nhs",), tcond="no_heat_shock_0_merged")}
PINTS_TAG = {"human": "k562", "dog": "dog", "mouse": "mouse", "fly": "fly"}
OTHER = WORK / "tracktx_other"
PRESETS = {"threshold10": "strong promoters", "default": "balanced", "fdr0.05": "confident", "threshold2": "find all"}
SETTINGS = ["default", *(f"threshold{v}" for v in (2, 5, 10, 25, 50, 100)), *(f"fdr{v}" for v in (0.05, 0.2, 0.5, 1.0)),
            *(f"balance{v}" for v in (0.1, 0.25, 0.5)), *(f"nt_window{v}" for v in (100, 250, 1000)), *(f"merge_gap{v}" for v in (0, 500))]
PINTS_POINTS = ["default", "sensitive"]
HALF = 500


def tracktx(species, setting):
    parts = []
    for c in SPECIES[species]["conds"]:
        f = OTHER / f"{species}_{setting}.bed" if species in ("mouse", "fly") else BEDS / f"{species}_{SPECIES[species]['tcond']}_{setting}.bed"
        d = ts.read_intervals(f) if f.stat().st_size else pd.DataFrame(columns=["chr", "start", "end"])
        parts.append(d.assign(centre=(d.start + d.end) // 2))
    return pd.concat(parts, ignore_index=True)


def pints(species, point, tier):
    parts = []
    for c in SPECIES[species]["conds"]:
        fs = list((WORK / "pints" / f"{PINTS_TAG[species]}_{c}" / point).glob("p_*_divergent_peaks.bed"))
        if not fs:
            return None
        d = pd.read_csv(fs[0], sep="\t", header=None, names=["chr", "start", "end", "tier", "s1", "s2"], dtype={"chr": str})
        if tier == "stringent":
            d = d[d.tier.str.contains("Stringent")]
        parts.append(d.assign(centre=(d.s1 + d.s2) // 2)[["chr", "start", "end", "centre"]])
    return pd.concat(parts, ignore_index=True)


def footprint(d, mode):
    if mode == "centre":
        return pd.DataFrame({"chr": d.chr, "start": d.centre - HALF, "end": d.centre + HALF}).reset_index(drop=True)
    return d[["chr", "start", "end"]].reset_index(drop=True)


def fly_h3k27ac():
    """S2 wild-type H3K27ac MACS peaks (GEO GSM1017404, fold enrichment above 5), lifted dm3 -> dm6, as in external_h3k27ac.py."""
    from pyliftover import LiftOver
    f = pd.read_csv(ROOT / "results/figure_data/external_h3k27ac/GSM1017404_WT_H3K27ac_1_peaks.tab.gz", sep="\t")
    f = f[f.fold_enrichment > 5][["chr", "start", "end"]]
    lo = LiftOver(str(ts.TABLES / "enhancer_external_validation/external/dm3ToDm6.over.chain.gz"))
    rows = []
    for r in f.itertuples():
        a, b = lo.convert_coordinate(r.chr, int(r.start)), lo.convert_coordinate(r.chr, int(r.end) - 1)
        if a and b and a[0][0] == b[0][0]:
            x, y = sorted((a[0][1], b[0][1]))
            rows.append((a[0][0], x, y + 1))
    return pd.DataFrame(rows, columns=["chr", "start", "end"])


def dedup(d):
    """Remove calls whose footprint overlaps an earlier one so that PINTS peaks and merged TrackTx calls are counted once."""
    return ts.union(d)


def random_like(foot, sizes, near, rng, k=5):
    """Same-length intervals at random positions outside the neighbourhood of annotated starts."""
    chroms = list(sizes)
    w = np.array([sizes[c] for c in chroms], float)
    out = []
    for _ in range(k):
        c = rng.choice(len(chroms), size=len(foot), p=w / w.sum())
        ln = (foot.end - foot.start).to_numpy()
        pos = np.array([rng.integers(0, max(sizes[chroms[i]] - l, 1)) for i, l in zip(c, ln)])
        r = pd.DataFrame({"chr": [chroms[i] for i in c], "start": pos, "end": pos + ln})
        out.append(r[~ts.hits(r, near)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--species", nargs="*", default=list(SPECIES))
    ap.add_argument("--conds", nargs="*", help="restrict to these conditions (nhs, hs), e.g. while runs are unfinished")
    ap.add_argument("--out", default="caller_scores.tsv")
    a = ap.parse_args()
    if a.conds:
        for v in SPECIES.values():
            v["conds"] = tuple(a.conds)
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    rows = []
    for sp in a.species:
        cfg = SPECIES[sp]
        res = Path(a.results) / cfg["ds"]
        tss_f = next((res / "00_references").glob("*/*.tss.bed"))
        tss = pd.read_csv(tss_f, sep="\t", header=None, usecols=[0, 1, 2, 5], names=["chr", "start", "end", "strand"], dtype={"chr": str})
        near = tss.assign(start=tss.start - 1000, end=tss.end + 1000)
        cache = WORK / "work" / f"active_{sp}.tsv"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            pos, neg = (res / "03_genome_tracks" / cfg["tcond"] / "3p" / f"{cfg['tcond']}.3p.{s}.bedgraph" for s in ("pos", "neg"))
            reads = ts.promoter_reads(tss, pos, neg)
            act = tss[reads >= 20].copy()
            act["quarter"] = pd.qcut(reads[reads >= 20], 4, labels=False, duplicates="drop")
            act.to_csv(cache, sep="\t", index=False)
        act = pd.read_csv(cache, sep="\t", dtype={"chr": str})
        window = act.assign(start=act.start - 500, end=act.end + 500).reset_index(drop=True)
        with pysam.AlignmentFile(str(WORK / cfg["bam"]), "rb") as b:
            sizes = {s["SN"]: s["LN"] for s in b.header["SQ"] if s["SN"] in set(tss.chr)}
        ev = {}
        if sp == "human":
            ev["h3k27ac"] = ts.lifted_h3k27ac()
            cap = pd.read_csv(WORK / "evidence/k562_cap_pairs_hs1.bed", sep="\t", header=None, names=["chr", "start", "end", "min_reads", "max_reads"], dtype={"chr": str})
            ev["cap_all"] = cap[["chr", "start", "end"]]
            strong = cap[cap.min_reads >= 20].reset_index(drop=True)
            ev["cap_strong_distal"] = strong[~ts.hits(strong, near)][["chr", "start", "end"]]
        elif sp == "mouse":
            m = pd.read_csv(ts.TABLES / "enhancer_external_validation/external/MEF_H3K27ac.bed.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"], dtype={"chr": str})
            ev["h3k27ac"] = m
        elif sp == "fly":
            ev["h3k27ac"] = fly_h3k27ac()
        else:
            pub = pd.read_csv(ts.TABLES / "eclusters_published/published_enhancer_counts.tsv", sep="\t", dtype={"chr": str})
            ev["published"] = pub[["chr", "start", "end"]]
        have = (lambda s_: (OTHER / f"{sp}_{s_}.bed").exists()) if sp in ("mouse", "fly") else (lambda s_: True)
        sets = [("TrackTx", s_, "all", tracktx(sp, s_), PRESETS.get(s_, "")) for s_ in SETTINGS if have(s_)]
        for p in PINTS_POINTS:
            for tier in ("all", "stringent"):
                d = pints(sp, p, tier)
                if d is not None:
                    sets.append(("PINTS", p, tier, d, ""))
        for tool, point, tier, calls, label in sets:
            for mode in ("centre", "native"):
                foot = dedup(footprint(calls, mode))
                prom = ts.hits(foot, near)
                distal = foot[~prom].reset_index(drop=True)
                found = ts.hits(window, foot)
                row = dict(species=sp, tool=tool, point=point, tier=tier, label=label, mode=mode, calls=len(foot), promoter_calls=int(prom.sum()),
                           distal_calls=len(distal), promoters_found=float(found.mean()),
                           strongest_promoters_found=float(found[act.quarter.to_numpy() == act.quarter.max()].mean()),
                           weakest_promoters_found=float(found[act.quarter.to_numpy() == 0].mean()),
                           median_width=float((foot.end - foot.start).median()))
                rand = random_like(distal, sizes, near, rng) if len(distal) else []
                for name, e in ev.items():
                    if name == "cap_strong_distal":
                        row[f"{name}_recall"] = float(ts.hits(e.reset_index(drop=True), distal).mean())
                        continue
                    row[f"{name}_support"] = float(ts.hits(distal, e).mean()) if len(distal) else np.nan
                    row[f"{name}_random"] = float(np.mean([ts.hits(r.reset_index(drop=True), e).mean() for r in rand])) if rand else np.nan
                    row[f"{name}_recall"] = float(ts.hits(e.reset_index(drop=True), distal).mean()) if len(distal) else 0.0
                rows.append(row)
        print(sp, "scored", len(sets), "call sets", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(WORK / "results" / a.out, sep="\t", index=False)
    show = out[(out["mode"] == "centre")].drop(columns=["mode", "median_width"])
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
