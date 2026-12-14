#!/usr/bin/env python3
"""eclusters_published.py -- enhancer clusters (eClusters) by the published definition, validated against the published dog catalog.

Definition (Himanen et al. 2025; github.com/Vihervaara/eClusterer, eClusterer_1.0)
Enhancers sorted by position. For every enhancer s: cluster_end = end(s) + 12,500; walk forward on the same chromosome, add each enhancer whose
start <= cluster_end and set cluster_end = max(cluster_end, end(enhancer) + 2,000); keep the group if it has >= 5 enhancers; its span is
start(first) to end(last). Spans are merged (bedtools merge, -d 0). Then an expression filter: a cluster is kept when >= 5 of its enhancers pass a
per-strand read threshold (published: "eRPK 20 on both strands"; the published tables do not carry the per-strand counts, so the threshold is
calibrated here on our own tracks).

Steps
  A. validate   Run the port on the published dog enhancers (Supplementary Data 2). Report merged clusters before the filter and whether each of the
                404 published clusters lies inside one.
  B. calibrate  Count raw 3' reads per strand of the published enhancers in our DH82 tracks (baseline), search the per-strand threshold that best
                reproduces the published list.
  C. catalog    Run TrackTx's detector on the DH82 tracks at several --fdr stringencies, keep calls > 1 kb from annotated TSSs (published enhancer
                definition), and report recall of the published enhancers, the fraction of calls that overlap one, and eClusters found.

Outputs: tables/cross_species/eclusters_published/validation.tsv, filter_calibration.tsv, catalog_sensitivity.tsv, published_enhancer_counts.tsv
Needs the published tables (downloaded on first run) and pyBigWig; bedtools is not required.
"""
import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common
from tracks import bw_sum, transcript_starts


BASE = "https://raw.githubusercontent.com/Vihervaara/CanFam6_promoters_enhancers/main/"
DS = "dog_DH82_GSE274105"
INIT, EXT, MIN_ENH = 12500, 2000, 5


def sort_enh(df):
    k = df["chr"].str.replace("chr", "", regex=False)
    o = pd.to_numeric(k, errors="coerce").fillna(100)
    return df.assign(_o=o, _k=k).sort_values(["_o", "_k", "start"]).drop(columns=["_o", "_k"]).reset_index(drop=True)


def find_clusters(df):
    """eClusterer_1.0 FIRST PART, ported line by line. df: chr, start, end sorted by position."""
    chrs, st, en, n = df["chr"].to_numpy(), df["start"].to_numpy(), df["end"].to_numpy(), len(df)
    out = []
    for s in range(n):
        idx, cend, i = [s], en[s] + INIT, s + 1
        while i < n and chrs[i] == chrs[s] and st[i] <= cend:
            idx.append(i)
            cend = max(cend, en[i] + EXT)
            i += 1
        if len(idx) >= MIN_ENH:
            out.append((chrs[s], int(st[idx[0]]), int(en[idx[-1]])))
    return out


def merge(spans):
    m = []
    for c, s, e in sorted(set(spans)):
        if m and m[-1][0] == c and s <= m[-1][2]:
            m[-1][2] = max(m[-1][2], e)
        else:
            m.append([c, s, e])
    return pd.DataFrame(m, columns=["chr", "start", "end"])


def members(clusters, enh):
    """enhancer indices inside each merged cluster (enh sorted)."""
    c, s, e = enh["chr"].to_numpy(), enh["start"].to_numpy(), enh["end"].to_numpy()
    return [np.where((c == r.chr) & (s < r.end) & (e > r.start))[0] for r in clusters.itertuples()]


def eclusters(enh, passed=None):
    """merged clusters of sorted enh; with `passed` (bool per enhancer) keep clusters with >= MIN_ENH passing enhancers."""
    cl = merge(find_clusters(enh))
    if passed is None:
        return cl
    # the filter acts on enhancers; a cluster keeps its passing enhancers and its span is trimmed to them
    st, en, rows = enh["start"].to_numpy(), enh["end"].to_numpy(), []
    for r, m in zip(cl.itertuples(), members(cl, enh)):
        ok = m[passed[m]]
        if len(ok) >= MIN_ENH:
            rows.append((r.chr, int(st[ok].min()), int(en[ok].max())))
    return pd.DataFrame(rows, columns=["chr", "start", "end"])


def overlap_flags(a, b):
    """bool per row of a: overlaps any interval of b (both with chr, start, end)."""
    a = a.reset_index(drop=True)
    res = np.zeros(len(a), bool)
    for c, g in a.groupby("chr"):
        bb = b[b["chr"] == c].sort_values("start")
        if not len(bb):
            continue
        st, cm = bb["start"].to_numpy(), np.maximum.accumulate(bb["end"].to_numpy())
        k = np.searchsorted(st, g["end"].to_numpy(), side="right")
        res[g.index.to_numpy()] = (k > 0) & (cm[np.maximum(k - 1, 0)] >= g["start"].to_numpy())
    return res


def fetch(cache):
    cache.mkdir(parents=True, exist_ok=True)
    for f in ("SupplementaryData2_enhancers_PROseq.txt", "SupplementaryData3_eClusters_PROseq.txt"):
        if not (cache / f).exists():
            urllib.request.urlretrieve(BASE + f, cache / f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--fdr", type=float, nargs="+", default=[0.05, 0.5, 1.0])
    ap.add_argument("--skip-catalog", action="store_true")
    ap.add_argument("--apply", action="store_true", help="also run the relaxed detector and the clusters on every cohort dataset")
    a = ap.parse_args()
    _, outdir = common.script_output_dirs(a.outdir, "eclusters_published")
    cache = outdir / "published"
    fetch(cache)
    pub_e = pd.read_csv(cache / "SupplementaryData2_enhancers_PROseq.txt", sep="\t").rename(columns={"eStart": "start", "eEnd": "end"})
    pub_c = pd.read_csv(cache / "SupplementaryData3_eClusters_PROseq.txt", sep="\t")
    pub_spans = pub_c[["chr", "eClusterStart", "eClusterEnd"]].drop_duplicates().rename(columns={"eClusterStart": "start", "eClusterEnd": "end"}).reset_index(drop=True)

    # A. validate the port
    pe = sort_enh(pub_e[["chr", "start", "end"]])
    merged = merge(find_clusters(pe))
    inside = sum(((merged["chr"] == r.chr) & (merged["start"] <= r.start) & (merged["end"] >= r.end)).any() for r in pub_spans.itertuples())
    per = np.array([((pub_spans["chr"] == r.chr) & (pub_spans["start"] >= r.start) & (pub_spans["end"] <= r.end)).sum() for r in merged.itertuples()])
    val = pd.DataFrame([{"published_enhancers": len(pe), "merged_clusters_before_filter": len(merged),
                         "published_clusters": len(pub_spans), "published_inside_a_merged_cluster": int(inside),
                         "merged_clusters_with_0_published": int((per == 0).sum()), "merged_clusters_with_1_published": int((per == 1).sum()),
                         "merged_clusters_with_2plus_published": int((per >= 2).sum())}])
    # with the published member enhancers as the passing set, the filter-and-trim step must give back the published list
    members_ok = (pe["chr"] + ":" + pe["start"].astype(str) + "-" + pe["end"].astype(str)).isin(set(pub_c["eCoords"])).to_numpy()
    trimmed = eclusters(pe, passed=members_ok)
    val["clusters_from_published_members"] = len(trimmed)
    val["of_which_exact_coordinates"] = len(set(map(tuple, trimmed.to_numpy())) & set(map(tuple, pub_spans[["chr", "start", "end"]].to_numpy())))
    common.atomic_write_csv(val, outdir / "validation.tsv", sep="\t")
    print(val.T.to_string(header=False), flush=True)

    # B. calibrate the per-strand expression filter on our DH82 tracks
    import pyBigWig
    R = Path(a.results_dir) / DS
    cnt = pe.copy()
    for cond, tag in (("no_heat_shock_0_merged", "base"), ("heat_shock_30_merged", "hs")):
        for sname in ("pos", "neg"):
            bw = pyBigWig.open(str(next(p for p in (R / "03_genome_tracks" / cond / "3p").glob(f"*.3p.{sname}.bw") if "allMap" not in p.name).resolve()))
            (cnt[f"{tag}_{sname}"],) = bw_sum(bw, cnt["chr"].to_numpy(), [(cnt["start"].to_numpy(), cnt["end"].to_numpy())])
            bw.close()
    common.atomic_write_csv(cnt, outdir / "published_enhancer_counts.tsv", sep="\t")
    pubset = set(map(tuple, pub_spans[["chr", "start", "end"]].to_numpy()))
    rows = []
    for tag in ("base", "hs", "either"):
        for L in (2, 3, 5, 8, 10, 15, 20, 30, 50, 80):
            if tag == "either":
                ok = (np.minimum(cnt["base_pos"], cnt["base_neg"]) >= L) | (np.minimum(cnt["hs_pos"], cnt["hs_neg"]) >= L)
            else:
                ok = np.minimum(cnt[f"{tag}_pos"], cnt[f"{tag}_neg"]) >= L
            cl = eclusters(cnt[["chr", "start", "end"]], passed=ok.to_numpy())
            exact = len(set(map(tuple, cl[["chr", "start", "end"]].to_numpy())) & pubset)
            rows.append({"condition": tag, "min_reads_each_strand": L, "enhancers_passing": int(ok.sum()), "clusters": len(cl),
                         "exact_match_published": exact, "precision": round(exact / max(len(cl), 1), 3), "recall": round(exact / len(pubset), 3)})
    cal = pd.DataFrame(rows)
    common.atomic_write_csv(cal, outdir / "filter_calibration.tsv", sep="\t")
    print(cal.to_string(index=False), flush=True)
    if a.skip_catalog:
        return

    # C. catalog sensitivity of our detector on DH82
    tss = transcript_starts(a.results_dir, DS)
    tss_pad = tss.assign(start=tss["start"] - 1000, end=tss["end"] + 1000)
    det = Path(a.results_dir).parent / "bin" / "detect_divergent_transcription.py"
    gs = next(iter(list((R / "00_references").glob("*/*.sizes")) + list((R / "00_references").glob("*/*.fai"))), None)
    pub_ref = pe.reset_index(drop=True)
    crows = []
    # the pipeline's default catalog (module 10: Enhancers class, baseline and stressed union)
    cat = Path(a.outdir) / "tables" / DS / "eclusters_catalog"
    dflt = pd.concat([pd.read_csv(cat / f"{DS}__{r}.tsv", sep="\t", usecols=["chrom", "start", "end"]).rename(columns={"chrom": "chr"})
                      for r in ("baseline", "stressed")]).drop_duplicates()
    dflt = sort_enh(dflt)
    dcl = eclusters(dflt)
    crows.append({"detector_fdr": "default catalog", "calls_union": len(dflt), "distal_calls": len(dflt),
                  "recall_of_published_enhancers": round(float(overlap_flags(pub_ref, dflt).mean()), 3),
                  "fraction_of_calls_overlapping_published": round(float(overlap_flags(dflt, pub_ref).mean()), 3),
                  "merged_clusters_before_filter": len(dcl), "published_clusters_with_5plus_enhancers_detected": np.nan,
                  "our_clusters_overlapping_a_published_cluster": np.nan,
                  "published_clusters_overlapped_by_ours": round(float(overlap_flags(pub_spans, dcl).mean()), 3) if len(dcl) else 0.0})
    for fdr in a.fdr:
        calls = []
        for cond in ("no_heat_shock_0_merged", "heat_shock_30_merged"):
            bed = outdir / f"detector_fdr{fdr}_{cond}.bed"
            t = R / "03_genome_tracks" / cond / "3p"
            if not common.is_fresh(bed, t, det):
                cmd = [sys.executable, str(det), "--sample", cond, "--pos", str(next(p for p in t.glob("*.3p.pos.bedgraph") if "allMap" not in p.name)), "--neg", str(next(p for p in t.glob("*.3p.neg.bedgraph") if "allMap" not in p.name)),
                       "--out", str(bed), "--fdr", str(fdr), "--balance", "0.0", "--nt-window", "1000", "--merge-gap", "150", *common.pipeline_caller_args(a.results_dir, DS), "--no-report", "--quiet",
                       "--exclude-contigs", "^(chr)?(M|MT|Mt|Pt|ChrM|ChrC|chrM|chrC)$"]
                if gs:
                    cmd += ["--genome-sizes", str(gs)]
                subprocess.run(cmd, check=True)
            calls.append(pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"]))
        allc = pd.concat(calls).drop_duplicates().reset_index(drop=True)
        distal = sort_enh(allc[~overlap_flags(allc, tss_pad)])
        cl = eclusters(distal)
        hit = overlap_flags(pub_ref, distal)
        det_frac = [hit[(pub_ref["chr"].to_numpy() == r.chr) & (pub_ref["start"].to_numpy() < r.end) & (pub_ref["end"].to_numpy() > r.start)].sum() >= MIN_ENH
                    for r in pub_spans.itertuples()]
        crows.append({"detector_fdr": fdr, "calls_union": len(allc), "distal_calls": len(distal), "recall_of_published_enhancers": round(float(hit.mean()), 3),
                      "fraction_of_calls_overlapping_published": round(float(overlap_flags(distal, pub_ref).mean()), 3),
                      "merged_clusters_before_filter": len(cl), "published_clusters_with_5plus_enhancers_detected": round(float(np.mean(det_frac)), 3),
                      "our_clusters_overlapping_a_published_cluster": round(float(overlap_flags(cl, pub_spans).mean()), 3),
                      "published_clusters_overlapped_by_ours": round(float(overlap_flags(pub_spans, cl).mean()), 3)})
        print(crows[-1], flush=True)
    common.atomic_write_csv(pd.DataFrame(crows), outdir / "catalog_sensitivity.tsv", sep="\t")
    if a.apply:
        apply_to_cohort(a, outdir)


def apply_to_cohort(a, outdir):
    """Relaxed detector (stringency 1.0) and the published algorithm on every cohort dataset with merged tracks.
    Counts are lower bounds: in DH82 this catalog recovers about one fifth of the published enhancers."""
    import pyBigWig
    manifest = common.load_datasets_manifest(HERE.parents[1] / "config")
    det = Path(a.results_dir).parent / "bin" / "detect_divergent_transcription.py"
    rows = []
    for ds, arm, org in common.CROSS_SPECIES_COHORT:
        r = manifest[(manifest["dataset_dir"] == ds) & (manifest["arm_label"].fillna("") == (arm or ""))].iloc[0]
        R = Path(a.results_dir) / ds
        assay = str(r["assay_type"])
        end, atype = ("5p", "groseq") if assay.upper().startswith("GRO") else ("3p", "proseq")
        tp = str(r["usable_timepoints"]).split(";")[-1]
        conds = [(str(r["baseline_condition"]), "0"), (str(r["treated_condition"]), tp)]
        dirs = [next(iter((R / "03_genome_tracks").glob(f"{c}_{t}_merged")), None) for c, t in conds]
        if any(d is None for d in dirs):
            rows.append({"dataset": ds, "note": "no merged tracks (replicates did not merge)"})
            continue
        calls = []
        for d in dirs:
            bed = outdir / f"detector_fdr1.0_{ds}_{d.name}.bed"
            t = d / end
            if not common.is_fresh(bed, t, det):
                cmd = [sys.executable, str(det), "--sample", d.name, "--pos", str(next(p for p in t.glob(f"*.{end}.pos.bedgraph") if "allMap" not in p.name)),
                       "--neg", str(next(p for p in t.glob(f"*.{end}.neg.bedgraph") if "allMap" not in p.name)), "--out", str(bed), "--fdr", "1.0", "--balance", "0.0",
                       "--nt-window", "1000", "--merge-gap", "150", "--assay-type", atype, *common.pipeline_caller_args(a.results_dir, ds), "--no-report", "--quiet",
                       "--exclude-contigs", "^(chr)?(M|MT|Mt|Pt|ChrM|ChrC|chrM|chrC)$"]
                subprocess.run(cmd, check=True)
            calls.append(pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "start", "end"]))
        tss = transcript_starts(a.results_dir, ds)
        allc = pd.concat(calls).drop_duplicates().reset_index(drop=True)
        distal = sort_enh(allc[~overlap_flags(allc, tss.assign(start=tss["start"] - 1000, end=tss["end"] + 1000))])
        # per-strand reads in baseline or treated
        cnt = distal.copy()
        for d, tag in zip(dirs, ("base", "trt")):
            for sname in ("pos", "neg"):
                bw = pyBigWig.open(str(next(p for p in (d / end).glob(f"*.{end}.{sname}.bw") if "allMap" not in p.name).resolve()))
                (cnt[f"{tag}_{sname}"],) = bw_sum(bw, cnt["chr"].to_numpy(), [(cnt["start"].to_numpy(), cnt["end"].to_numpy())])
                bw.close()
        ok = ((np.minimum(cnt["base_pos"], cnt["base_neg"]) >= 5) | (np.minimum(cnt["trt_pos"], cnt["trt_neg"]) >= 5)).to_numpy()
        cl = eclusters(distal[["chr", "start", "end"]], passed=ok)
        n_in = [int(ok[m].sum()) for m in members(cl, distal)] if len(cl) else []
        rows.append({"dataset": ds, "organism": org, "calls_union": len(allc), "distal_calls": len(distal),
                     "enhancers_passing_filter": int(ok.sum()), "eclusters": len(cl),
                     "median_enhancers_per_cluster": float(np.median(n_in)) if n_in else np.nan,
                     "median_span_kb": float(((cl["end"] - cl["start"]).median()) / 1e3) if len(cl) else np.nan, "note": ""})
        print(rows[-1], flush=True)
    common.atomic_write_csv(pd.DataFrame(rows), outdir / "cohort_cluster_counts.tsv", sep="\t")


if __name__ == "__main__":
    main()
