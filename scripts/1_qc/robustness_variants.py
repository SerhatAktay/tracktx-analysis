#!/usr/bin/env python3
"""How much do PCR duplicates and multimapping reads change the Pol II pause peak and the pausing index?

Compares three versions of the same sample's 3'-end tracks, all raw counts:
  dedup_main     the pipeline's main track (UMI-deduplicated where the dataset has UMIs)       03_genome_tracks/<track>/3p/<track>.3p.{pos,neg}.bw
  nodedup_main   the same reads without deduplication (made by run_robustness.sh from the main BAM)   <variants-dir>/<track>.nodedup.3p.{pos,neg}.bw
  allmap         every reported alignment of every read                                        03_genome_tracks/<track>/3p/<track>.allMap.3p.{pos,neg}.bw
For each version, over expressed genes: the metaprofile from -100 to +400 nt around the annotated start (peak position, peak height over the
gene body, full width at half height), the median pausing index and its rank correlation with dedup_main, the rank correlation of gene-body
counts, and the median share of the 0 to +150 nt signal that sits on one nucleotide (duplicates raise it).
Outputs in --outdir: variants_<dataset>__<track>.tsv, profile_<dataset>__<track>.tsv and .png.
Usage: python3 scripts/1_qc/robustness_variants.py --results-dir R --dataset D --track T [--variants-dir V] [--outdir O] [--end 3p]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
from tracks import find_genome_build_dir, is_scaffold_chrom, load_gene_catalog  # noqa: E402

PRE, POST = 100, 400          # window around the annotated start: -100 to +399 nt
BODY_START = 500              # gene body from +500 nt (+375 nt in Drosophila S2R+: see --body-start)


def sense(bw, chrom, strand, lo, hi):
    """Counts per nt of genomic [lo, hi) on the gene's own strand, oriented 5' to 3' of the gene. bw = (pos, neg) bigWigs (minus strand stored negative)."""
    b = bw[0] if strand == "+" else bw[1]
    L = b.chroms().get(chrom)
    v = np.zeros(hi - lo)
    if L is not None and hi > 0 and lo < L:
        a, z = max(lo, 0), min(hi, L)
        v[a - lo:z - lo] = np.nan_to_num(np.array(b.values(chrom, a, z), dtype=float))
    v = np.abs(v)
    return v if strand == "+" else v[::-1]


def gene_arrays(genes, bw, body_start):
    win, body = [], []
    for g in genes.itertuples():
        t, e = int(g.tss), int(g.tes)
        if g.strand == "+":
            w = sense(bw, g.chr, "+", t - PRE, t + POST)
            b = sense(bw, g.chr, "+", t + body_start, e)
        else:
            w = sense(bw, g.chr, "-", t - POST + 1, t + PRE + 1)
            b = sense(bw, g.chr, "-", e, t - body_start + 1)
        win.append(w)
        body.append((b.sum(), len(b)))
    return np.vstack(win), np.array(body)


def smooth(x, k=5):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def metrics(win, body, ref_pi, ref_body):
    dens = body[:, 0] / np.maximum(body[:, 1], 1)
    prof = win.sum(0) / max(dens.sum(), 1e-9)                     # ratio of sums: signal per nt over the mean gene-body signal per nt
    s = smooth(prof)
    k = np.arange(-PRE, POST)
    sel = (k >= 1) & (k <= 150)
    i = int(np.argmax(np.where(sel, s, -np.inf)))
    half = s[i] / 2
    lo = i
    while lo > 0 and s[lo - 1] >= half:
        lo -= 1
    hi = i
    while hi < len(s) - 1 and s[hi + 1] >= half:
        hi += 1
    c = np.cumsum(np.pad(win, ((0, 0), (1, 0))), axis=1)
    pi = (c[:, 50:] - c[:, :-50]).max(1) / (50 * np.maximum(dens, 1e-12))
    ok = dens > 0
    tot = win[:, PRE:PRE + 150].sum(1)
    top = win[:, PRE:PRE + 150].max(1) / np.maximum(tot, 1)
    both = ok & (ref_body[:, 0] > 0)
    return prof, dict(
        n_genes=int(ok.sum()), peak_position=int(k[i]), peak_over_body=round(float(s[i]), 2), fwhm=int(hi - lo + 1),
        median_pausing_index=round(float(np.median(pi[ok])), 2),
        spearman_pausing_index_vs_dedup_main=round(float(spearmanr(pi[both], ref_pi[both])[0]), 4),
        spearman_body_counts_vs_dedup_main=round(float(spearmanr(body[both, 0], ref_body[both, 0])[0]), 4),
        median_log2_body_ratio_vs_dedup_main=round(float(np.median(np.log2((body[both, 0] + 1) / (ref_body[both, 0] + 1)))), 3),
        median_top_nt_share_0_150=round(float(np.median(top[tot >= 20])), 3), window_signal=int(win.sum()),
    ), pi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--track", required=True, help="sample or merged-condition folder name under 03_genome_tracks")
    ap.add_argument("--variants-dir", default=str(ROOT / "results/robustness_work"))
    ap.add_argument("--outdir", default=str(ROOT / "results/tables/robustness"))
    ap.add_argument("--end", default="3p", choices=["3p", "5p"])
    ap.add_argument("--body-start", type=int, default=BODY_START)
    ap.add_argument("--stage-dir", default=None, help="copy the bigWigs here first (a local disk): random reads on an external disk are very slow")
    ap.add_argument("--min-body-reads", type=int, default=50, help="genes need this many body counts in dedup_main")
    a = ap.parse_args()
    R, D, T = Path(a.results_dir), a.dataset, a.track
    tr = R / D / "03_genome_tracks" / T / a.end
    cands = {"dedup_main": tr / f"{T}.{a.end}.%s.bw", "nodedup_main": Path(a.variants_dir) / D / f"{T}.nodedup.{a.end}.%s.bw",
             "allmap": tr / f"{T}.allMap.{a.end}.%s.bw"}
    tracks = {k: (str(v) % "pos", str(v) % "neg") for k, v in cands.items() if Path(str(v) % "pos").exists() and Path(str(v) % "neg").exists()}
    if "dedup_main" not in tracks:
        sys.exit(f"missing {cands['dedup_main']}")
    if a.stage_dir:
        import shutil
        sd = Path(a.stage_dir) / D / T
        sd.mkdir(parents=True, exist_ok=True)
        def stage(k, x):
            dst = sd / f"{k}__{Path(x).name}"
            if not dst.exists() or dst.stat().st_size != Path(x).stat().st_size or dst.stat().st_mtime < Path(x).stat().st_mtime:
                shutil.copyfile(x, dst)
            return str(dst)
        tracks = {k: (stage(k, p_), stage(k, n_)) for k, (p_, n_) in tracks.items()}
    print("variants:", list(tracks))
    _, gp = find_genome_build_dir(R, D)
    genes = load_gene_catalog(gp)
    genes = genes[~genes.chr.map(is_scaffold_chrom)].copy()
    genes["len"] = (genes.tes - genes.tss).abs()
    genes = genes[genes.len >= a.body_start + 500].drop_duplicates("gene_id").reset_index(drop=True)
    handles = {k: (pyBigWig.open(p), pyBigWig.open(n)) for k, (p, n) in tracks.items()}
    arr = {k: gene_arrays(genes, h, a.body_start) for k, h in handles.items()}
    keep = arr["dedup_main"][1][:, 0] >= a.min_body_reads
    print(f"{int(keep.sum())} of {len(genes)} genes with at least {a.min_body_reads} body counts in dedup_main")
    ref_body = arr["dedup_main"][1][keep]
    dens_ref = ref_body[:, 0] / np.maximum(ref_body[:, 1], 1)
    c = np.cumsum(np.pad(arr["dedup_main"][0][keep], ((0, 0), (1, 0))), axis=1)
    ref_pi = (c[:, 50:] - c[:, :-50]).max(1) / (50 * np.maximum(dens_ref, 1e-12))
    st = R / D / "03_genome_tracks" / T / f"{T}.dedup_stats.txt"
    removed = None
    if st.exists():
        m = re.search(r"percent_removed=([\d.]+)", st.read_text())
        removed = float(m.group(1)) if m else None
    rows, profs = [], {}
    for k in tracks:
        prof, m, _ = metrics(arr[k][0][keep], arr[k][1][keep], ref_pi, ref_body)
        profs[k] = prof
        rows.append(dict(dataset=D, track=T, variant=k, umi_dedup_percent_reads_removed=removed, **m))
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"variants_{D}__{T}.tsv", sep="\t", index=False)
    pd.DataFrame({"position_from_annotated_start": np.arange(-PRE, POST), **profs}).to_csv(out / f"profile_{D}__{T}.tsv", sep="\t", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3))
    for k, p in profs.items():
        ax.plot(np.arange(-PRE, POST), smooth(p), label=k, lw=1.1)
    ax.set_xlabel("nt from annotated start")
    ax.set_ylabel("signal over mean gene-body signal")
    ax.set_title(f"{D}, {T}", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"profile_{D}__{T}.png", dpi=200)
    print(df.drop(columns=["dataset", "track"]).to_string(index=False))


if __name__ == "__main__":
    main()
