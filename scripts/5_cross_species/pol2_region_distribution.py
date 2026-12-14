#!/usr/bin/env python3
"""
pol2_region_distribution.py -- Where engaged Pol II sits in the genome, per species.

Purpose
-------
The same question asked of every dataset: what share of engaged Pol II (PRO/GRO-seq
3' end signal) is at promoters, in gene bodies, at the cleavage and polyadenylation
site (CPS), in the termination window, and at distal enhancers, and how does heat
shock move that share. One rule for every species, computed from the raw 3' end
signal over ALL annotated genes. TrackTx's own 07_functional_regions summary is not used:
it only counts genes whose promoter overlaps a divergent-transcription call, and the number
of calls differs ten-fold between datasets (1,273 in K562 GSE89230, 9,694 in DH82).

Inputs
------
--results-dir  TrackTx results/. Reads the 06_divergent_tx baseline calls and the unique-mapper 3' end bigWigs
               <dataset>/03_genome_tracks/<condition>_merged/3p/*.3p.{pos,neg}.bw and the gene
               catalog <dataset>/00_references/<build>/<build>.genes.tsv for the baseline and
               the heat shock condition named in datasets_manifest.tsv.

Outputs
-------
tables/cross_species/pol2_region_distribution/region_shares.tsv
figures/cross_species/pol2_region_distribution/pol2_region_distribution.{png,pdf}

Notes
-----
Windows (strand-aware, TSS/TES from the gene catalog): promoter-proximal TSS-50..+250 sense;
upstream antisense (divergent) TSS-500..-50 opposite strand; gene body TSS+250..TES-250; gene
end (CPS) TES-250..+250; termination window TES+250..+5000. Enhancers are TrackTx's own
divergent-transcription calls (06_divergent_tx, baseline condition, both strands) that do not
lie within 1 kb of any annotated transcript start (the rule of every enhancer analysis). The baseline catalog is used for the
stressed condition too, so a change in share is not a change in catalog. Overlaps follow the
pipeline's order: promoter, gene body, CPS, enhancer, then divergent and termination; the rest
is unassigned. Each bigWig interval is assigned by its start position (3' end tracks are
single-nucleotide); organelle contigs and unplaced scaffolds are excluded (in maize the scaffolds carry large tandem-repeat loci that the divergent caller reports as enhancers). Colors are the ones TrackTx uses for the
same regions in its own sample report (bin/render_sample_report.py).
Samples come from cohort_samples.py.
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, savefig
import cohort_samples
from tracks import far_from_starts, find_genome_build_dir, is_scaffold_chrom, load_gene_catalog, transcript_starts


REGIONS = ["Promoter", "Divergent", "Gene body", "CPS", "Enhancer", "Termination", "Unassigned"]
# TrackTx's own region colors (bin/render_sample_report.py); "Unassigned" is not in the pipeline palette
REGION_COLORS = {"Promoter": "#f38400", "Divergent": "#b23bd4", "Gene body": "#000000", "CPS": "#67c8f9",
                 "Enhancer": "#73d47a", "Termination": "#ff3662", "Unassigned": "#d9d9d9"}
ORGANELLE = re.compile(r"^((chr)?(M|MT|Mt|Pt|C|Pltd|Mito)|scaf.*)$", re.I)  # organelles and maize scaffolds
UNASSIGNED = REGIONS.index("Unassigned")


def enhancer_intervals(bed, starts):
    """chrom -> (starts, ends) of divergent calls at least 1 kb from every annotated transcript start."""
    d = pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "s", "e"], dtype={"chr": str})
    d = d[far_from_starts(starts, d.chr, d.s, d.e)]
    return {c: (g.s.to_numpy(), g.e.to_numpy()) for c, g in d.groupby("chr")}


def region_signal(sample_dir, genes, enh):
    """Sum of raw 3' end signal per region (index into REGIONS) for one sample folder."""
    import pyBigWig
    tot = np.zeros(len(REGIONS))
    bws = {}
    for st in ("pos", "neg"):
        f = [x for x in (sample_dir / "3p").glob(f"*.3p.{st}.bw") if "allMap" not in x.name]
        bws[st] = pyBigWig.open(str(f[0]))
    g_by_chr = {c: d for c, d in genes.groupby("chr")}
    for chrom, L in bws["pos"].chroms().items():
        if ORGANELLE.match(chrom) or is_scaffold_chrom(chrom):
            continue
        lab = {"+": np.full(L, UNASSIGNED, np.int8), "-": np.full(L, UNASSIGNED, np.int8)}
        gd = g_by_chr.get(chrom)
        # paint lowest priority first so the pipeline's order wins on overlap
        if gd is not None:
            for key in ("term", "anti"):
                for r in gd.itertuples():
                    t, e, s = int(r.tss), int(r.tes), r.strand
                    d = 1 if s == "+" else -1
                    if key == "term":
                        lo, hi = sorted((e + d * 250, e + d * 5000)); lab[s][max(lo, 0):min(hi, L)] = 5
                    else:
                        lo, hi = sorted((t - d * 500, t - d * 50)); lab["-" if s == "+" else "+"][max(lo, 0):min(hi, L)] = 1
        for a, b in zip(*enh.get(chrom, ([], []))):
            lab["+"][max(a, 0):min(b, L)] = 4; lab["-"][max(a, 0):min(b, L)] = 4
        if gd is not None:
            for key in ("end", "body", "prom"):
                for r in gd.itertuples():
                    t, e, s = int(r.tss), int(r.tes), r.strand
                    d = 1 if s == "+" else -1
                    if key == "end":
                        lo, hi = sorted((e - d * 250, e + d * 250)); lab[s][max(lo, 0):min(hi, L)] = 3
                    elif key == "body" and abs(e - t) > 750:
                        lo, hi = sorted((t + d * 250, e - d * 250)); lab[s][max(lo, 0):min(hi, L)] = 2
                    elif key == "prom":
                        lo, hi = sorted((t - d * 50, t + d * 250)); lab[s][max(lo, 0):min(hi, L)] = 0
        for st, sg in (("pos", "+"), ("neg", "-")):
            if chrom not in bws[st].chroms():
                continue
            iv = bws[st].intervals(chrom)
            if not iv:
                continue
            a = np.array(iv, dtype=float)
            tot += np.bincount(lab[sg][a[:, 0].astype(np.int64)], weights=np.abs(a[:, 2]) * (a[:, 1] - a[:, 0]), minlength=len(REGIONS))
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--replot", action="store_true", help="reuse region_shares.tsv, skip the bigWig pass")
    args = ap.parse_args()
    apply_style()
    figdir, tabdir = common.script_output_dirs(args.outdir, "pol2_region_distribution")
    out = tabdir / "region_shares.tsv"
    if args.replot and out.exists():
        df = pd.read_csv(out, sep="\t")
    else:
        res = Path(args.results_dir)
        recs = []
        for smp in cohort_samples.samples(res, Path(__file__).resolve().parents[2] / "config"):
            _, gpath = find_genome_build_dir(res, smp["dataset"])
            genes = load_gene_catalog(gpath)
            enh = enhancer_intervals(res / smp["dataset"] / "06_divergent_tx" / smp["baseline"] / "divergent_transcription.bed", transcript_starts(res, smp["dataset"]))
            for lab, folder in (("baseline", smp["baseline"]), ("stressed", smp["treated"])):
                if folder is None:
                    continue
                t = region_signal(res / smp["dataset"] / "03_genome_tracks" / folder, genes, enh)
                rec = {"sample": smp["label"], "species": smp["species"], "state": lab, "folder": folder, "total_reads": t.sum(),
                       "n_enhancers": sum(len(v[0]) for v in enh.values())}
                rec.update({f"share_{k}": v / t.sum() for k, v in zip(REGIONS, t)})
                recs.append(rec); print(rec["sample"], lab, round(t.sum()), flush=True)
        df = pd.DataFrame(recs)
        df.to_csv(out, sep="\t", index=False)

    smp_order = list(dict.fromkeys(df["sample"]))
    n = len(smp_order)
    fig, ax = plt.subplots(1, 2, figsize=(max(11, 1.1 * n + 5), 6.2), gridspec_kw={"width_ratios": [1.6, 1]})
    xt, xl = [], []
    for i, name in enumerate(smp_order):
        for j, st in enumerate(("baseline", "stressed")):
            r = df[(df["sample"] == name) & (df.state == st)]
            if r.empty:
                continue
            x = i * 2.4 + j * 0.85
            bottom = 0.0
            for k in REGIONS:
                v = float(r[f"share_{k}"].iloc[0]) * 100
                ax[0].bar(x, v, bottom=bottom, color=REGION_COLORS[k], width=0.8, label=k if (i == 0 and j == 0) else None,
                          edgecolor="white", linewidth=0.3)
                bottom += v
            ax[0].text(x, 101, "C" if st == "baseline" else "S", ha="center", va="bottom", fontsize=6.5)
        xt.append(i * 2.4 + 0.425); xl.append(name)
    ax[0].set_xticks(xt); ax[0].set_xticklabels(xl, rotation=40, ha="right")
    ax[0].set_ylim(0, 108); ax[0].set_ylabel("% of engaged Pol II (3' end signal)")
    ax[0].set_title("Distribution of engaged Pol II (C = baseline, S = stressed)")
    ax[0].legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=7)
    # b: change in share with stress, region x sample
    both = [nm for nm in smp_order if len(df[df["sample"] == nm]) == 2]
    delta = np.array([[(df[(df["sample"] == nm) & (df.state == "stressed")][f"share_{k}"].iloc[0]
                        - df[(df["sample"] == nm) & (df.state == "baseline")][f"share_{k}"].iloc[0]) * 100
                       for nm in both] for k in REGIONS])
    lim = max(2.0, np.abs(delta).max())
    im = ax[1].imshow(delta, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax[1].set_xticks(range(len(both))); ax[1].set_xticklabels(both, rotation=40, ha="right")
    ax[1].set_yticks(range(len(REGIONS))); ax[1].set_yticklabels(REGIONS)
    for (a, b), v in np.ndenumerate(delta):
        ax[1].text(b, a, f"{v:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 * lim else "black")
    cb = fig.colorbar(im, ax=ax[1], fraction=0.05, pad=0.02); cb.set_label("change in share (pp)")
    ax[1].set_title("Change in share with stress")
    ax[1].spines[:].set_visible(False)
    for a, t in zip(ax, "ab"):
        a.text(-0.1, 1.08, t, transform=a.transAxes, fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig(fig, figdir / "pol2_region_distribution.png")
    print(df.round(3).to_string())


if __name__ == "__main__":
    main()
