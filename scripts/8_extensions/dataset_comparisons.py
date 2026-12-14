#!/usr/bin/env python3
"""
dataset_comparisons.py -- three side comparisons that build, stressor and cell type.

  build      K562 celastrol on hs1 (T2T-CHM13, RefSeq) against the same reads on hg19 (GENCODE v19): what the more complete
             genome and annotation add. Build and annotation change together, so differences are both.
  menadione  mouse MEF menadione (120 min) against heat shock (60 min), wild type and knockouts, from the extension DE tables.
  hct116     HCT116 (hs1, control only) against the K562 celastrol baseline on the same build and annotation.

Reads TrackTx results (09_pol_aggregate, 11_reports/cohort, 04_counts, 06_divergent_tx) and results/tables/extensions/de_mouse_*.tsv.
Writes results/tables/extensions/{build_hs1_vs_hg19,menadione_vs_heat,hct116_vs_k562}.tsv.
Usage: dataset_comparisons.py --results-dir /path/to/tracktx/results [--outdir DIR]
"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr

HS1, HG19, HCT = "human_K562_GSE96869_celastrol", "human_K562_GSE96869_celastrol_hg19", "human_HCT116_GSE129501"
BASE = "no_treatment_0_merged"


def metrics(R, d):
    return pd.read_csv(R / d / "09_pol_aggregate/pol_gene_metrics_merged.tsv", sep="\t", low_memory=False)


def cohort(R, d):
    return pd.read_csv(R / d / "11_reports/cohort/global_summary.tsv", sep="\t").set_index("sample_id")


def build(R, out):
    rows = []
    H, G = metrics(R, HS1), metrics(R, HG19)
    ch, cg = cohort(R, HS1), cohort(R, HG19)
    ah = pd.read_csv(R / HS1 / "04_counts/counts_master.tsv", sep="\t"); ag = pd.read_csv(R / HG19 / "04_counts/counts_master.tsv", sep="\t")
    add = lambda k, a, b, note="": rows.append(dict(measure=k, hs1=a, hg19=b, note=note))
    add("annotated gene symbols", H.gene_id.nunique(), G.gene_id.nunique(), "RefSeq on T2T against GENCODE v19")
    add("unique (NH==1) reads, all libraries merged", int(ch.unique_reads_nh1.sum()), int(cg.unique_reads_nh1.sum()))
    add("multimapper share, median over conditions (%)", float(ch.multimapper_percent.median()), float(cg.multimapper_percent.median()))
    add("reads in the main track", int(ah.main_reads.sum()), int(ag.main_reads.sum()), "reads aligned in the main track")
    add("divergent regions, baseline", int(ch.loc[BASE, "divergent_regions"]), int(cg.loc[BASE, "divergent_regions"]))
    add("divergent regions, celastrol 160 min", int(ch.loc["celastrol_160_merged", "divergent_regions"]), int(cg.loc["celastrol_160_merged", "divergent_regions"]),
        "calibration cliff, not biology: the caller's peak cap (100,000 per strand) is met by 101,006 peaks on hs1 (threshold 5) and 94,863 on hg19 (threshold 4)")
    hb, gb = H[H.sample_id == BASE].set_index("gene_id"), G[G.sample_id == BASE].set_index("gene_id")
    add("genes with body signal > 1 cpm, baseline", int((hb.body_cpm > 1).sum()), int((gb.body_cpm > 1).sum()))
    sh = hb.index.intersection(gb.index)
    only_h, only_g = hb.index.difference(gb.index), gb.index.difference(hb.index)
    add("symbols found in only one build", len(only_h), len(only_g), "hs1 only / hg19 only")
    add("... of which expressed (> 1 cpm)", int((hb.loc[only_h, "body_cpm"] > 1).sum()), int((gb.loc[only_g, "body_cpm"] > 1).sum()))
    add("... of the hs1-only symbols, LOC (uncharacterized RefSeq models)", int(only_h.to_series().str.startswith("LOC").sum()), np.nan)
    add("Spearman rho of baseline body signal, shared symbols", float(spearmanr(hb.loc[sh, "body_cpm"], gb.loc[sh, "body_cpm"])[0]), np.nan, f"{len(sh)} genes")
    for tp in (60, 160):
        def lfc(t):
            a = t[t.sample_id == BASE].set_index("gene_id").body_cpm; b = t[t.sample_id == f"celastrol_{tp}_merged"].set_index("gene_id").body_cpm
            return np.log2((b + 0.1) / (a + 0.1))
        lh, lg = lfc(H), lfc(G)
        keep = sh[(hb.loc[sh, "body_cpm"] > 1) | (gb.loc[sh, "body_cpm"] > 1)]
        add(f"Spearman rho of log2 fold change (celastrol {tp} min), expressed shared genes", float(spearmanr(lh[keep], lg[keep])[0]), np.nan,
            f"{len(keep)} genes; unscaled body cpm")
        add(f"genes with log2 fold change > 1 (celastrol {tp} min)", int((lh[keep] > 1).sum()), int((lg[keep] > 1).sum()), "unscaled body cpm")
    pd.DataFrame(rows).to_csv(out / "build_hs1_vs_hg19.tsv", sep="\t", index=False)


def menadione(out):
    def de(n):
        return pd.read_csv(out / f"de_mouse_{n}.tsv", sep="\t").set_index("gene_id")
    rows = []
    for g in ("WT", "HSF1KO", "HSF2KO"):
        h, m = de(f"{g}_heat"), de(f"{g}_menadione")
        s = h.log2FoldChange.dropna().index.intersection(m.log2FoldChange.dropna().index)
        sig = s[h.loc[s, "padj"] < 0.05]
        rows.append(dict(genotype=g, up_heat=int(((h.padj < 0.05) & (h.log2FoldChange > 0)).sum()), down_heat=int(((h.padj < 0.05) & (h.log2FoldChange < 0)).sum()),
                         up_menadione=int(((m.padj < 0.05) & (m.log2FoldChange > 0)).sum()), down_menadione=int(((m.padj < 0.05) & (m.log2FoldChange < 0)).sum()),
                         n_shared=len(s), rho_heat_vs_menadione=float(spearmanr(h.loc[s, "log2FoldChange"], m.loc[s, "log2FoldChange"])[0]),
                         heat_sig_same_sign_in_menadione=float(np.mean(np.sign(h.loc[sig, "log2FoldChange"]) == np.sign(m.loc[sig, "log2FoldChange"]))),
                         heat_sig_also_sig_in_menadione=float(np.mean(m.loc[sig, "padj"] < 0.05))))
    pd.DataFrame(rows).to_csv(out / "menadione_vs_heat.tsv", sep="\t", index=False)
    wt_h, wt_m = de("WT_heat"), de("WT_menadione")
    genes = ["Hsph1", "Dnajb1", "Hspa8", "Hsp90aa1", "Hmox1", "Nqo1", "Srxn1", "Txnrd1", "Fos", "Atf3", "Cdkn1a"]
    pd.DataFrame([dict(gene=g, lfc_heat=wt_h.log2FoldChange.get(g, np.nan), lfc_menadione=wt_m.log2FoldChange.get(g, np.nan)) for g in genes]).to_csv(
        out / "menadione_vs_heat_genes.tsv", sep="\t", index=False)
    for a, b in (("WT_heat", "HSF1KO_heat"), ("WT_menadione", "HSF1KO_menadione")):
        x, y = de(a).log2FoldChange.dropna(), de(b).log2FoldChange.dropna(); s = x.index.intersection(y.index)
        print(f"WT against Hsf1-KO, {a.split('_')[1]}: rho {spearmanr(x[s], y[s])[0]:.3f} on {len(s)} genes")


def hct116(R, out):
    H = metrics(R, HCT).set_index("gene_id"); K = metrics(R, HS1)
    K = K[K.sample_id == BASE].set_index("gene_id"); s = H.index.intersection(K.index)
    ch, ck = cohort(R, HCT).iloc[0], cohort(R, HS1).loc[BASE]
    rows = []
    add = lambda k, a, b, note="": rows.append(dict(measure=k, HCT116=a, K562=b, note=note))
    add("reads in the library (input)", int(ch.input_reads), int(ck.input_reads))
    add("multimapper share (%)", float(ch.multimapper_percent), float(ck.multimapper_percent))
    add("divergent regions", int(ch.divergent_regions), int(ck.divergent_regions))
    add("genes with body signal > 1 cpm", int((H.body_cpm > 1).sum()), int((K.body_cpm > 1).sum()))
    add("median promoter/body ratio of expressed genes (length-normalized)", float(H[H.body_cpm > 1].pi_len_norm.median()), float(K[K.body_cpm > 1].pi_len_norm.median()),
        "ten-fold difference: protocol or library, not shown to be biology")
    add("share of signal outside functional regions", float(ch.unlocalized_fraction), float(ck.unlocalized_fraction))
    add("Spearman rho of body signal, shared genes", float(spearmanr(H.loc[s, "body_cpm"], K.loc[s, "body_cpm"])[0]), np.nan, f"{len(s)} genes")
    ex = s[(H.loc[s, "body_cpm"] > 1) & (K.loc[s, "body_cpm"] > 1)]
    add("Spearman rho of promoter/body ratio, both expressed", float(spearmanr(H.loc[ex, "pi_len_norm"], K.loc[ex, "pi_len_norm"])[0]), np.nan, f"{len(ex)} genes")
    pd.DataFrame(rows).to_csv(out / "hct116_vs_k562.tsv", sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", default=None, help="default: <repo>/results/tables/extensions")
    a = ap.parse_args()
    out = Path(a.outdir) if a.outdir else Path(__file__).resolve().parents[2] / "results/tables/extensions"
    R = Path(a.results_dir)
    build(R, out); menadione(out); hct116(R, out)
    for f in ("build_hs1_vs_hg19", "menadione_vs_heat", "hct116_vs_k562"):
        print(f"\n== {f}\n", pd.read_csv(out / f"{f}.tsv", sep="\t").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
