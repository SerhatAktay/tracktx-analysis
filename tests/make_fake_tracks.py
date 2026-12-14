#!/usr/bin/env python3
"""Synthetic TrackTx results tree WITH real bigwigs, gene catalog, FASTA and enhancer
files, for exercising the scripts that read tracks (02, 03, 04, 05, 21, 29, 31).

make_fake_results.py plants effects in count tables only; this builds the on-disk files
those scripts scan. Everything is planted, so tests can assert exact recovery:

  genome        two chromosomes (chr1 300 kb, chr2 200 kb), 32 genes of 6 kb every 12 kb,
                strands alternate; gene 0 is HSPX0. One nested trio (NEST_A contains
                NEST_B and NEST_C) on chr1 to test overlap exclusion.
  3' signal     same-strand: 15-nt pause plateau centred at +40 nt from the TSS (height
                PAUSE), then gene-body level BODY. Antisense: level ANTI over the 250 nt
                upstream. 5' signal: TSN peak at +3 nt (height 10).
  conditions    no_heat_shock_0_merged (baseline) and heat_shock_30_merged: genes 0-9
                induced (body x8), genes 10-29 repressed (body x0.3, pause x1.5).
  enhancers     30 isolated intergenic divergent pairs plus a dense cluster of 8 (2 kb apart, induced x6 under heat): 5' peak on + strand at centre-40, on -
                strand at centre+40 (so plus/minus TSN calls are 80 nt apart).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyBigWig
import pysam

CHROMS = {"chr1": 300_000, "chr2": 200_000}
GENE_LEN = 6000
PAUSE, BODY, ANTI, TSN = 20.0, 1.0, 0.8, 10.0
DS = "human_TRK_TEST"
BUILD = "fakebuild"
SAMPLES = ("no_heat_shock_0_merged", "heat_shock_30_merged")
ENHANCER_COLOR = "115,212,122"
N_REGULAR = 32   # genes before the nested trio


def make_genes():
    rows = []
    for chrom, n in (("chr1", 24), ("chr2", 8)):
        for i in range(n):
            start = 10_000 + 12_000 * i
            rows.append((chrom, start, start + GENE_LEN, "+" if i % 2 == 0 else "-"))
    rows += [("chr1", 200_000, 210_000, "+"), ("chr1", 203_000, 205_000, "+"), ("chr1", 206_000, 209_000, "+")]
    recs = []
    for k, (chrom, start, end, strand) in enumerate(rows):
        name = "HSPX0" if k == 0 else (["NEST_A", "NEST_B", "NEST_C"][k - N_REGULAR] if k >= N_REGULAR else f"gsym{k}")
        recs.append({"gene_id": f"G{k:04d}", "gene_name": name, "chr": chrom, "strand": strand, "start": start,
                     "end": end, "tss": start if strand == "+" else end, "tes": end if strand == "+" else start})
    return pd.DataFrame(recs)


def enhancer_centers():
    """30 isolated enhancers, then a dense cluster of 8 (2 kb apart on chr2) that is induced under heat."""
    return ([("chr1", 19_000 + 12_000 * i) for i in range(20)] + [("chr2", 19_000 + 12_000 * i) for i in range(10)]
            + [("chr2", 150_000 + 2_000 * i) for i in range(8)])


def _fold(k, sample):
    if sample.startswith("heat_shock"):
        if k < 10:
            return 8.0, 1.0
        if k < 30:
            return 0.3, 1.5
    return 1.0, 1.0


def signal_arrays(genes, sample):
    """{(kind, strand): {chrom: dense array}}, kind in 3p/5p, strand in pos/neg."""
    arr = {(kd, st): {c: np.zeros(n, dtype=np.float32) for c, n in CHROMS.items()} for kd in ("3p", "5p") for st in ("pos", "neg")}
    for k, g in enumerate(genes.itertuples()):
        if k >= N_REGULAR:
            continue
        body, pause = _fold(k, sample)
        boost = body if body > 1 else 1.0
        sgn = 1 if g.strand == "+" else -1
        same, opp = ("pos", "neg") if g.strand == "+" else ("neg", "pos")

        def put(a, off_from, off_to, value):
            lo, hi = sorted((g.tss + sgn * off_from, g.tss + sgn * off_to))
            a[max(lo, 0):hi + 1] = value

        a3 = arr[("3p", same)][g.chr]
        put(a3, 300, GENE_LEN - 500, BODY * body)
        put(a3, 48, 299, BODY * body)
        put(a3, 33, 47, PAUSE * pause * boost)      # 15-nt pause plateau centred at +40
        put(arr[("3p", opp)][g.chr], -250, -1, ANTI * boost)
        put(arr[("5p", same)][g.chr], 3, 3, TSN * boost)
        put(arr[("5p", opp)][g.chr], -60, -60, 6.0)
    for j, (chrom, c) in enumerate(enhancer_centers()):
        mult = 6.0 if (sample.startswith("heat_shock") and (j < 10 or j >= 30)) else 1.0
        arr[("5p", "pos")][chrom][c - 40] = 8.0 * mult
        arr[("5p", "neg")][chrom][c + 40] = 8.0 * mult
        arr[("3p", "pos")][chrom][c - 100:c + 100] = 3.0 * mult
        arr[("3p", "neg")][chrom][c - 100:c + 100] = 3.0 * mult
    return arr


def write_bw(path, dense):
    path.parent.mkdir(parents=True, exist_ok=True)
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader(list(CHROMS.items()))
    for chrom in CHROMS:
        bw.addEntries(chrom, 0, values=dense[chrom].astype(float).tolist(), span=1, step=1)
    bw.close()


def build(root, fasta_dir, seed=0):
    """Create <root>/<DS>/... and <fasta_dir>/<BUILD>/<BUILD>.fa. Returns the gene catalog."""
    root, fasta_dir = Path(root), Path(fasta_dir)
    genes = make_genes()
    d = root / DS
    ref = d / "00_references" / BUILD
    ref.mkdir(parents=True, exist_ok=True)
    genes.to_csv(ref / f"{BUILD}.genes.tsv", sep="\t", index=False)
    (ref / f"{BUILD}.gtf").write_text("".join(f'{g.chr}\tfake\texon\t{g.start + 1}\t{g.end}\t.\t{g.strand}\t.\ttranscript_id "{g.gene_id}.1";\n'
                                              for g in genes.itertuples()))
    (d / "11_reports/cohort").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": list(SAMPLES), "condition": ["no_heat_shock", "heat_shock"], "timepoint": [0, 30],
                  "replicate": [0, 0], "crpmsi_factor": [1.0, 1.0]}).to_csv(d / "11_reports/cohort/global_summary.tsv", sep="\t", index=False)
    (d / "04_counts").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample": list(SAMPLES), "condition": ["no_heat_shock", "heat_shock"], "timepoint": [0, 30], "replicate": [0, 0],
                  "main_reads": [1_000_000, 800_000], "spike_reads": [10_000, 15_000]}).to_csv(d / "04_counts/counts_master.tsv", sep="\t", index=False)

    rng = np.random.default_rng(seed)
    fa = fasta_dir / BUILD / f"{BUILD}.fa"
    fa.parent.mkdir(parents=True, exist_ok=True)
    with open(fa, "w") as f:
        for chrom, n in CHROMS.items():
            f.write(f">{chrom}\n{''.join(rng.choice(list('ACGT'), n))}\n")
    pysam.faidx(str(fa))

    for sample in SAMPLES:
        arr = signal_arrays(genes, sample)
        for kd in ("3p", "5p"):
            for st in ("pos", "neg"):
                write_bw(d / "05_normalized_tracks" / sample / kd / f"{sample}.{kd}.{st}.sicpm.bw", arr[(kd, st)])
                write_bw(d / "03_genome_tracks" / sample / kd / f"{sample}.{kd}.{st}.bw", arr[(kd, st)])
        pm = d / "08_pol_metrics" / sample
        pm.mkdir(parents=True, exist_ok=True)
        body_ct = np.array([_fold(k, sample)[0] * 500 + 200 for k in range(len(genes))])
        pd.DataFrame({"gene_id": genes.gene_id, "gene_name": genes.gene_name, "tss_count": (body_ct * 3).astype(int),
                      "body_count": body_ct.astype(int), "is_truncated": 0}).to_csv(pm / "pol_gene_metrics.tsv", sep="\t", index=False)
        dt = d / "06_divergent_tx" / sample
        dt.mkdir(parents=True, exist_ok=True)
        rows = [(c, x - 300, x + 300, 10.0, 0.99) for c, x in enhancer_centers()]
        g5 = genes.iloc[5]
        rows.append((g5.chr, int(g5.tss) - 100, int(g5.tss) + 100, 10.0, 0.99))   # sits on a promoter: must be excluded
        pd.DataFrame(rows).to_csv(dt / "divergent_transcription.bed", sep="\t", header=False, index=False)
        fr = d / "07_functional_regions" / sample
        fr.mkdir(parents=True, exist_ok=True)
        lines = ["#chrom\tstart\tend\tname\tscore\tstrand\tthickStart\tthickEnd\titemRgb"]
        lines += [f"{c}\t{x - 300}\t{x + 300}\tEnhancers\t0\t.\t{x - 300}\t{x + 300}\t{ENHANCER_COLOR}" for c, x in enhancer_centers()]
        lines.append("chr1\t10000\t16000\tGene_body\t0\t+\t10000\t16000\t255,0,0")
        (fr / "functional_regions.bed").write_text("\n".join(lines) + "\n")
    return genes


def write_manifest_and_de(tmp, genes):
    """datasets_manifest.tsv and a DE table (induced genes 0-9, repressed 10-29) under <tmp>."""
    pd.DataFrame([{"dataset_dir": DS, "organism": "human", "stressor": "heat_shock", "stressor_type": "thermal",
                   "baseline_condition": "no_heat_shock", "treated_condition": "heat_shock",
                   "usable_timepoints": "0;30", "include_in_cross_species": "yes", "spikein_genome": "dm6",
                   "assay_type": "PRO-seq", "notes": "", "arm_label": ""}]).to_csv(Path(tmp) / "datasets_manifest.tsv", sep="\t", index=False)
    pd.DataFrame([{"group": "Inducible HSP70", "organism": "human", "gene_symbols": "HSPX0", "notes": "fixture"}]).to_csv(
        Path(tmp) / "chaperone_ortholog_manifest.tsv", sep="\t", index=False)
    n = len(genes)
    lfc, padj = np.zeros(n), np.full(n, 0.9)
    lfc[:10], padj[:10] = 3.0, 1e-6
    lfc[10:30], padj[10:30] = -1.7, 1e-6
    de = pd.DataFrame({"dataset": DS, "arm_label": "", "treated_timepoint_min": 30, "gene_id": genes.gene_id,
                       "gene_name": genes.gene_name, "log2FoldChange": lfc, "pvalue": padj, "padj": padj, "organism": "human",
                       "baseline_condition": "no_heat_shock", "treated_condition": "heat_shock"})
    ko = de.assign(arm_label="KO", log2FoldChange=-de["log2FoldChange"])   # a second arm with the opposite calls
    p = Path(tmp) / "de_track_fixture.tsv"
    pd.concat([de, ko], ignore_index=True).to_csv(p, sep="\t", index=False)
    return p
