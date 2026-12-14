#!/usr/bin/env python3
"""
tsn_motifs.py -- Sequence around transcription start nucleotides, per sample, baseline only.

Purpose
-------
For every sample, the base composition around three kinds of positions in the baseline
condition: (1) the TSN at gene promoters (+1 nt, from 5' end signal), (2) the Pol II pause peak
(from 3' end signal), (3) the TSNs of enhancers (one per strand, from 5' end signal inside each
divergent-transcription call that is not a promoter). Each is drawn as an information-content
logo, 5 nt either side of the position, in the direction of transcription. Positions are called
the same way in every species, so the logos can be compared across the cohort.

Inputs
------
--results-dir  TrackTx results/: 03_genome_tracks/<baseline>/{5p,3p}/*.{pos,neg}.bw (unique
               mappers), 06_divergent_tx/<baseline>/divergent_transcription.bed, the gene
               catalog under 00_references.
--tracktx-dir  TrackTx checkout; genome FASTAs from assets/references/<build>/<build>.fa.
Samples come from cohort_samples.py.

Outputs
-------
tables/cross_species/tsn_motifs/tsn_sequences.tsv   one row per called position
figures/<dataset>/tsn_motifs/tsn_motifs_<dataset>.{png,pdf}
figures/cross_species/tsn_motifs/tsn_motifs_all_samples.{png,pdf}

Calling rules (identical for every sample)
------------------------------------------
5' signal comes from the 5p bigWig for single-end data and from mate 1 (original R2) of the
merged baseline BAM for paired-end data (see open_mate1); the BAM is indexed through a symlink
under tables/cross_species/tsn_motifs/.bam_index so results/ stays untouched.
Promoter TSN: position of the highest 5' signal on the sense strand within 50 nt of the
annotated TSS, at least 3 reads. Pause peak: position of the highest 3' signal on the sense
strand from +1 to +150 nt after the TSS, at least 3 reads. Enhancer TSN: for each divergent
call at least 1 kb from every annotated transcript start, the highest 5' signal on
the + strand and on the - strand inside the call, at least 3 reads each; the - strand
sequence is reverse-complemented. One position per distinct gene start. Logos use a uniform
background (2 bits maximum), so GC-rich genomes show some information everywhere.
Organelle contigs and unplaced scaffolds are skipped.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
import short5  # noqa: E402
import cohort_samples
from style import apply_style, savefig
from tracks import far_from_starts, find_genome_build_dir, is_scaffold_chrom, load_gene_catalog, resolve_fasta_path, transcript_starts

FLANK, MIN_READS = 5, 3
CLASSES = [("Promoter TSN", "tss"), ("Pause peak", "pause"), ("Enhancer TSN", "enh")]
ORGANELLE = re.compile(r"^((chr)?(M|MT|Mt|Pt|C|Pltd|Mito)|scaf.*)$", re.I)
COMP = str.maketrans("ACGT", "TGCA")


def skip_chrom(c):
    return bool(ORGANELLE.match(c)) or is_scaffold_chrom(c)


def argmax_call(bw, chrom, lo, hi):
    """Position of the highest signal in [lo, hi), or None if below MIN_READS or out of range."""
    sizes = bw.chroms()
    if lo < 0 or chrom not in sizes or hi > sizes[chrom]:
        return None
    v = np.abs(np.nan_to_num(np.array(bw.values(chrom, lo, hi))))      # minus-strand tracks hold negative values
    if v.size == 0 or v.max() < MIN_READS:
        return None
    return lo + int(v.argmax())


def open_bws(sample_dir, kind):
    import pyBigWig
    o = {}
    for st in ("pos", "neg"):
        f = [x for x in (sample_dir / kind).glob(f"*.{kind}.{st}.bw") if "allMap" not in x.name]
        o[st] = pyBigWig.open(str(f[0]))
    return o


def open_mate1(res, smp, cache):
    """Merged baseline BAM if the dataset is paired-end, else None (single-end keeps the 5p bigWig).
    The pipeline's 5p/3p tracks use mate 2 (RC of R1, the Pol II end) only. Its 5' end is the RNA 5'
    end only when mate 2 spans the whole RNA (89% of mouse pairs, 70% of dog pairs, 1% of fly pairs; 5% sample of the merged baseline BAM, mate 2 aligned length >= fragment length), so for
    paired-end data the TSN is called from mate 1 (original R2, flag 64) instead."""
    import pysam
    bam = res / smp["dataset"] / "02_alignments" / "_merged" / f"{smp['baseline']}.bam"
    if not bam.exists():
        return None
    link = cache / smp["dataset"] / bam.name
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(bam)
    bai = Path(f"{link}.bai")
    if not bai.exists() or bai.stat().st_mtime < bam.stat().st_mtime:     # new or re-aligned BAM
        pysam.index(str(link))
    sam = pysam.AlignmentFile(str(link))
    return sam if next(sam.fetch(until_eof=True)).is_paired else None


def argmax_mate1(sam, chrom, lo, hi, strand):
    """Position in [lo, hi) with most distinct mate-1 5' ends on `strand` (distinct = mate-2 start + UMI
    from the read name, so PCR duplicates count once), or None if below MIN_READS."""
    if chrom not in sam.references:
        return None
    seen = defaultdict(set)
    for r in sam.fetch(chrom, max(0, lo - 400), hi + 400):
        if not r.is_read1 or r.is_secondary or r.mapping_quality < 10 or r.is_reverse != (strand == "-"):
            continue
        p = r.reference_end - 1 if r.is_reverse else r.reference_start
        if lo <= p < hi:
            seen[p].add((r.next_reference_start, r.query_name.partition("_")[2]))
    if not seen:
        return None
    p = max(seen, key=lambda k: len(seen[k]))
    return p if len(seen[p]) >= MIN_READS else None


def call_positions(res, smp, genes, cache):
    sd = res / smp["dataset"] / "03_genome_tracks" / smp["baseline"]
    b5, b3 = open_bws(sd, "5p"), open_bws(sd, "3p")
    m1 = open_mate1(res, smp, cache)
    ds = smp["dataset"]
    short = None
    if ds in short5.FIVE_MAXLEN:
        bam = short5.baseline_bam(res / ds, smp["baseline"])
        short = short5.open_short_reads(bam, cache / ds / bam.name)

    def five(chrom, lo, hi, s):
        if short is not None:
            return short5.short_argmax(short, chrom, lo, hi, s, short5.FIVE_MAXLEN[ds], umi=ds in short5.UMI_DATASETS)[0]
        return argmax_mate1(m1, chrom, lo, hi, s) if m1 else argmax_call(b5["pos" if s == "+" else "neg"], chrom, lo, hi)
    calls = []
    for g in genes.drop_duplicates(["chr", "strand", "tss"]).itertuples():
        if skip_chrom(g.chr):
            continue
        t, s = int(g.tss), g.strand
        st = "pos" if s == "+" else "neg"
        p = five(g.chr, t - 50, t + 51, s)
        if p is not None:
            calls.append(("tss", g.chr, p, s))
        lo, hi = (t + 1, t + 151) if s == "+" else (t - 150, t)
        p = argmax_call(b3[st], g.chr, lo, hi)
        if p is not None:
            calls.append(("pause", g.chr, p, s))
    bed = res / smp["dataset"] / "06_divergent_tx" / smp["baseline"] / "divergent_transcription.bed"
    d = pd.read_csv(bed, sep="\t", header=None, usecols=[0, 1, 2], names=["chr", "s", "e"], dtype={"chr": str})
    d = d[far_from_starts(transcript_starts(res, smp["dataset"]), d.chr, d.s, d.e)]
    for r in d.itertuples():
        if skip_chrom(r.chr):
            continue
        for sg, st in (("+", "pos"), ("-", "neg")):
            p = five(r.chr, r.s, r.e, sg)
            if p is not None:
                calls.append(("enh", r.chr, p, sg))
    return calls


def fetch(fa, calls, label):
    rows = []
    keys = set(fa.keys())
    for cls, chrom, pos, strand in calls:
        if chrom not in keys or pos - FLANK < 0:
            continue
        seq = str(fa[chrom][pos - FLANK:pos + FLANK + 1]).upper()
        if len(seq) != 2 * FLANK + 1 or set(seq) - set("ACGT"):
            continue
        if strand == "-":
            seq = seq.translate(COMP)[::-1]
        rows.append({"sample": label, "cls": cls, "chrom": chrom, "pos": pos, "strand": strand, "seq": seq})
    return rows


def logo(ax, seqs, title):
    import logomaker
    if len(seqs) < 20:
        ax.text(0.5, 0.5, f"too few positions (n={len(seqs)})", ha="center", va="center", transform=ax.transAxes, fontsize=8)
        ax.set_axis_off(); return
    mat = logomaker.alignment_to_matrix(list(seqs), to_type="information", pseudocount=0.5)
    mat.index = np.arange(-FLANK, FLANK + 1)
    logomaker.Logo(mat, ax=ax, color_scheme="classic")
    ax.set_ylim(0, 2.0); ax.set_xticks([-FLANK, 0, FLANK]); ax.set_xticklabels([f"-{FLANK}", "0", f"+{FLANK}"])
    ax.set_title(f"{title} (n={len(seqs):,})", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--tracktx-dir", required=True, help="TrackTx checkout (reference indexes under assets/references)")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--replot", action="store_true", help="reuse tsn_sequences.tsv, skip bigWig calling")
    args = ap.parse_args()
    apply_style()
    out, res = Path(args.outdir), Path(args.results_dir)
    _, tabdir = common.script_output_dirs(out, "tsn_motifs")
    allfigdir = out / "figures" / "cross_species" / "tsn_motifs"; allfigdir.mkdir(parents=True, exist_ok=True)
    tsv = tabdir / "tsn_sequences.tsv"
    smps = cohort_samples.samples(res, Path(__file__).resolve().parents[2] / "config")
    if args.replot and tsv.exists():
        df = pd.read_csv(tsv, sep="\t")
    else:
        from pyfaidx import Fasta
        allrows = []
        for smp in smps:
            build, gpath = find_genome_build_dir(res, smp["dataset"])
            genes = load_gene_catalog(gpath)
            fa_path = resolve_fasta_path(Path(args.tracktx_dir) / "assets" / "references", build, smp["dataset"])
            if fa_path is None:
                print(f"skip {smp['label']}: no genome FASTA for build {build}"); continue
            fa = Fasta(str(fa_path))
            rows = fetch(fa, call_positions(res, smp, genes, tabdir / ".bam_index"), smp["label"])
            allrows += rows
            print(smp["label"], pd.Series([r["cls"] for r in rows]).value_counts().to_dict(), flush=True)
        df = pd.DataFrame(allrows)
        df.to_csv(tsv, sep="\t", index=False)

    def draw(axes, label):
        for ax, (title, cls) in zip(axes, CLASSES):
            logo(ax, df[(df["sample"] == label) & (df.cls == cls)].seq.tolist(), title)

    for smp in smps:
        fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.2))
        draw(axes, smp["label"]); fig.suptitle(smp["label"] + ", baseline", fontsize=9, y=1.05); fig.tight_layout()
        figdir = out / "figures" / smp["dataset"] / "tsn_motifs"; figdir.mkdir(parents=True, exist_ok=True)
        savefig(fig, figdir / f"tsn_motifs_{smp['dataset']}.png"); plt.close(fig)
    fig, axes = plt.subplots(len(smps), 3, figsize=(8.5, 1.75 * len(smps)))
    for i, smp in enumerate(smps):
        draw(axes[i], smp["label"])
        axes[i][0].set_ylabel(smp["label"], fontsize=7, rotation=0, ha="right", va="center", labelpad=8)
    fig.tight_layout()
    savefig(fig, allfigdir / "tsn_motifs_all_samples.png")


if __name__ == "__main__":
    main()
