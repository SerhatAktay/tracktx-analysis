"""short5.py -- start-site calls from short reads only (used by figure_set/scripts/gene_calls.py and scripts/5_cross_species/tsn_motifs.py)."""
from collections import Counter
from pathlib import Path

MIN_READS = 3


# Single-end datasets in which most reads have the full sequencing length: the 5' end of such a read is not the start of the RNA, so
# start sites are called only from reads whose aligned length is at most this (rice, 51-nt reads; 30 to 49 nt give the same pause distance).
# Cassava reads end at 95 nt: a full-length read gives a false start 94 nt upstream of its 3' end, and with it a false pause at +94.
FIVE_MAXLEN = {"rice_PRJNA586887": 45, "cassava_GSE114758": 90}


# Datasets with UMIs. The BAM these functions read is the one before deduplication (the pipeline removes duplicates only when it makes the
# coverage tracks), so molecules, not reads, are counted here.
UMI_DATASETS = ("cassava_GSE114758",)


def molecules(umis):
    """Number of molecules among the reads of one 5' position and strand, from a Counter of their UMIs, by the 'directional' rule of UMI-tools
    1.1.6 (the pipeline's method): UMI b belongs to UMI a when they differ in one base and count(a) >= 2 * count(b) - 1."""
    seen, n = set(), 0
    for u, _ in sorted(umis.items(), key=lambda kv: (-kv[1], kv[0])):
        if u in seen:
            continue
        n += 1
        seen.add(u)
        stack = [u]
        while stack:
            a = stack.pop()
            for i, base in enumerate(a):
                for x in "ACGTN":
                    b = a[:i] + x + a[i + 1:]
                    if x != base and b in umis and b not in seen and umis[a] >= 2 * umis[b] - 1:
                        seen.add(b)
                        stack.append(b)
    return n


def baseline_bam(dataset_dir, sample):
    """The baseline BAM of a sample: the merged replicates, or the library itself where a condition has one library (cassava)."""
    base = Path(dataset_dir) / "02_alignments"
    for p in (base / "_merged" / f"{sample}.bam", base / sample / f"{sample}.bam"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no baseline BAM for {sample} under {base}")


def open_short_reads(bam, link):
    """The merged baseline BAM, linked and indexed under `link` (results stay untouched)."""
    import pysam
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and not link.exists():      # left behind by an earlier run whose target is gone
        link.unlink()
    if not link.exists():
        link.symlink_to(bam)
    bai = Path(f"{link}.bai")
    if not bai.exists() or bai.stat().st_mtime < bam.stat().st_mtime:
        pysam.index(str(link))
    return pysam.AlignmentFile(str(link))


def short_argmax(sam, chrom, lo, hi, strand, maxlen, umi=False):
    """(position in [lo, hi) with most 5' ends of reads of at most `maxlen` aligned nt on `strand`, or None; that count). With `umi`, the count
    is of molecules (the UMI is the last '_' field of the read name)."""
    if chrom not in sam.references or lo < 0:
        return None, 0
    n, tags = Counter(), {}
    for r in sam.fetch(chrom, max(0, lo - 200), hi + 200):
        if r.is_secondary or r.is_unmapped or r.mapping_quality < 10 or r.is_reverse != (strand == "-") or r.query_alignment_length > maxlen:
            continue
        p = r.reference_end - 1 if r.is_reverse else r.reference_start
        if lo <= p < hi:
            n[p] += 1
            if umi:
                tags.setdefault(p, Counter())[r.query_name.rsplit("_", 1)[1]] += 1
    if umi:
        n = Counter({p: molecules(t) for p, t in tags.items()})
    if not n:
        return None, 0
    p, c = n.most_common(1)[0]
    return (p, c) if c >= MIN_READS else (None, c)


if __name__ == "__main__":      # self-check of the UMI rule: python3 lib/short5.py
    assert molecules(Counter(AAAAAA=10, AAAAAT=1)) == 1                  # a sequencing error of a frequent UMI
    assert molecules(Counter(AAAAAA=5, AAAAAT=4)) == 2                   # two frequent neighbours are two molecules
    assert molecules(Counter(AAAAAA=1, CCCCCC=1)) == 2                   # unrelated UMIs
    assert molecules(Counter(AAAAAA=8, AAAAAT=3, AAAATT=2)) == 1         # chains through a neighbour
    print("short5 self-check passed")
