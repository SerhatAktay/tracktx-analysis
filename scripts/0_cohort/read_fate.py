#!/usr/bin/env python3
"""
read_fate.py -- what happened to the reads of every library, and how long the trimmed reads are.

Fate: from trim_stats.tsv (reads in) and bowtie2_primary.log (alignment outcome) of each library, as percentages of the reads (single end)
or read pairs (paired end) that entered the run: removed in trimming, not aligned, aligned more than once, aligned once.
For paired end, "not aligned" holds the pairs without a concordant or discordant alignment (single mates may still align).
Lengths: trimmed read 1 of the first 200,000 reads of each library.

Run: python3 read_fate.py --results-dir <TrackTx results>     Output: results/tables/supplement/read_fate.tsv, read_lengths.tsv
"""
import argparse
import collections
import gzip
import itertools
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N = 200_000


def count(text, pattern):
    m = re.search(r"^\s*(\d+) \([\d.]+%\) " + pattern, text, re.M)
    return int(m.group(1)) if m else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    results = Path(ap.parse_args().results_dir)
    out = ROOT / "results/tables/supplement"
    fate, lengths = [], []
    for log in sorted(results.glob("*/02_alignments/*/bowtie2_primary.log")):
        dataset, library = log.parts[-4], log.parts[-2]
        trim = log.parents[2] / "01_trimmed_fastq" / library
        reads_in = int((trim / "trim_stats.tsv").read_text().splitlines()[1].split("\t")[2])
        text = log.read_text()
        total = int(re.search(r"^(\d+) reads; of these:", text, re.M).group(1))
        if "were paired; of these" in text:
            unique = count(text, "aligned concordantly exactly 1 time") + count(text, "aligned discordantly 1 time")
            multi = count(text, "aligned concordantly >1 times")
        else:
            unique = count(text, "aligned exactly 1 time")
            multi = count(text, "aligned >1 times")
        parts = {"trimmed_away": reads_in - total, "not_aligned": total - unique - multi, "multiple": multi, "unique": unique}
        assert min(parts.values()) >= 0, (dataset, library, parts)
        fate.append([dataset, library, reads_in] + [f"{100 * v / reads_in:.3f}" for v in parts.values()])
        fq = next(p for p in (trim / "final_R1.fastq", trim / "final_R1.fastq.gz") if p.exists())
        with (gzip.open if fq.suffix == ".gz" else open)(fq, "rt") as fh:
            hist = collections.Counter(len(s) - 1 for s in itertools.islice(fh, 1, 4 * N, 4))
        lengths += [[dataset, library, k, v] for k, v in sorted(hist.items())]
        print(dataset, library, fate[-1][3:], flush=True)
    for name, head, rows in (("read_fate", "dataset_dir library reads_in trimmed_away not_aligned multiple unique", fate),
                             ("read_lengths", "dataset_dir library length reads", lengths)):
        (out / f"{name}.tsv").write_text("\t".join(head.split()) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))


if __name__ == "__main__":
    main()
