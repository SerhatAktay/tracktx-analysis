#!/usr/bin/env python3
"""build_arabidopsis_orthologs.py -- strictly one-to-one human / Arabidopsis orthologs, for 5_cross_species/arabidopsis_agreement.py.

orthologs_1to1.tsv (Ensembl BioMart) covers animals only, so the plant pairs come from a second source: PANTHER's reference-genome
orthologs. PANTHER names the two proteins by UniProt accession; UniProt tables give the human gene symbol and the Arabidopsis AGI locus.
A pair is kept when, after this mapping, the human symbol and the AGI locus each occur in exactly one pair (any PANTHER ortholog type,
LDO or O, counts against uniqueness).

--download-dir must hold (public files, downloaded once):
  RefGenomeOrthologs  unpacked from https://data.pantherdb.org/ftp/ortholog/current_release/RefGenomeOrthologs.tar.gz (PANTHER 19.0)
  arath.tsv           https://rest.uniprot.org/uniprotkb/stream?query=%28organism_id%3A3702%29&fields=accession%2Cgene_oln&format=tsv
  human.tsv           https://rest.uniprot.org/uniprotkb/stream?query=%28organism_id%3A9606%29+AND+%28reviewed%3Atrue%29&fields=accession%2Cgene_primary%2Cprotein_name&format=tsv
The table in config/ was built from downloads of 30 November 2026.

Usage: python3 build_arabidopsis_orthologs.py --download-dir D --out ../../config/orthologs_arabidopsis_1to1.tsv
"""
import argparse
from pathlib import Path

import pandas as pd


def one_to_one(panther_lines, human, arath):
    """DataFrame human, agi: strictly one-to-one pairs. panther_lines: iterable of tab-separated PANTHER ortholog lines;
    human: frame accession, symbol; arath: frame accession, loci (UniProt 'gene_oln' text)."""
    pairs = set()
    for line in panther_lines:
        a, b = line.split("\t")[:2]
        if a.startswith("ARATH|") and b.startswith("HUMAN|"):
            a, b = b, a
        if a.startswith("HUMAN|") and b.startswith("ARATH|"):
            pairs.add((a.split("UniProtKB=")[1], b.split("UniProtKB=")[1]))
    p = pd.DataFrame(sorted(pairs), columns=["hacc", "aacc"])
    at = arath.set_axis(["aacc", "loci"], axis=1)
    at = at.assign(agi=at.loci.fillna("").str.upper().str.findall(r"AT[1-5CM]G\d{5}"))
    at = at[at.agi.str.len() == 1].assign(agi=lambda d: d.agi.str[0])          # a protein that names several loci is not one gene
    m = p.merge(human.set_axis(["hacc", "human"], axis=1), on="hacc").merge(at[["aacc", "agi"]], on="aacc")
    m = m[["human", "agi"]].dropna().drop_duplicates()
    return m[~m.human.duplicated(keep=False) & ~m.agi.duplicated(keep=False)].sort_values("human").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.download_dir)
    with open(d / "RefGenomeOrthologs") as fh:
        t = one_to_one(fh, pd.read_csv(d / "human.tsv", sep="\t").iloc[:, :2], pd.read_csv(d / "arath.tsv", sep="\t").iloc[:, :2])
    t.to_csv(a.out, sep="\t", index=False)
    print(f"{len(t)} one-to-one pairs -> {a.out}")


if __name__ == "__main__":
    main()
