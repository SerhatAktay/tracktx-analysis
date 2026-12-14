#!/usr/bin/env python3
"""
build_ortholog_ids.py -- 1:1 orthologs by gene ID, to test that the symbol join of orthologs_1to1.tsv does not bias the cross-species results.

The annotations of the cohort carry gene symbols only (RefSeq, Ensembl dm6, canFam6), so gene IDs are recovered here:
  symbol_to_id  annotation symbol -> stable ID, through NCBI gene_info (current symbol first, then a synonym that is unique and not a
                current symbol). Human and mouse: Ensembl gene ID. Drosophila: FlyBase gene ID. Dog: the Ensembl ID of its NCBI 1:1
                human ortholog (the Ensembl dog assembly of the compara release does not match the NCBI dog gene IDs), kind
                'via_human_ortholog'; dog pairs with mouse and Drosophila therefore go through the human gene.
  pairs         Ensembl compara one-to-one orthologs among human, mouse and Drosophila (protein_default homologies, union of both
                directions, kept only when each gene occurs once in the pair).
Only protein-coding genes are kept.

Inputs : --download-dir with (downloaded here when missing)
           {Homo_sapiens,Mus_musculus,Canis_familiaris,Drosophila_melanogaster}.gene_info.gz   NCBI gene/DATA/GENE_INFO
           gene_orthologs.gz                                                                   NCBI gene/DATA
           ens_{homo_sapiens,mus_musculus,drosophila_melanogaster}.tsv.gz                      Ensembl release-116 compara homologies
Outputs: config/orthologs_ids_pairs.tsv, config/symbol_to_id.tsv
"""
import argparse
import gzip
import urllib.request
from pathlib import Path

import pandas as pd

NCBI = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/"
ENS = "https://ftp.ensembl.org/pub/release-116/tsv/ensembl-compara/homologies/{s}/Compara.116.protein_default.homologies.tsv.gz"
SPECIES = {"human": ("Homo_sapiens", 9606, "Mammalia", "homo_sapiens", "Ensembl:"),
           "mouse": ("Mus_musculus", 10090, "Mammalia", "mus_musculus", "Ensembl:"),
           "dog": ("Canis_familiaris", 9615, "Mammalia", "canis_lupus_familiaris", None),
           "drosophila": ("Drosophila_melanogaster", 7227, "Invertebrates", "drosophila_melanogaster", "FLYBASE:")}


def fetch(url, dest):
    if not dest.exists():
        print("downloading", url)
        urllib.request.urlretrieve(url, dest)


def xref(s, prefix):
    for t in s.split("|"):
        if t.startswith(prefix):
            return t[len(prefix):]
    return None


def symbol_map(gi):
    """current symbol and unique-synonym -> GeneID of one species' gene_info frame."""
    a = gi.drop_duplicates("Symbol", keep=False).set_index("Symbol")["GeneID"]
    syn = gi.assign(S=gi["Synonyms"].str.split("|")).explode("S")
    syn = syn[(syn["S"] != "-") & ~syn["S"].isin(gi["Symbol"])].drop_duplicates("S", keep=False).set_index("S")["GeneID"]
    return a, syn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download-dir", required=True)
    ap.add_argument("--config-dir", default=str(Path(__file__).resolve().parents[2] / "config"))
    args = ap.parse_args()
    dl, cfg = Path(args.download_dir), Path(args.config_dir)
    dl.mkdir(parents=True, exist_ok=True)
    for sp, (f, _, grp, ens, _) in SPECIES.items():
        fetch(f"{NCBI}GENE_INFO/{grp}/{f}.gene_info.gz", dl / f"{f}.gene_info.gz")
        if sp != "dog":
            fetch(ENS.format(s=ens), dl / f"ens_{ens}.tsv.gz")
    fetch(NCBI + "gene_orthologs.gz", dl / "gene_orthologs.gz")

    gene_info, ids = {}, {}
    for sp, (f, tax, _, _, prefix) in SPECIES.items():
        gi = pd.read_csv(dl / f"{f}.gene_info.gz", sep="\t", usecols=[0, 1, 2, 4, 5, 9], dtype=str)
        gi = gi[(gi["#tax_id"] == str(tax)) & (gi["type_of_gene"] == "protein-coding")]
        gene_info[sp] = gi
        if prefix:
            gi = gi.assign(eid=gi["dbXrefs"].map(lambda s: xref(s, prefix))).dropna(subset=["eid"])
            ids[sp] = gi.set_index("GeneID")["eid"]

    # human-dog 1:1 from NCBI (human is the hub for dog)
    with gzip.open(dl / "gene_orthologs.gz", "rt") as fh:
        next(fh)
        hd = pd.DataFrame([r for r in (l.rstrip("\n").split("\t") for l in fh) if r[0] == "9606" and r[3] == "9615" and r[2] == "Ortholog"],
                          columns=["t", "human", "rel", "t2", "dog"])[["human", "dog"]]
    hd = hd[~hd["human"].duplicated(keep=False) & ~hd["dog"].duplicated(keep=False)]
    ids["dog"] = hd.set_index("dog")["human"].map(ids["human"]).dropna()

    rows = []
    for sp in SPECIES:
        a, syn = symbol_map(gene_info[sp])
        for kind, m in (("symbol", a), ("synonym", syn)):
            e = m.map(ids[sp]).dropna()
            rows += [(sp, s, "via_human_ortholog" if sp == "dog" else kind, i) for s, i in e.items()]
    s2i = pd.DataFrame(rows, columns=["species", "symbol", "kind", "id"])
    s2i.to_csv(cfg / "symbol_to_id.tsv", sep="\t", index=False)

    pairs = []
    for sp in ("human", "mouse", "drosophila"):
        d = pd.read_csv(dl / f"ens_{SPECIES[sp][3]}.tsv.gz", sep="\t", usecols=["gene_stable_id", "species", "homology_type", "homology_gene_stable_id", "homology_species"])
        d = d[d["homology_type"] == "ortholog_one2one"]
        for sp2 in ("human", "mouse", "drosophila"):
            if sp2 != sp:
                x = d[d["homology_species"] == SPECIES[sp2][3]]
                pairs.append(pd.DataFrame({"species_a": sp, "id_a": x["gene_stable_id"], "species_b": sp2, "id_b": x["homology_gene_stable_id"]}))
    p = pd.concat(pairs)
    order = {"human": 0, "mouse": 1, "drosophila": 2}
    flip = p["species_a"].map(order) > p["species_b"].map(order)
    p.loc[flip, ["species_a", "id_a", "species_b", "id_b"]] = p.loc[flip, ["species_b", "id_b", "species_a", "id_a"]].to_numpy()
    out = []
    for _, x in p.drop_duplicates().groupby(["species_a", "species_b"]):
        out.append(x[~x["id_a"].duplicated(keep=False) & ~x["id_b"].duplicated(keep=False)])
    out = pd.concat(out)
    out.to_csv(cfg / "orthologs_ids_pairs.tsv", sep="\t", index=False)
    print(out.groupby(["species_a", "species_b"]).size())
    print(s2i.groupby(["species", "kind"]).size())


if __name__ == "__main__":
    main()
