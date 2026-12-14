#!/usr/bin/env python3
"""fetch_orthologs.py -- build orthologs_1to1.tsv (human-hub 1:1 orthologs) from Ensembl BioMart, for ortholog_conservation.py.

One BioMart query per target species (dog, mouse, drosophila) against the human gene set, keeping rows whose orthology
type is `ortholog_one2one` and where the human and the target gene symbol are unique in the result. Species are joined
through the human gene, so a dog-mouse pair exists only when both are 1:1 to the same human gene. Output columns (gene
symbols, as in TrackTx's gene_name column): human, dog, mouse, drosophila (empty = no 1:1 ortholog).

Caveats
  * Symbols, not IDs. The annotations of the cohort differ from Ensembl's (human hs1/T2T RefSeq; dog canFam6 Dog10K against
    Ensembl ROS_Cfam_1.0; mm10; dm6/FlyBase), so symbols match for well-annotated genes and often not for others.
    ortholog_conservation.py prints, per dataset, how many table symbols it finds; low coverage means a symbol mismatch,
    not biology. build_ortholog_ids.py provides the ID-based check.
  * Arabidopsis is absent: 1:1 animal-plant orthology is sparse and needs a different approach (OrthoFinder, eggNOG).

Usage: python3 fetch_orthologs.py --out orthologs_1to1.tsv
"""

import argparse
import io
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

HOSTS = ["https://www.ensembl.org", "https://useast.ensembl.org", "https://asia.ensembl.org"]
TARGETS = {"dog": "clfamiliaris", "mouse": "mmusculus", "drosophila": "dmelanogaster"}
QUERY = (
    '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
    '<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" count="" datasetConfigVersion="0.6">'
    '<Dataset name="hsapiens_gene_ensembl" interface="default">'
    '<Attribute name="ensembl_gene_id"/><Attribute name="external_gene_name"/>'
    '<Attribute name="{sp}_homolog_associated_gene_name"/><Attribute name="{sp}_homolog_orthology_type"/>'
    '</Dataset></Query>'
)


def fetch(species_prefix, retries=3):
    q = urllib.parse.quote(QUERY.format(sp=species_prefix))
    last = None
    for host in HOSTS:
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(f"{host}/biomart/martservice?query={q}", timeout=120) as r:
                    body = r.read().decode()
                if body.lstrip().startswith("<"):        # HTML error page ("Service unavailable" etc.)
                    raise RuntimeError("BioMart returned an HTML error page")
                if body.startswith("Query ERROR"):       # bad attribute name (Ensembl renames species prefixes): retrying cannot help
                    raise SystemExit(f"BioMart rejected the query for {species_prefix}: {body.strip()}")
                return pd.read_csv(io.StringIO(body), sep="\t")
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[warn] {host} attempt {attempt + 1}/{retries} for {species_prefix}: {e}", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
    raise SystemExit(f"BioMart unreachable for {species_prefix}: {last}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="orthologs_1to1.tsv")
    args = ap.parse_args()

    merged = None
    for organism, prefix in TARGETS.items():
        df = fetch(prefix)
        df.columns = ["human_id", "human", organism, "type"]
        df = df[(df["type"] == "ortholog_one2one") & df["human"].notna() & df[organism].notna()]
        df = df[~df["human"].duplicated(keep=False) & ~df[organism].duplicated(keep=False)]
        df = df[["human_id", "human", organism]]
        print(f"[ok] human-{organism}: {len(df)} 1:1 pairs")
        merged = df if merged is None else merged.merge(df, on=["human_id", "human"], how="outer")
    merged = merged.drop(columns="human_id").drop_duplicates()
    merged.to_csv(args.out, sep="\t", index=False)
    print(f"Wrote {len(merged)} human-hub rows to {args.out}")


if __name__ == "__main__":
    main()
