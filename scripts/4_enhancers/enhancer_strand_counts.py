#!/usr/bin/env python3
"""
enhancer_strand_counts.py -- raw reads per strand of every enhancer region, at baseline and after heat shock (the input of the published eClusterer expression filter).

The published tool keeps a cluster when at least five of its enhancers pass a read threshold on both strands ("eRPK 20 on both strands"). The published tables do not carry
the per-strand counts, so eclusters_published.py calibrated the threshold on the dog tracks (8 raw reads per strand gave the best match). This script counts the raw 3' end reads
(5' end reads for GRO-seq) of the merged baseline and heat shock tracks in every region of the enhancer_de table of each dataset, so that the same filter can be applied to every dataset.

Output: tables/cross_species/enhancer_strand_counts/<dataset>.tsv   columns: chrom, start, end, base_pos, base_neg, hs_pos, hs_neg
Run: python3 enhancer_strand_counts.py --results-dir R --manifest-dir M --outdir O
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import cohort_samples  # noqa: E402
import common  # noqa: E402
from tracks import bw_sum  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    import pyBigWig
    out = Path(a.outdir)
    _, tabdir = common.script_output_dirs(out, "enhancer_strand_counts")
    R = Path(a.results_dir)
    for smp in cohort_samples.samples(a.results_dir, a.manifest_dir):
        ds = smp["dataset"]
        if smp["treated"] is None:
            continue
        tpath = out / "tables" / ds / "enhancer_de" / f"enhancer_de_replicate_{ds}.tsv"
        if not tpath.exists():
            continue
        tp = float(smp["treated"].rsplit("_merged", 1)[0].rsplit("_", 1)[1].replace("_", "."))
        ed = pd.read_csv(tpath, sep="\t", dtype={"chrom": str}, low_memory=False)
        ed = ed[(ed["rule"] == "all") & (ed["norm_variant"] == "primary") & (ed["treated_timepoint_min"].astype(float) == tp)]
        reg = ed[["chrom", "start", "end"]].drop_duplicates().reset_index(drop=True)
        end = "5p" if ds.startswith("arabidopsis") else "3p"            # GRO-seq: the 5' end of the read
        res = reg.copy()
        for tag, cond in (("base", smp["baseline"]), ("hs", smp["treated"])):
            for strand in ("pos", "neg"):
                f = next(p for p in (R / ds / "03_genome_tracks" / cond / end).glob(f"*.{end}.{strand}.bw") if "allMap" not in p.name)
                bw = pyBigWig.open(str(f.resolve()))
                (v,) = bw_sum(bw, reg["chrom"].to_numpy(), [(reg["start"].to_numpy(), reg["end"].to_numpy())])
                res[f"{tag}_{strand}"] = np.abs(np.nan_to_num(v))
                bw.close()
        common.atomic_write_csv(res, tabdir / f"{ds}.tsv", sep="\t")
        print(ds, len(res), "regions; median reads per strand at baseline", float(res[["base_pos", "base_neg"]].median().median()), flush=True)


if __name__ == "__main__":
    main()
