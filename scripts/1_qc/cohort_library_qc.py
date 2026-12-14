#!/usr/bin/env python3
"""
cohort_library_qc.py -- Library quality of the eight datasets in one table.

Per dataset, from the TrackTx outputs: number of libraries, sequencing depth (reads entering alignment), genome
alignment rate, spike-in fraction (where a spike-in exists) and its flag, the median distal-to-proximal
run-on ratio of the merged libraries (a read-out of run-on efficiency) and the lowest replicate correlation.
The table covers what the pipeline records. Adapter fraction and duplicate rate are not part of it.

Outputs: tables/cross_species/cohort_library_qc/cohort_library_qc.tsv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common

DATASETS = [("human_K562_GSE89230_2017", "K562 heat shock"), ("human_K562_GSE96869_celastrol", "K562 celastrol"),
            ("dog_DH82_GSE274105", "Dog DH82"), ("mouse_MEF_GSE183243", "Mouse MEF"),
            ("drosophila_S2Rplus_GSE244231", "Drosophila S2R+"), ("arabidopsis_GSE128698", "Arabidopsis"),
            ("maize_GSE114758", "Maize"), ("cassava_GSE114758", "Cassava"), ("rice_PRJNA586887", "Rice")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    conc = pd.read_csv(Path(a.outdir) / "tables/cross_species/replicate_concordance/cohort_concordance_summary.tsv", sep="\t")
    _, outdir = common.script_output_dirs(a.outdir, "cohort_library_qc")
    rows = []
    for ds, label in DATASETS:
        al = common.load_alignment_rates_summary(a.results_dir, ds)
        ro = common.load_runon_efficiency(a.results_dir, ds)
        c = conc[conc["dataset_dir"] == ds]
        sp = al["spike_fraction_pct"].replace(0, np.nan).dropna() if "spike_fraction_pct" in al else pd.Series(dtype=float)
        rows.append({
            "dataset": label,
            "n_libraries": len(al),
            "reads_min_M": round(al["genome_total_reads"].min() / 1e6, 1),
            "reads_median_M": round(al["genome_total_reads"].median() / 1e6, 1),
            "aln_rate_min_pct": round(al["genome_overall_aln_rate_pct"].min(), 1),
            "aln_rate_median_pct": round(al["genome_overall_aln_rate_pct"].median(), 1),
            "spike_fraction_range_pct": f"{sp.min():.2f} to {sp.max():.2f}" if len(sp) else "no spike-in",
            "spike_flags": ",".join(sorted(set(al["spike_flag"].dropna().astype(str)) - {"OK", "nan"})) or ("none" if len(sp) else ""),
            "runon_ratio_median": round(float(ro["median_distal_proximal_ratio"].median()), 2) if ro is not None else np.nan,
            "min_replicate_corr": round(float(c["min_corr"].min()), 3) if len(c) else np.nan,
        })
    t = pd.DataFrame(rows)
    common.atomic_write_csv(t, outdir / "cohort_library_qc.tsv", sep="\t")
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
