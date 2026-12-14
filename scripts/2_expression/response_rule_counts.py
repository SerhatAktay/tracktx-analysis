#!/usr/bin/env python3
"""response_rule_counts.py -- how many genes (and enhancers) respond, under which rule. One table, so that no count is quoted without its rule.

Three rules, applied to every contrast of differential_expression_all_contrasts.tsv:
  nominal      p < 0.05 and fold change > 1.25 (induced) or < 0.8 (repressed): the class rule of Himanen et al. 2025, used for the figures and classes
  adjusted     adjusted P < 0.05 (DESeq2 Benjamini-Hochberg), direction by the sign of the log2 fold change
  adjusted_fc  adjusted P < 0.05 and fold change > 1.25 or < 0.8
With n = 2 replicates only the adjusted rules control false positives; the nominal rule is a descriptive class definition.

The second table summarises the enhancer response (enhancer_de.py, adjusted P < 0.05 on the union regions, both normalizations
where a spike-in exists): significant up and down, and the median log2 fold change.

Inputs: --outdir (tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv,
enhancer_de/enhancer_de_replicate_summary.tsv)
Outputs: tables/cross_species/response_rule_counts/{response_rule_counts,enhancer_response_by_normalization}.tsv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common

UP, DOWN = np.log2(1.25), np.log2(0.8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    _, out = common.script_output_dirs(a.outdir, "response_rule_counts")
    tab = Path(a.outdir) / "tables" / "cross_species"
    de = pd.read_csv(tab / "differential_expression" / "differential_expression_all_contrasts.tsv", sep="\t", low_memory=False)
    de["arm_label"] = de["arm_label"].fillna("")
    rows = []
    for (ds, arm, tp), x in de.groupby(["dataset", "arm_label", "treated_timepoint_min"]):
        cls = common.response_class(x["pvalue"], x["log2FoldChange"])
        sig = x["padj"] < 0.05
        lfc = x["log2FoldChange"]
        rows.append(dict(dataset=ds, arm=arm, timepoint_min=tp, normalization=x["normalization"].iloc[0], n_tested=int(x["pvalue"].notna().sum()),
                         nominal_induced=int((cls == "induced").sum()), nominal_repressed=int((cls == "repressed").sum()),
                         adjusted_induced=int((sig & (lfc > 0)).sum()), adjusted_repressed=int((sig & (lfc < 0)).sum()),
                         adjusted_fc_induced=int((sig & (lfc > UP)).sum()), adjusted_fc_repressed=int((sig & (lfc < DOWN)).sum())))
    t = pd.DataFrame(rows)
    common.atomic_write_csv(t, out / "response_rule_counts.tsv", sep="\t")
    print(t.to_string(index=False))

    e = pd.read_csv(tab / "enhancer_de" / "enhancer_de_replicate_summary.tsv", sep="\t")
    e = e[e["rule"] == "all"][["dataset", "organism", "treated_timepoint_min", "normalization", "n_tested", "n_sig_up", "n_sig_down", "median_log2fc",
                                "depth_ratio_treated_over_baseline"]]
    common.atomic_write_csv(e, out / "enhancer_response_by_normalization.tsv", sep="\t")
    print(e.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
