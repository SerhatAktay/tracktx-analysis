#!/usr/bin/env python3
"""
table1_read_length.py -- aligned read length (mean, maximum) of every dataset for Table 1.

One baseline library per dataset (the merged baseline BAM of the cohort, or the first library for maize and cassava), primary alignments only (samtools -F 260), a 2% random subsample of reads
across the whole genome (samtools -s 42.02), the signal mate only for paired-end libraries (mate 2). Aligned length is the number of read bases in M, I, = and X CIGAR operations.
Inputs : TRACKTX_RESULTS/<dataset>/02_alignments  
Outputs: data/table1_read_length.tsv
"""
import glob, os, re, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(os.environ["TRACKTX_RESULTS"])
OUT = Path(__file__).resolve().parents[2] / "results" / "figure_data" / "table1_read_length.tsv"
D = {"K562 heat shock": "human_K562_GSE89230_2017", "K562 celastrol": "human_K562_GSE96869_celastrol", "Dog DH82": "dog_DH82_GSE274105", "Mouse MEF": "mouse_MEF_GSE183243",
     "Drosophila S2R+": "drosophila_S2Rplus_GSE244231", "Arabidopsis": "arabidopsis_GSE128698", "Maize": "maize_GSE114758", "Cassava": "cassava_GSE114758", "Rice": "rice_PRJNA586887"}
CIG = re.compile(r"(\d+)([MI=X])")
rows = []
for lab, ds in D.items():
    cand = sorted(glob.glob(str(RES / ds / "02_alignments/_merged/*_merged.bam"))) or sorted(glob.glob(str(RES / ds / "02_alignments/*/*_r1.bam")))
    bam = [x for x in cand if any(k in x for k in ("no_heat_shock_0", "baseline_0", "WT_control_0", "no_treatment_0", "rep1_r1"))][0]
    p = subprocess.Popen(["samtools", "view", "-F", "260", "-s", "42.02", bam], stdout=subprocess.PIPE, text=True)
    L = []
    for line in p.stdout:
        f = line.split("\t", 9); fl = int(f[1])
        if fl & 1 and not fl & 128:
            continue
        L.append(sum(int(n) for n, _ in CIG.findall(f[5])))
    L = np.array(L)
    rows.append(dict(dataset=lab, bam=os.path.basename(bam), n_reads=len(L), mean_aligned_nt=round(float(L.mean()), 1), max_aligned_nt=int(L.max())))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT, sep="\t", index=False)
