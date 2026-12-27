#!/usr/bin/env python3
"""Copy the alignments of the pipeline runs into the comparison folder and index them (PINTS needs a .bai).
usage: copy_bams.py <pipeline results>"""
import os, shutil, sys
from pathlib import Path
import pysam

assert len(sys.argv) == 2, __doc__
R = Path(sys.argv[1])
OUT = Path(os.environ.get("COMPARISON_DIR", Path(__file__).resolve().parents[2] / "results/comparison")) / "bams"
K = "human_K562_GSE89230_2017/02_alignments/"; D = "dog_DH82_GSE274105/02_alignments/"
jobs = {"k562_nhs": K + "_merged/no_heat_shock_0_merged.bam", "dog_nhs": D + "_merged/no_heat_shock_0_merged.bam",
        "dog_hs": D + "_merged/heat_shock_30_merged.bam", "k562_hs": K + "_merged/heat_shock_30_merged.bam",
        "mouse_nhs": "mouse_MEF_GSE183243/02_alignments/_merged/WT_control_0_merged.bam",
        "fly_nhs": "drosophila_S2Rplus_GSE244231/02_alignments/_merged/no_heat_shock_0_merged.bam"}
for r in (1, 2):
    jobs[f"k562_nhs_rep{r}"] = K + f"K562_2017_PRO_NHS_rep{r}_r{r}/K562_2017_PRO_NHS_rep{r}_r{r}.bam"
    jobs[f"dog_nhs_rep{r}"] = D + f"DH82_PRO_NHS_rep{r}_r{r}/DH82_PRO_NHS_rep{r}_r{r}.bam"
OUT.mkdir(parents=True, exist_ok=True)
for k, rel in jobs.items():
    dst = OUT / f"{k}.bam"
    if not Path(f"{dst}.bai").exists():
        shutil.copyfile(R / rel, dst); pysam.index(str(dst)); print("done", k, flush=True)
