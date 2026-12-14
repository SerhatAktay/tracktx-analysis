#!/usr/bin/env bash
# Robustness of the pause peak and pausing index to PCR duplicates and multimapping reads. See the README.
# Usage: TRACKTX_RESULTS=/path/to/results scripts/1_qc/run_robustness.sh [DATASET TRACK BAM_RELATIVE_TO_DATASET PE(0|1)]...
#   no arguments: the default set below. Optional: CHROMS="chr1 chr2" restricts the no-dedup tracks to those chromosomes (quick test),
#   PE_MATE_FLAG=128 (default; samtools flag of the signal mate, as params.align.pe_signal_mate=read2 in the pipeline).
# A no-dedup track is built only where the dataset was UMI-deduplicated (dedup_stats.txt with reads_removed > 0); otherwise only dedup_main
# against allmap is compared (that is the multimapper question). Needs samtools, bedtools, bedGraphToBigWig, pyBigWig.
# The bigWigs are copied to a local scratch folder first (STAGE_DIR, default $TMPDIR or /tmp): random reads on a slow external disk take hours.
set -euo pipefail
cd "$(dirname "$0")/../.."
R=${TRACKTX_RESULTS:?set TRACKTX_RESULTS to the TrackTx results folder}
OUT=results/tables/robustness; mkdir -p "$OUT" results/robustness_work
FLAG=${PE_MATE_FLAG:-128}
if [ $# -ge 4 ]; then SETS=("$@"); else SETS=(
  cassava_GSE114758 Mesculenta_Nase3_PRO_baseline_rep1_r1 02_alignments/Mesculenta_Nase3_PRO_baseline_rep1_r1/Mesculenta_Nase3_PRO_baseline_rep1_r1.bam 0
  drosophila_S2Rplus_GSE244231 no_heat_shock_0_merged 02_alignments/_merged/no_heat_shock_0_merged.bam 1
  human_K562_GSE89230_2017 no_heat_shock_0_merged 02_alignments/_merged/no_heat_shock_0_merged.bam 0
  dog_DH82_GSE274105 no_heat_shock_0_merged 02_alignments/_merged/no_heat_shock_0_merged.bam 1
  mouse_MEF_GSE183243 WT_control_0_merged 02_alignments/_merged/WT_control_0_merged.bam 1
); fi

nodedup_tracks() {  # DATASET TRACK BAM PE -> results/robustness_work/DATASET/TRACK.nodedup.3p.{pos,neg}.bw
  local ds=$1 tr=$2 bam=$3 pe=$4 w=results/robustness_work/$1; mkdir -p "$w"
  [ -s "$w/$tr.nodedup.3p.neg.bw" ] && [ "$w/$tr.nodedup.3p.neg.bw" -nt "$bam" ] && { echo "   no-dedup tracks exist, skipping"; return; }
  samtools view -H "$bam" | awk '$1=="@SQ"{split($2,a,":");split($3,b,":");print a[2]"\t"b[2]}' > "$w/$tr.sizes"
  local src=$w/$tr.in.bam
  local f=(); [ "$pe" = 1 ] && f=(-f "$FLAG")   # the signal mate only in paired-end data, as the pipeline does
  samtools view -b ${f[@]+"${f[@]}"} -o "$src" "$bam" ${CHROMS:-}
  for s in pos neg; do
    local sg="+" sc=""; [ $s = neg ] && { sg="-"; sc="-scale -1"; }
    bedtools genomecov -ibam "$src" -3 -strand $sg -bg $sc | LC_ALL=C sort -k1,1 -k2,2n > "$w/$tr.nodedup.3p.$s.bedgraph"   # same call as module 06
    bedGraphToBigWig "$w/$tr.nodedup.3p.$s.bedgraph" "$w/$tr.sizes" "$w/$tr.nodedup.3p.$s.bw"
    rm -f "$w/$tr.nodedup.3p.$s.bedgraph"
  done
  rm -f "$src"
}

i=0
while [ $i -lt ${#SETS[@]} ]; do
  ds=${SETS[$i]}; tr=${SETS[$((i+1))]}; bam=$R/$ds/${SETS[$((i+2))]}; pe=${SETS[$((i+3))]}; i=$((i+4))
  echo "== $ds / $tr"
  st=$R/$ds/03_genome_tracks/$tr/$tr.dedup_stats.txt
  rem=$( [ -s "$st" ] && sed -n 's/^reads_removed=//p' "$st" || echo 0 ); rem=${rem:-0}
  if [ "$rem" -gt 0 ]; then echo "   UMI dedup removed $rem reads: building no-dedup tracks"; nodedup_tracks "$ds" "$tr" "$bam" "$pe"; else echo "   no UMI dedup in this dataset: main against allMap only"; fi
  python3 scripts/1_qc/robustness_variants.py --results-dir "$R" --dataset "$ds" --track "$tr" --variants-dir results/robustness_work --outdir "$OUT" --stage-dir "${STAGE_DIR:-${TMPDIR:-/tmp}/tracktx_robustness_stage}"
done
python3 - <<'E'
import glob, pandas as pd
d = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob("results/tables/robustness/variants_*__*.tsv"))])
d.to_csv("results/tables/robustness/variants_all.tsv", sep="\t", index=False)
print("\nwrote results/tables/robustness/variants_all.tsv"); print(d.drop(columns=["window_signal"]).to_string(index=False))
E
