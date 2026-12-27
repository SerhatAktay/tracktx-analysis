#!/usr/bin/env bash
# TrackTx against PINTS on the same alignments (Supplementary Fig. S10). Run after external_h3k27ac.py and tuning_sweep.py.
#   scripts/9_comparison/run_comparison.sh <pipeline results>
# Needs pints_caller (pip install -r scripts/9_comparison/requirements.txt), bedtools, samtools and curl; TrackTx next to this repository
# or TRACKTX_DETECTOR. Output: results/comparison/results/ (COMPARISON_DIR changes results/comparison).
# Run times are measured separately, on an idle machine: python3 scripts/9_comparison/timing_clean.py --full --full-pints
set -euo pipefail
RES="$(cd "${1:?usage: run_comparison.sh <pipeline results>}" && pwd)"
S="$(cd "$(dirname "$0")" && pwd)"
export COMPARISON_DIR="${COMPARISON_DIR:-$S/../../results/comparison}"
export PYTHONDONTWRITEBYTECODE=1
W="$COMPARISON_DIR"
mkdir -p "$W/evidence" "$W/pints" "$W/work"

# public K562 GRO-cap (GEO GSM1480321) and the hg19 to hg38 chain
fetch() { [ -s "$W/evidence/$(basename "$1")" ] || { curl -fsSL -o "$W/evidence/part" "$1" && mv "$W/evidence/part" "$W/evidence/$(basename "$1")"; }; }
for s in plus minus; do fetch "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM1480nnn/GSM1480321/suppl/GSM1480321_K562_GROcap_wTAP_$s.bigWig"; done
fetch https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz
python3 "$S/cap_evidence.py"

python3 "$S/copy_bams.py" "$RES"
for t in fly_nhs k562_nhs dog_nhs dog_hs mouse_nhs k562_nhs_rep1 k562_nhs_rep2 dog_nhs_rep1 dog_nhs_rep2; do
  python3 "$S/run_pints.py" "$W/bams/$t.bam" "$t" --only default
done
for t in dog_nhs dog_hs k562_nhs; do python3 "$S/run_pints.py" "$W/bams/$t.bam" "$t" --only sensitive; done
[ -e "$W/work/k562_nhs_chr21.bam.bai" ] || { samtools view -b -o "$W/work/k562_nhs_chr21.bam" "$W/bams/k562_nhs.bam" chr21; samtools index "$W/work/k562_nhs_chr21.bam"; }

python3 "$S/run_tracktx_other.py" "$RES"
python3 "$S/compare_callers.py" --results "$RES"
python3 "$S/matched_summary.py"
python3 "$S/null_control.py" --results "$RES"
python3 "$S/replicate_stability.py" --species dog
python3 "$S/replicate_stability.py" --species k562
