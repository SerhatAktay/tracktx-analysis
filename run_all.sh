#!/usr/bin/env bash
# Run every analysis in order. Usage: ./run_all.sh /path/to/tracktx/results [first_step]
# first_step (e.g. 3_pausing/hsp_pausing) skips every step before it, to resume an interrupted run.
# Writes tables (and diagnostic plots) to ./results. Needs samtools, bedtools and liftOver on PATH. Python: see environment.yml.
set -euo pipefail
cd "$(dirname "$0")"

RESULTS=${1:?usage: ./run_all.sh /path/to/tracktx/results}
TRACKTX=$(dirname "$RESULTS")
OUT=${OUT:-$PWD/results}   # OUT: output folder (default ./results)
CONFIG=$PWD/config
DESEQ2=$OUT/tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv
ORTH=$CONFIG/orthologs_1to1.tsv
export TRACKTX_RESULTS="$RESULTS"   # read by scripts that take no --results-dir
RA=(--results-dir "$RESULTS" --manifest-dir "$CONFIG" --outdir "$OUT")
D=(); [ -n "${ONLY:-}" ] && D=(--dataset "$ONLY")

START=${2:-}
step() {
  if [ -n "$START" ]; then [ "$1" = "$START" ] && START= || return 0; fi
  echo "== $1"; python3 "scripts/$1.py" "${@:2}"
}

# 0 cohort. SKIP_COST=1: the cost tables need the FASTQ caches and the Nextflow logs of every attempt; without them keep earlier tables
[ -n "${SKIP_COST:-}" ] || step 0_cohort/pipeline_resources  --results-dir "$RESULTS" --outdir "$OUT"
# CPU cost from the Nextflow logs of every attempt (resumed runs): NEXTFLOW_LOGS='dir1 dir2' (folders with .nextflow.log* files)
[ -n "${NEXTFLOW_LOGS:-}" ] && step 0_cohort/pipeline_resources_from_logs --results-dir "$RESULTS" --logs $NEXTFLOW_LOGS --outdir "$OUT"
[ -n "${NEXTFLOW_LOGS:-}" ] && step 0_cohort/cpu_by_step --results-dir "$RESULTS" --logs $NEXTFLOW_LOGS
step 0_cohort/read_fate --results-dir "$RESULTS"

# 1 + 2: normalization and differential expression (differential_expression feeds almost everything below)
step 2_expression/differential_expression "${RA[@]}" ${D[@]+"${D[@]}"}
step 1_qc/spikein_qc              "${RA[@]}" ${D[@]+"${D[@]}"}
step 1_qc/replicate_concordance   --results-dir "$RESULTS" --outdir "$OUT"
step 2_expression/thermal_vs_chemical --deseq2-table "$DESEQ2" --outdir "$OUT"
step 2_expression/gene_end_normalization "${RA[@]}"
# published >150 kb gene-end window: only datasets with enough long genes
step 2_expression/gene_end_normalization "${RA[@]}" --method long_gene \
  --dataset human_K562_GSE89230_2017 --dataset dog_DH82_GSE274105 \
  --dataset mouse_MEF_GSE183243 --dataset human_K562_GSE96869_celastrol
step 2_expression/spikein_mode_sensitivity "${RA[@]}"
step 2_expression/spikein_specificity      "${RA[@]}"
step 2_expression/global_shift_intervals "${RA[@]}"

# 3 pausing
step 3_pausing/metagene_profile   "${RA[@]}" ${D[@]+"${D[@]}"}
step 3_pausing/hsp_pausing        "${RA[@]}" --deseq2-table "$DESEQ2" ${D[@]+"${D[@]}"}
step 3_pausing/baseline_architecture --manifest-dir "$CONFIG" --outdir "$OUT" ${D[@]+"${D[@]}"}
step 3_pausing/gene_end_readthrough     "${RA[@]}"
step 3_pausing/release_wave             "${RA[@]}"

# 4 enhancers
step 4_enhancers/eclusters_catalog  "${RA[@]}" ${D[@]+"${D[@]}"}
step 4_enhancers/enhancer_de        "${RA[@]}" --catalog-dir "$OUT/tables" ${D[@]+"${D[@]}"}
step 2_expression/response_rule_counts --outdir "$OUT"
# raw reads per strand of every enhancer region: input of the published eCluster read filter
step 4_enhancers/enhancer_strand_counts "${RA[@]}"
step 4_enhancers/ecluster_controls  "${RA[@]}"
# sensitivity variants (one output folder each): read filter, intergenic enhancers, strongest half and quarter of the Drosophila calls
for v in "--min-reads 8" "--min-reads 20" "--intergenic" "--intergenic --min-reads 8" \
         "--quantile 0.5 --dataset drosophila_S2Rplus_GSE244231" "--quantile 0.75 --dataset drosophila_S2Rplus_GSE244231"; do
  [ -n "$START" ] || python3 scripts/4_enhancers/ecluster_controls.py "${RA[@]}" $v
done
# clusters of the main figures: 8 reads per strand; Arabidopsis (shallow GRO-seq) keeps every call
step 4_enhancers/ecluster_figure_data "${RA[@]}" --min-reads 8 --no-filter arabidopsis_GSE128698
step 4_enhancers/eclusters_published --results-dir "$RESULTS" --outdir "$OUT" --apply
step 4_enhancers/enhancer_caller_sensitivity --results-dir "$RESULTS" --outdir "$OUT"
step 4_enhancers/enhancer_depth_matched --results-dir "$RESULTS" --outdir "$OUT"
# needs liftOver and bedtools on PATH; downloads ENCODE H3K27ac peaks, GEO S2 STARR-seq/DHS peaks and UCSC chains once
step 4_enhancers/enhancer_external_validation --results-dir "$RESULTS" --outdir "$OUT"

# 5 cross-species
step 5_cross_species/multimapper_recount --results-dir "$RESULTS" --manifest-dir "$CONFIG" --outdir "$OUT" ${D[@]+"${D[@]}"}
step 5_cross_species/ortholog_scatter    --deseq2-table "$DESEQ2" --manifest-dir "$CONFIG" --outdir "$OUT"
step 5_cross_species/ortholog_conservation --deseq2-table "$DESEQ2" --orthologs "$ORTH" \
  --results-dir "$RESULTS" --manifest-dir "$CONFIG" --outdir "$OUT"
step 5_cross_species/ortholog_permutation_null --outdir "$OUT"
# ID-based orthologs for ortholog_baselines (config/symbol_to_id.tsv, orthologs_ids_pairs.tsv; downloads NCBI + Ensembl 116 files once):
#   python3 scripts/0_cohort/build_ortholog_ids.py --download-dir <folder for the downloads>
# Arabidopsis against the animals. config/orthologs_arabidopsis_1to1.tsv is built once from public PANTHER and UniProt files:
#   python3 scripts/0_cohort/build_arabidopsis_orthologs.py --download-dir <folder> --out config/orthologs_arabidopsis_1to1.tsv
step 5_cross_species/arabidopsis_agreement --results-dir "$RESULTS" --config-dir "$CONFIG" --deseq2-table "$DESEQ2" --outdir "$OUT"
step 5_cross_species/ortholog_baselines --deseq2-table "$DESEQ2" --orthologs "$ORTH" --config-dir "$CONFIG" \
  --results-dir "$RESULTS" --outdir "$OUT"
step 5_cross_species/pol2_region_distribution --results-dir "$RESULTS" --outdir "$OUT"
step 5_cross_species/tsn_motifs          --results-dir "$RESULTS" --tracktx-dir "$TRACKTX" --outdir "$OUT"

# 6 library quality
step 1_qc/cohort_library_qc              --results-dir "$RESULTS" --outdir "$OUT"

# 7 per-gene calls, matrices and the analyses built on them (outputs in results/figure_data)
step 6_profiles/gene_calls
step 6_profiles/matrices
step 6_profiles/matrices --bn      # scaled gene bodies (matbn_*.npz) of the metaprofiles
step 4_enhancers/enhancer_profiles
step 4_enhancers/hse_sensitivity
step 4_enhancers/hse_adjusted
step 4_enhancers/hse_pwm
step 4_enhancers/locus_selection
step 4_enhancers/locus_selection --hsp70
step 4_enhancers/locus_selection --eclusters
step 3_pausing/pause_anchored_null
step 3_pausing/read_length_cap
step 3_pausing/pause_peak_contrast
step 3_pausing/pause_peak_replicates
step 3_pausing/pause_context_control
step 3_pausing/base_by_read_count
step 3_pausing/incorporated_nucleotide
step 3_pausing/pause_base_simulation
step 3_pausing/table1_read_length
# ecluster_boundaries and ecluster_motifs read public inputs named in their docstrings (results/figure_data/ecluster_biology/external/)
step 4_enhancers/ecluster_biology
step 4_enhancers/ecluster_boundaries
step 4_enhancers/ecluster_checks
step 4_enhancers/ecluster_motifs
step 3_pausing/pause_body_ratio
step 4_enhancers/cluster_matched_pairs
step 4_enhancers/enhancer_gene_replicates
step 4_enhancers/runthrough_ratio
step 4_enhancers/runthrough_sensitivity
step 4_enhancers/caller_settings
step 4_enhancers/neighbour_excess
[ -n "${SKIP_COST:-}" ] || step 0_cohort/compute_cost_table

# 8 one tab-separated file per table of the paper (results/tables/supplement)
# robustness_variants.tsv appears once scripts/1_qc/run_robustness.sh has been run
step 7_tables/collect_tables

# Rebuild the ortholog table (needs network): python3 scripts/0_cohort/fetch_orthologs.py --out config/orthologs_1to1.tsv
