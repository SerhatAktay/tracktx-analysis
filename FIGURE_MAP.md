# Figure map: which analysis lies behind each figure

Numbers are those of the paper. Names in the last column are `folder/script` under `scripts/`. This is a guide at figure level, not a checked dependency list.

| Figure | Content | Analysis behind it |
|---|---|---|
| 1 | TrackTx and the datasets | `0_cohort/pipeline_resources`, `1_qc/cohort_library_qc` |
| 2 | Heat shock genes | `4_enhancers/locus_selection`, `hse_sensitivity`, `5_cross_species/multimapper_recount`, `2_expression/differential_expression` |
| 3 | Pol II at the pause and along genes | `6_profiles/matrices`, `3_pausing/pause_body_ratio`, `5_cross_species/pol2_region_distribution` |
| 4 | Enhancers | `4_enhancers/enhancer_profiles`, `enhancer_external_validation`, `8_extensions/enhancer_heldout_profiles` |
| 5 | Enhancer neighbours and co-response | `4_enhancers/neighbour_excess`, `enhancer_gene_replicates`, `cluster_matched_pairs`, `8_extensions` |
| 6 | What recurs and what differs | `5_cross_species`, `8_extensions` |
| S1 | Library quality, duplicates, signal by region | `1_qc`, `5_cross_species/pol2_region_distribution` |
| S2 | Baseline architecture | `6_profiles`, `5_cross_species/tsn_motifs`, `3_pausing/baseline_architecture` |
| S3 | Pause distance and base composition | `3_pausing/read_length_cap`, `pause_anchored_null`, `pause_base_simulation`, `base_by_read_count`, `pause_context_control`, `incorporated_nucleotide` |
| S4 | Response rules, heat shock element definitions | `2_expression/response_rule_counts`, `4_enhancers/hse_sensitivity`, `hse_pwm` |
| S5 | Normalization and spike-in | `2_expression`, `1_qc/spikein_qc` |
| S6 | Robustness of the pause shift | `3_pausing/pause_body_ratio`, `8_extensions` |
| S7 | Celastrol series, HSF knockouts | `2_expression`, `8_extensions/hsf1_tests` |
| S8 | Enhancer calling and recall | `4_enhancers/enhancer_caller_sensitivity`, `enhancer_depth_matched` |
| S9 | Enhancer clusters | `4_enhancers/ecluster_*`, `runthrough_*` |
| S10 | Example enhancer clusters | `4_enhancers/locus_selection`, `ecluster_figure_data` |
| S11 | Ortholog join | `5_cross_species/ortholog_baselines` |
