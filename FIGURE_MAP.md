# Figure map: which analysis lies behind each figure

Numbers are those of the paper. Names in the last column are `folder/script` under `scripts/`. This is a guide at figure level, not a checked dependency list.

| Figure | Content | Analysis behind it |
|---|---|---|
| 1 | TrackTx and what one run gives | `0_cohort`, `4_enhancers/locus_selection` |
| 2 | Library designs, quality and run time | `0_cohort/pipeline_resources`, `0_cohort/read_fate`, `0_cohort/cpu_by_step`, `1_qc` |
| 3 | Single-nucleotide tracks | `6_profiles`, `3_pausing`, `5_cross_species/tsn_motifs` |
| 4 | Known heat shock response | `2_expression`, `3_pausing/pause_body_ratio`, `8_extensions/hsf1_tests` |
| 5 | Detector settings | `4_enhancers/tuning_sweep`, `caller_settings` |
| 6 | Enhancer calls and independent evidence | `4_enhancers/enhancer_profiles`, `external_h3k27ac`, `eclusters_published`, `8_extensions` |
| 7 | Neighbouring enhancers | `4_enhancers/neighbour_excess`, `cluster_matched_pairs`, `ecluster_*`, `8_extensions/enhancer_heldout_profiles` |
| S1 | Library quality and duplicates | `1_qc` |
| S2 | Pause distance and base composition | `3_pausing` |
| S3 | Normalization and spike-in | `2_expression`, `1_qc/spikein_qc` |
| S4 | Response rules and heat shock elements | `2_expression/response_rule_counts`, `4_enhancers/hse_*` |
| S5 | Pol II along genes | `6_profiles`, `3_pausing` |
| S6 | Robustness of the pause shift | `3_pausing/pause_body_ratio`, `8_extensions` |
| S7 | Celastrol series and HSF knockouts | `2_expression`, `8_extensions/hsf1_tests` |
| S8 | Effect of each detector setting | `4_enhancers/tuning_sweep` |
| S9 | What the enhancer calls miss | `4_enhancers/external_h3k27ac`, `enhancer_depth_matched` |
| S10 | Comparison with PINTS | `9_comparison` |
