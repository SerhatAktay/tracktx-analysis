"""Collect the analysis tables behind the paper into results/tables/supplement/<name>.tsv (one tab-separated file per table, descriptive names; numbering and layout are the manuscript's business).
Reads results/ and results/figure_data. Run after run_all.sh and the first figure_set scripts. Usage: python3 figure_set/scripts/collect_tables.py"""
from pathlib import Path

import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables" / "cross_species"
O = ROOT / "results" / "tables" / "supplement"
O.mkdir(parents=True, exist_ok=True)

M = {
    "S1_library_qc": "cohort_library_qc/cohort_library_qc.tsv",
    "S2_replicate_concordance": "replicate_concordance/cohort_concordance_summary.tsv",
    "S7_pausing_and_divergence": "baseline_architecture/baseline_architecture_summary.tsv",
    "S8_region_shares": "pol2_region_distribution/region_shares.tsv",
    "S13_release_wave": "release_wave/wave_summary.tsv",
    "S14_HSF_interaction": "differential_expression/differential_expression_interaction.tsv",
    "S16_ortholog_correlations": "ortholog_conservation/ortholog_pairwise_correlation.tsv",
    "S82_celastrol_time_course_chaperones": "multimapper_recount/recount_group_induction.tsv",
    "S17_chaperone_induction": "ortholog_scatter/ortholog_induction_summary.tsv",
    "S18_heat_shock_vs_celastrol": "thermal_vs_chemical/thermal_vs_celastrol_joined.tsv",
    "S24_ecluster_controls": "ecluster_controls/summary.tsv",
    "S80_ecluster_controls_intergenic": "ecluster_controls_intergenic/summary.tsv",
    "S83_readthrough_summary": "gene_end_readthrough/readthrough_summary.tsv",
    "S29_genes_called_by_normalization": "gene_end_normalization/gene_end_vs_spikein.tsv",
    "S31_spikein_mode_comparison": "spikein_mode_sensitivity/mode_comparison.tsv",
    "S32_spikein_per_condition": "spikein_qc/spikein_qc_per_group.tsv",
    "S30_global_shift_intervals": "global_shift_intervals/global_shift_intervals.tsv",
    "S23_hse_definition_sensitivity": "../../figure_data/hse_sensitivity.tsv",
    "S41_hse_adjusted_matched": "../../figure_data/hse_adjusted.tsv",
    "S44_ortholog_permutation_null": "ortholog_permutation_null/ortholog_permutation_null.tsv",
    "S45_hse_position_weight_matrix": "../../figure_data/hse_pwm.tsv",
    "S55_pause_anchored_summary": "../../figure_data/pause_anchored_summary.tsv",
    "S56_pause_anchored_windows": "../../figure_data/pause_anchored_windows.tsv",
    "S57_read_length_cap": "../../figure_data/read_length_cap.tsv",
    "S58_pause_context_control": "../../figure_data/pause_context_control.tsv",
    "S59_pause_peak_contrast": "../../figure_data/pause_peak_contrast.tsv",
    "S60_pause_peak_replicates": "../../figure_data/pause_peak_replicates.tsv",
    "S61_ortholog_id_join": "ortholog_baselines/id_join.tsv",
    "S62_ortholog_common_gene_set": "ortholog_baselines/common_gene_set.tsv",
    "S64_celastrol_ceiling": "ortholog_baselines/celastrol_ceiling.tsv",
    "S66_dog_threshold_grid": "enhancer_caller_sensitivity/dog_threshold_grid.tsv",
    "S67_dog_recall_by_signal": "enhancer_caller_sensitivity/dog_recall_by_signal.tsv",
    "S68_common_parameters": "enhancer_caller_sensitivity/common_parameters.tsv",
    "S69_depth_matched_calls": "enhancer_depth_matched/depth_matched_calls.tsv",
    "S70_depth_matched_dog_recall": "enhancer_depth_matched/depth_matched_dog_recall.tsv",
    "S71_external_validation": "enhancer_external_validation/external_validation.tsv",
    "S72_external_recall_by_strength": "enhancer_external_validation/external_recall_by_strength.tsv",
    "S73_response_rule_counts": "response_rule_counts/response_rule_counts.tsv",
    "S74_enhancer_response_by_normalization": "response_rule_counts/enhancer_response_by_normalization.tsv",
    "S75_base_by_read_count": "../../figure_data/base_by_read_count.tsv",
    "S76_incorporated_nucleotide": "../../figure_data/incorporated_nucleotide.tsv",
    "S78_robustness_variants": "../robustness/variants_all.tsv",
    "S77_pause_base_simulation": "../../figure_data/pause_base_simulation.tsv",
}

DEFINITIONS = {"vihervaara": "animal definition", "vera": "plant definition", "fixed100_top50": "fixed 100 nt, top 50 nt"}

import re, yaml
PAR = ROOT / "config" / "tracktx_runs" / "params"
PARAM_FILES = {"Human K562, heat shock": "human_K562_vihervaara2017", "Human K562, celastrol (hs1)": "human_K562_dukler2017",
               "Human K562, celastrol (hg19 control)": "human_K562_dukler2017_hg19", "Dog DH82": "dog_DH82_himanen2025", "Mouse MEF (combined)": "mouse_MEF_himanen2022", "Mouse MEF batch 1": "mouse_MEF_himanen2022_batch1",
               "Mouse MEF batch 2": "mouse_MEF_himanen2022_batch2", "Drosophila S2R+": "drosophila_S2Rplus_prajapati2024",
               "Arabidopsis leaves": "arabidopsis_leaf_liu2021", "Maize": "maize_B73shoot_vera2021", "Cassava": "cassava_Nase3_vera2021",
               "Rice": "rice_Azucena_goliasse2025"}


def param_table():
    """One row per dataset: the processing parameters of the parameter file that was run (tracktx_runs/params)."""
    rows = []
    for label, f in PARAM_FILES.items():
        y = yaml.safe_load((PAR / f"{f}.yaml").read_text())
        a, u, n, adv = y.get("adapter_trimming") or {}, y.get("umi") or {}, y.get("norm") or {}, y.get("advanced") or {}
        rows.append({"dataset": label, "parameter_file": f"{f}.yaml", "paired_end": y.get("paired_end"), "reference_genome": y.get("reference_genome"),
                     "spikein_genome": y.get("spikein_genome") or "none", "annotation": ("Ensembl Plants release 60 (custom GTF)" if y.get("gtf_url") else "GENCODE v19" if y.get("annotation_source") == "gencode" else "NCBI RefSeq"),
                     "adapter_preset": a.get("preset"), "adapter1": a.get("adapter1"), "adapter2": a.get("adapter2") or "", "min_read_length": a.get("minlen"),
                     "umi": (f"{u.get('length')} nt on {u.get('read')}" if u.get("enabled") else "none"),
                     "gene_end_method": n.get("gene_end_method"), "gene_end_min_gene_len": n.get("gene_end_min_gene_len"),
                     "replicate_concordance_min": (y.get("replicates") or {}).get("concordance_min"),
                     "divergent_threshold": adv.get("divergent_threshold"), "divergent_sum_threshold": adv.get("divergent_sum_thr"),
                     "divergent_merge_gap": adv.get("divergent_merge_gap"), "divergent_pairing_window": adv.get("divergent_nt_window"),
                     "divergent_peak_gap": adv.get("divergent_bin_gap"), "divergent_background_window": adv.get("divergent_bg_window"),
                     "divergent_target_peaks": adv.get("divergent_target_peaks"), "tracktx_commit": "e185b1c (released as v1.5.0)"})
    return pd.DataFrame(rows)


def cluster_density_controls():
    """Enhancer clusters with the random-placement control and the sensitivity analyses of the dense Drosophila call set (strongest half and quarter of the calls; intergenic enhancers)."""
    base = T / "ecluster_controls"
    sets = [("all enhancers", "ecluster_controls"), ("published read filter, 8 reads per strand", "ecluster_controls_r8"), ("read filter, 20 reads per strand", "ecluster_controls_r20"),
            ("strongest half of the calls", "ecluster_controls_q50"),
            ("intergenic enhancers", "ecluster_controls_intergenic"), ("intergenic, read filter 8", "ecluster_controls_intergenic_r8")]
    out = []
    for lab, d in sets:
        f = T / d / "summary.tsv"
        if f.exists():
            out.append(pd.read_csv(f, sep="\t").assign(enhancer_set=lab))
    return pd.concat(out, ignore_index=True)


def cluster_tables(d):
    """The enhancer-cluster tables of 42-45 and 47 (folder d = data/ecluster_biology) under their supplement names."""
    r = lambda n: pd.read_csv(d / f"{n}.tsv", sep="\t")
    out = {new: r(old) for new, old in (("matched_pairs", "matched_pairs"), ("enhancer_gene_clustered_test", "gene_coupling_clustered"), ("enhancer_gene_coresponse", "enhancer_gene"),
                                        ("enhancer_motifs", "motif_stats"), ("ecluster_local_null", "local_null"), ("stitched_pair_coresponse", "stitched_pairs"),
                                        ("dog_controls_as_published", "dog_controls_as_published"), ("enhancer_gene_different_libraries", "enhancer_gene_replicates"),
                                        ("runthrough_flagged", "runthrough_flagged"), ("runthrough_clusters", "runthrough_clusters"), ("runthrough_correlations", "runthrough_pairs"),
                                        ("runthrough_membership", "runthrough_membership"), ("runthrough_profiles", "runthrough_profiles"),
                                        ("neighbour_excess", "neighbour_excess"), ("caller_settings", "caller_settings"), ("caller_settings_correlations", "caller_settings_pairs"))}
    far = r("far_pairs").assign(group="all", filter="all", measure="same libraries")
    pairs = r("pair_coresponse")
    out["enhancer_pair_coresponse"] = pd.concat([pairs, far[pairs.columns]], ignore_index=True)
    st, top = r("stitched_summary"), r("top_regions_test")
    out["stitched_regions"] = st.merge(top[["species", "median_top", "median_other", "frac_top_down", "frac_other_down", "p"]], on="species", how="left")
    out["enhancer_boundaries"] = pd.concat([r("boundary"), r("ctcf_boundary").assign(boundary="CTCF peak")], ignore_index=True)[
        ["species", "boundary", "lo_kb", "hi_kb", "group", "n", "r", "r_lo", "r_hi", "ctcf_between", "gene_start_between", "median_distance"]]
    return out


EXTRA = {"S50_tracktx_parameters": param_table, "S81_ecluster_density_controls": cluster_density_controls}

if True:
    for k, v in M.items():
        if not (T / v).exists():   # optional outputs (second cell line) appear when their run has finished
            print("skip (not found)", k)
            continue
        d = pd.read_csv(T / v, sep="\t", low_memory=False)
        if k.endswith("_caller_independent_truth"):   # end point of every call set on the PRO-cap and CAGE truth sets
            d = d[d["truth"].str.contains("PRO-cap|CAGE") & d["chrom_set"].isin(["even", "all"])].sort_values("n_calls")
            d = d.groupby(["truth", "chrom_set", "caller"], as_index=False).tail(1).sort_values(["truth", "chrom_set", "caller"])
        if k.endswith("_celastrol_time_course_chaperones"):   # the celastrol series of the multimapper-aware recount
            d = d[d["dataset"] == "human_K562_GSE96869_celastrol"]
        if k.endswith("_HSF_interaction"):
            d = d[(d.padj < 0.05) & d.test_arm.isin(["HSF1KO", "HSF2KO"])].sort_values("padj")     # mouse genotype-by-treatment interaction
        if k.endswith("_pausing_and_divergence"):
            d["definition"] = d["definition"].replace(DEFINITIONS)
        if k.endswith("_spikein_per_condition"):  # unique-read spike fraction next to the all-alignment fraction
            u = pd.read_csv(T / "spikein_specificity/spike_spread_per_condition.tsv", sep="\t")[["dataset", "condition", "timepoint", "mean_frac_unique", "mean_multi_share"]]
            d = d.merge(u.rename(columns={"mean_frac_unique": "mean_spike_fraction_unique_reads", "mean_multi_share": "multimapped_share_of_spike_alignments"}), how="left", on=["dataset", "condition", "timepoint"])
        d.to_csv(O / f"{re.sub(r'^S[0-9]+_', '', k)}.tsv", sep="\t", index=False)
        print(k, d.shape)
    for k, d in cluster_tables(ROOT / "results" / "figure_data" / "ecluster_biology").items():
        d.to_csv(O / f"{k}.tsv", sep="\t", index=False)
        print(k, d.shape)
    for k, fn in EXTRA.items():
        d = fn()
        d.to_csv(O / f"{re.sub(r'^S[0-9]+_', '', k)}.tsv", sep="\t", index=False)
        print(k, d.shape)
