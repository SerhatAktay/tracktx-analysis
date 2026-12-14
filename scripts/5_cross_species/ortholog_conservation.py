#!/usr/bin/env python3
"""
ortholog_conservation.py -- Genome-wide conservation of the heat-shock
response across species, over 1:1 orthologs.

Purpose
-------
Genome-wide conservation of the heat-shock response: for every pair of cross-species contrasts, all genes with a 1:1 ortholog tested in
both are taken and the agreement of the response ranks is measured (ortholog_scatter.py covers the curated chaperone genes).

  * Induction conservation: Spearman rho between per-gene log2FC (shrunk
    LFC when differential_expression.py provided it, else MLE), over shared 1:1 orthologs.
  * Pausing conservation: same, on the per-gene change in pausing index
    (log2 PI ratio, from the pausing_delta tables of hsp_pausing.py), when available.

Every contrast (dataset x treated timepoint) is its own row/column; no
"latest timepoint" is chosen. WITHIN-species pairs (e.g. two human K562
datasets) are computed too and shown, because they set the ceiling: a
cross-species rho of 0.35 means something different when the same species'
two independent experiments agree at 0.4 than at 0.8.

Expression stratification: induction and pausing changes both track baseline expression, so a pooled rho can reflect nothing but "highly
expressed genes change more in both species". For every pair the shared orthologs are split into --n-expr-bins bins by the mean of their
within-contrast baseMean percentile, and rho is reported inside each bin next to the pooled rho. A real shared response keeps its rho inside
bins; an expression artefact collapses toward 0.

Reliability correction (split-half): with n = 2 replicates the noise in each contrast differs a lot between datasets, and a noisy contrast
cannot correlate highly with anything. Each contrast is split by replicate: pseudo-contrast 1 = treated rep 1 against baseline rep 1,
pseudo-contrast 2 = rep 2 against rep 2 (log2((t+0.5)/(b+0.5)) on the per-replicate body counts of the genes tested by differential_expression.py;
a constant library-size shift does not change a rank correlation, so no normalisation is applied). Their Spearman rho over the shared orthologs
is the split-half reliability r, and the reliability of the full two-replicate contrast is the Spearman-Brown value 2r / (1 + r), 0 when r <= 0.
The disattenuated rho is rho / sqrt(rel_a * rel_b), capped at 1 and left empty when either reliability is below 0.05. It answers "how well would
these two responses agree if both were measured without noise". Needs --results-dir and at least 2 replicates per side (plant and
single-replicate datasets get no reliability). Induction only: the pausing tables have no replicate counts.

Second yardstick: the within-human ceiling comes from two heat-shock
datasets that differ in spike-in and depth, so a chemical stressor in the same
cell line is added as a reference that is NOT a species: the manifest's
chemical, include_in_cross_species datasets (celastrol, K562) at --chem-timepoint
(default 40 min) are paired with every thermal contrast. Every cross-species
pair is then reported against both yardsticks in
ortholog_yardstick_summary.tsv: rho over the median within-human heat ceiling,
and rho over the median human-heat-vs-celastrol rho ("cross-stressor"). A
cross-species rho close to the cross-stressor rho reads as "conservation across
species is about as strong as the agreement between two stressors in one cell
line". Chemical contrasts never enter the heatmaps.

Caveats (also stored with the results):
  * rho uses ALL shared orthologs including unresponsive genes; it measures
    agreement of the whole response ranking, dominated by the many
    moderately-changed genes, not just the strongly induced ones.
  * CI = gene bootstrap (genes resampled); replicate uncertainty in each
    contrast is NOT propagated.
  * Different heat-shock kinetics/temperature per species: pairs are shown
    for every timepoint so kinetic mismatch is visible.
  * Ortholog symbols must match each dataset's gene_name column; the
    per-contrast `coverage` table reports what fraction was actually found.
    Low coverage = symbol mismatch, not biology.
  * Arabidopsis is out of scope for 1:1 symbol orthologs (see
    fetch_orthologs.py).

Inputs
------
--deseq2-table   differential_expression_all_contrasts.tsv
--orthologs      TSV with one column per organism key (human, dog, mouse,
                 drosophila), gene symbols, one row per 1:1 ortholog group
                 (fetch_orthologs.py builds it).
--pausing-root   tables/ root holding <dataset>/hsp_pausing/
                 pausing_delta_*.tsv (default: <outdir>/tables); optional.
--results-dir    TrackTx results root, for the split-half reliability (optional).
--manifest-dir   folder with datasets_manifest.tsv (default: this script's folder);
                 picks the chemical yardstick datasets.
--chem-timepoint (default 40) the celastrol timepoint used as the cross-stressor yardstick.
--min-genes (default 200), --n-boot (default 500), --outdir.
--n-expr-bins (default 4; 0 turns stratification off), --min-genes-bin
                 (default 100; a pair is stratified only if it has at least
                 n_bins * min_genes_bin shared orthologs).

Outputs
-------
tables/cross_species/ortholog_conservation/ortholog_yardstick_summary.tsv
tables/cross_species/ortholog_conservation/ortholog_chemical_pairs.tsv
tables/cross_species/ortholog_conservation/ortholog_contrast_reliability.tsv
tables/cross_species/ortholog_conservation/ortholog_pairwise_correlation_by_expression.tsv
tables/cross_species/ortholog_conservation/ortholog_pairwise_correlation.tsv
tables/cross_species/ortholog_conservation/ortholog_contrast_coverage.tsv
tables/cross_species/ortholog_conservation/ortholog_lfc_matrix.tsv
figures/cross_species/ortholog_conservation/ortholog_conservation_heatmap.png
"""

import argparse
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from common import CROSS_SPECIES_COHORT
from style import apply_style, organism_label, savefig, wrap_title


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_ci(x, y, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    rho = spearman(x, y)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        boots.append(spearman(x[i], y[i]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return rho, float(lo), float(hi)


def contrast_series(sub, symbol_to_group, value_col):
    """Series indexed by ortholog-group id: one value per group, only genes
    with a unique symbol in this contrast."""
    s = sub.dropna(subset=[value_col]).drop_duplicates("gene_name", keep=False).set_index("gene_name")[value_col]
    s = s[s.index.isin(symbol_to_group.index)]
    s.index = symbol_to_group.loc[s.index].to_numpy()
    return s[~s.index.duplicated(keep=False)]


def split_half_halves(counts_df, baseline, treated, tp, tested_genes):
    """The two replicate-split pseudo-contrasts of one contrast, as a frame with
    gene_name, h1, h2 (None when a side has fewer than 2 replicates)."""
    sub = counts_df[(counts_df["condition"] == baseline) |
                    ((counts_df["condition"] == treated) & (counts_df["timepoint"] == tp))]
    sub = sub.assign(grp=np.where(sub["condition"] == baseline, "b", "t"))
    piv = sub.pivot_table(index="gene_id", columns=["grp", "replicate"], values="body_count", aggfunc="sum", fill_value=0)
    if "b" not in piv.columns.get_level_values(0) or "t" not in piv.columns.get_level_values(0):
        return None
    rb, rt = sorted(piv["b"].columns)[:2], sorted(piv["t"].columns)[:2]
    if len(rb) < 2 or len(rt) < 2:
        return None
    h = [np.log2((piv[("t", rt[i])] + 0.5) / (piv[("b", rb[i])] + 0.5)) for i in (0, 1)]
    names = sub.drop_duplicates("gene_id").set_index("gene_id")["gene_name"]
    out = pd.DataFrame({"gene_name": names.reindex(piv.index), "h1": h[0], "h2": h[1]})
    return out[out["gene_name"].isin(tested_genes)]


def reliability(h1, h2):
    """Reliability of the full two-replicate contrast: Spearman-Brown of the split-half rho."""
    r = spearman(np.asarray(h1), np.asarray(h2))
    return float(2 * r / (1 + r)) if np.isfinite(r) and r > 0 else (0.0 if np.isfinite(r) else float("nan"))


def disattenuate(rho, ra, rb, floor=0.05):
    if not (ra > floor and rb > floor):
        return float("nan")
    return float(min(rho / np.sqrt(ra * rb), 1.0))


def pairwise(series_by_key, n_min, n_boot, label, noise=None, only_with=None):
    """noise = (half1_by_key, half2_by_key) adds reliability and disattenuated rho
    columns (induction only). only_with = keys; pairs touching none of them are skipped."""
    rows = []
    for (ka, sa), (kb, sb) in itertools.combinations(series_by_key.items(), 2):
        if only_with is not None and ka not in only_with and kb not in only_with:
            continue
        shared = sa.index.intersection(sb.index)
        if len(shared) < n_min:
            continue
        rho, lo, hi = spearman_ci(sa.loc[shared].to_numpy(), sb.loc[shared].to_numpy(), n_boot)
        row = {"measure": label, "contrast_a": ka, "contrast_b": kb, "n_shared_orthologs": len(shared),
               "spearman_rho": rho, "ci_lo": lo, "ci_hi": hi,
               "same_organism": ka.split("|")[0] == kb.split("|")[0]}
        if noise is not None and all(k in noise[0] and k in noise[1] for k in (ka, kb)):
            rel = []
            for k in (ka, kb):
                idx = shared.intersection(noise[0][k].index).intersection(noise[1][k].index)
                rel.append(reliability(noise[0][k].loc[idx].to_numpy(), noise[1][k].loc[idx].to_numpy()))
            row.update({"reliability_a": rel[0], "reliability_b": rel[1],
                        "rho_disattenuated": disattenuate(rho, rel[0], rel[1])})
        rows.append(row)
    return pd.DataFrame(rows)


def yardstick_summary(res_lfc, res_chem, chem_keys, ceiling_organism="Human"):
    """Every cross-species induction pair against (a) the median within-`ceiling_organism`
    heat-shock rho and (b) the median rho between a `ceiling_organism` heat contrast and the
    chemical contrasts in `chem_keys` (cross-stressor). Empty frame when no cross-species pair exists."""
    if res_lfc.empty:
        return pd.DataFrame()
    within = res_lfc[res_lfc["same_organism"] & res_lfc["contrast_a"].str.startswith(ceiling_organism + "|")]
    cross = res_lfc[~res_lfc["same_organism"]]
    cs = pd.DataFrame()
    if len(res_chem):
        is_chem = res_chem["contrast_a"].isin(chem_keys) | res_chem["contrast_b"].isin(chem_keys)
        other = np.where(res_chem["contrast_a"].isin(chem_keys), res_chem["contrast_b"], res_chem["contrast_a"])
        cs = res_chem[is_chem & pd.Series(other, index=res_chem.index).str.startswith(ceiling_organism + "|")]
    ceil_med = float(within["spearman_rho"].median()) if len(within) else np.nan
    ceil_max = float(within["spearman_rho"].max()) if len(within) else np.nan
    cs_med = float(cs["spearman_rho"].median()) if len(cs) else np.nan
    out = cross[["contrast_a", "contrast_b", "n_shared_orthologs", "spearman_rho", "ci_lo", "ci_hi"]].copy()
    out["within_species_ceiling_median"] = ceil_med
    out["within_species_ceiling_max"] = ceil_max
    out["cross_stressor_rho_median"] = cs_med
    out["rho_over_ceiling"] = out["spearman_rho"] / ceil_med if ceil_med > 0 else np.nan
    out["rho_over_cross_stressor"] = out["spearman_rho"] / cs_med if cs_med > 0 else np.nan
    return out.reset_index(drop=True)


def stratified(series_by_key, expr_by_key, label, n_bins, n_min_bin, n_boot):
    """Spearman rho inside expression bins, for every contrast pair.

    Bin = quantile of the mean of each shared ortholog's within-contrast
    baseMean percentile (ranked among the shared genes only), so both
    species contribute equally and every bin holds genes that are similarly
    expressed in both. Returns one row per (pair, bin)."""
    rows = []
    for (ka, sa), (kb, sb) in itertools.combinations(series_by_key.items(), 2):
        ea, eb = expr_by_key.get(ka), expr_by_key.get(kb)
        if ea is None or eb is None:
            continue
        shared = sa.index.intersection(sb.index).intersection(ea.index).intersection(eb.index)
        if len(shared) < n_bins * n_min_bin:
            continue
        pct = (rankdata(ea.loc[shared].to_numpy()) + rankdata(eb.loc[shared].to_numpy())) / (2 * len(shared))
        bins = np.asarray(pd.qcut(pd.Series(pct), n_bins, labels=False, duplicates="drop"))
        for b in sorted(set(bins.tolist())):
            idx = shared[bins == b]
            if len(idx) < n_min_bin:
                continue
            rho, lo, hi = spearman_ci(sa.loc[idx].to_numpy(), sb.loc[idx].to_numpy(), n_boot)
            rows.append({"measure": label, "contrast_a": ka, "contrast_b": kb, "expr_bin": int(b) + 1,
                         "n_genes": len(idx), "spearman_rho": rho, "ci_lo": lo, "ci_hi": hi,
                         "same_organism": ka.split("|")[0] == kb.split("|")[0]})
    return pd.DataFrame(rows)


def heatmap(ax, df, keys, title, ylabels=True):
    n = len(keys)
    mat = np.full((n, n), np.nan)
    for i in range(n):
        mat[i, i] = 1.0
    idx = {k: i for i, k in enumerate(keys)}
    for _, r in df.iterrows():
        i, j = idx[r["contrast_a"]], idx[r["contrast_b"]]
        mat[i, j] = mat[j, i] = r["spearman_rho"]
    im = ax.imshow(mat, vmin=-0.2, vmax=1, cmap="viridis")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    # keys are "Organism|accession@minutes"; show "Organism, 30 min" (no accession, with the time unit)
    tick = [re.sub(r"\|[^@|]*@([\d.]+)$", r", \1 min", k) for k in keys]
    ax.set_xticklabels(tick, rotation=90, fontsize=6)
    ax.set_yticklabels(tick if ylabels else [], fontsize=6)
    for i in range(n):
        for j in range(n):
            if i != j and not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if mat[i, j] < 0.55 else "black")
    ax.set_title(title, fontsize=9)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deseq2-table", required=True)
    ap.add_argument("--orthologs", required=True)
    ap.add_argument("--pausing-root", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--chem-timepoint", type=float, default=40.0)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--min-genes", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-expr-bins", type=int, default=4)
    ap.add_argument("--min-genes-bin", type=int, default=100)
    args = ap.parse_args()

    apply_style()
    figdir, tabdir = common.script_output_dirs(args.outdir, "ortholog_conservation")
    orth = pd.read_csv(args.orthologs, sep="\t")
    orth["_grp"] = np.arange(len(orth))
    de = pd.read_csv(args.deseq2_table, sep="\t", low_memory=False)
    de["arm_label"] = de["arm_label"].fillna("")
    lfc_col = "log2FoldChange_shrunk" if "log2FoldChange_shrunk" in de.columns else "log2FoldChange"
    print(f"[info] induction measure: {lfc_col}")
    pausing_root = Path(args.pausing_root) if args.pausing_root else Path(args.outdir) / "tables"

    lfc_series, pi_series, expr_series, coverage = {}, {}, {}, []
    half1, half2 = {}, {}
    chem_series, chem_half1, chem_half2 = {}, {}, {}
    counts_cache = {}

    def halves_for(dataset_dir, g, symbol_to_group):
        if not args.results_dir:
            return None
        if dataset_dir not in counts_cache:
            try:
                counts_cache[dataset_dir] = common.load_replicate_counts(args.results_dir, dataset_dir)
            except (FileNotFoundError, KeyError) as e:
                print(f"[info] {dataset_dir}: no per-replicate counts for split-half reliability ({e})")
                counts_cache[dataset_dir] = None
        cdf = counts_cache[dataset_dir]
        if cdf is None:
            return None
        r0 = g.iloc[0]
        h = split_half_halves(cdf, r0["baseline_condition"], r0["treated_condition"], r0["treated_timepoint_min"],
                              set(g["gene_name"].dropna()))
        if h is None or h.empty:
            return None
        return contrast_series(h, symbol_to_group, "h1"), contrast_series(h, symbol_to_group, "h2")

    for dataset_dir, arm_label, organism in CROSS_SPECIES_COHORT:
        if organism not in orth.columns:
            print(f"[skip] {organism}: no column in ortholog table")
            continue
        symbol_to_group = orth.dropna(subset=[organism]).drop_duplicates(organism, keep=False).set_index(organism)["_grp"]
        sub = de[(de["dataset"] == dataset_dir) & (de["arm_label"] == (arm_label or ""))]
        for tp, g in sub.groupby("treated_timepoint_min"):
            key = f"{organism_label(organism)}|{dataset_dir.split('_')[-1] if 'GSE' in dataset_dir else dataset_dir}@{tp:g}"
            s = contrast_series(g, symbol_to_group, lfc_col)
            lfc_series[key] = s
            if "baseMean" in g.columns:
                expr_series[key] = contrast_series(g, symbol_to_group, "baseMean")
            hh = halves_for(dataset_dir, g, symbol_to_group)
            if hh is not None:
                half1[key], half2[key] = hh
            coverage.append({"contrast": key, "measure": "induction", "n_table_symbols": len(symbol_to_group),
                             "n_found_and_tested": len(s), "coverage": len(s) / max(len(symbol_to_group), 1)})
        pdir = pausing_root / dataset_dir / "hsp_pausing"
        ppath = pdir / f"pausing_delta_{dataset_dir}{'_' + arm_label if arm_label else ''}.tsv"
        if ppath.exists():
            pd_df = pd.read_csv(ppath, sep="\t")
            for tp, g in pd_df.groupby("treated_timepoint_min"):
                key = f"{organism_label(organism)}|{dataset_dir.split('_')[-1] if 'GSE' in dataset_dir else dataset_dir}@{tp:g}"
                s = contrast_series(g, symbol_to_group, "log2_pi_ratio")
                pi_series[key] = s
                coverage.append({"contrast": key, "measure": "pausing", "n_table_symbols": len(symbol_to_group),
                                 "n_found_and_tested": len(s), "coverage": len(s) / max(len(symbol_to_group), 1)})

    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else Path(__file__).resolve().parents[2] / "config"
    mf = pd.read_csv(manifest_dir / "datasets_manifest.tsv", sep="\t", dtype=str).fillna("") \
        if (manifest_dir / "datasets_manifest.tsv").exists() else pd.DataFrame()
    chem_rows = mf[(mf["stressor_type"] == "chemical") & (mf["include_in_cross_species"] == "yes")] if len(mf) else mf
    for r in chem_rows.itertuples():
        if r.organism not in orth.columns:
            continue
        symbol_to_group = orth.dropna(subset=[r.organism]).drop_duplicates(r.organism, keep=False).set_index(r.organism)["_grp"]
        sub = de[(de["dataset"] == r.dataset_dir) & (de["arm_label"] == (r.arm_label or ""))]
        for tp, g in sub[np.isclose(sub["treated_timepoint_min"], args.chem_timepoint)].groupby("treated_timepoint_min"):
            key = f"{organism_label(r.organism)}|{r.dataset_dir.split('_')[-1]}@{tp:g}"
            chem_series[key] = contrast_series(g, symbol_to_group, lfc_col)
            hh = halves_for(r.dataset_dir, g, symbol_to_group)
            if hh is not None:
                chem_half1[key], chem_half2[key] = hh

    cov = pd.DataFrame(coverage)
    if cov.empty:
        print("[done] no contrast matched the ortholog table")
        return
    common.atomic_write_csv(cov, tabdir / "ortholog_contrast_coverage.tsv", sep="\t")
    print(cov.round(3).to_string(index=False))
    low = cov[cov["coverage"] < 0.3]
    if len(low):
        print(f"[warn] {len(low)} contrast(s) find <30% of ortholog-table symbols -- likely gene-symbol mismatch "
              f"between the annotation and the ortholog source; fix that before interpreting correlations.")

    mat = pd.concat(lfc_series, axis=1)
    mat.index = orth.loc[mat.index, "human"].to_numpy() if "human" in orth.columns else mat.index
    mat.to_csv(tabdir / "ortholog_lfc_matrix.tsv", sep="\t")

    res_lfc = pairwise(lfc_series, args.min_genes, args.n_boot, "induction_log2FC", noise=(half1, half2))
    if half1:
        rel_rows = []
        for k in half1:
            idx = half1[k].index.intersection(half2[k].index)
            r_half = spearman(half1[k].loc[idx].to_numpy(), half2[k].loc[idx].to_numpy())
            rel_rows.append({"contrast": k, "n_orthologs": len(idx), "split_half_rho": r_half,
                             "reliability": reliability(half1[k].loc[idx].to_numpy(), half2[k].loc[idx].to_numpy())})
        common.atomic_write_csv(pd.DataFrame(rel_rows), tabdir / "ortholog_contrast_reliability.tsv", sep="\t")
        print("[info] per-contrast reliability of the induction response (split-half, Spearman-Brown; 1 = noise-free):")
        print(pd.DataFrame(rel_rows).round(2).to_string(index=False))
    elif args.results_dir:
        print("[info] no contrast had >= 2 replicates per side: no split-half reliability")
    res_chem = pd.DataFrame()
    if chem_series:
        # chemical keys first so they are contrast_a; only pairs touching a chemical contrast are kept
        both = {**chem_series, **lfc_series}
        res_chem = pairwise(both, args.min_genes, args.n_boot, "induction_log2FC",
                            noise=({**chem_half1, **half1}, {**chem_half2, **half2}), only_with=set(chem_series))
        if len(res_chem):
            common.atomic_write_csv(res_chem, tabdir / "ortholog_chemical_pairs.tsv", sep="\t")
    yard = yardstick_summary(res_lfc, res_chem, set(chem_series))
    if len(yard):
        common.atomic_write_csv(yard, tabdir / "ortholog_yardstick_summary.tsv", sep="\t")
        print("[info] cross-species induction rho against the within-human ceiling and the cross-stressor reference:")
        print(yard.round(3).to_string(index=False))
    res_pi = pairwise(pi_series, args.min_genes, args.n_boot, "pausing_delta_log2PI") if pi_series else pd.DataFrame()
    allres = pd.concat([res_lfc, res_pi], ignore_index=True)
    common.atomic_write_csv(allres, tabdir / "ortholog_pairwise_correlation.tsv", sep="\t")
    if allres.empty:
        print("[done] no contrast pair shares >= --min-genes orthologs")
        return
    print(allres.round(3).to_string(index=False))

    if args.n_expr_bins > 0:
        strat = pd.concat([stratified(lfc_series, expr_series, "induction_log2FC", args.n_expr_bins,
                                      args.min_genes_bin, args.n_boot),
                           stratified(pi_series, expr_series, "pausing_delta_log2PI", args.n_expr_bins,
                                      args.min_genes_bin, args.n_boot)], ignore_index=True)
        if strat.empty:
            print("[info] no pair had enough shared orthologs (or no baseMean) for expression stratification")
        else:
            strat = strat.merge(allres[["measure", "contrast_a", "contrast_b", "spearman_rho"]].rename(
                columns={"spearman_rho": "pooled_rho"}), on=["measure", "contrast_a", "contrast_b"], how="left")
            common.atomic_write_csv(strat, tabdir / "ortholog_pairwise_correlation_by_expression.tsv", sep="\t")
            summ = strat.groupby(["measure", "same_organism"]).agg(
                pairs=("contrast_a", "size"), median_within_bin_rho=("spearman_rho", "median"),
                median_pooled_rho=("pooled_rho", "median"))
            print("[info] within-expression-bin vs pooled rho (a big drop means the pooled rho was "
                  "partly an expression artefact):")
            print(summ.round(3).to_string())

    has_dis = "rho_disattenuated" in res_lfc.columns and res_lfc["rho_disattenuated"].notna().any()
    n_panels = 1 + int(has_dis) + int(len(res_pi) > 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 6), squeeze=False)
    im = heatmap(axes[0][0], res_lfc, list(lfc_series), "Induction (log2FC) rank agreement")
    col = 1
    if has_dis:
        heatmap(axes[0][col], res_lfc.assign(spearman_rho=res_lfc["rho_disattenuated"]).dropna(subset=["spearman_rho"]),
                list(lfc_series), "Induction, corrected for measurement noise", ylabels=False)
        col += 1
    if len(res_pi):
        heatmap(axes[0][col], res_pi, list(pi_series), "Pausing change (log2 PI ratio) rank agreement", ylabels=False)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Spearman rho over shared 1:1 orthologs")
    fig.suptitle(wrap_title("Genome-wide conservation of the heat-shock response over 1:1 orthologs "
                             "(within-species pairs show the ceiling)"), fontsize=10)
    savefig(fig, figdir / "ortholog_conservation_heatmap.png")
    plt.close(fig)
    print(f"Done. Tables in {tabdir}")


if __name__ == "__main__":
    main()
