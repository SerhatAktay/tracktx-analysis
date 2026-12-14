#!/usr/bin/env python3
"""
ortholog_baselines.py -- what Spearman rho between two heat shock contrasts means: join, gene set, selection, noise ceiling, study effect.

ortholog_conservation.py reports rho over 1:1 orthologs joined by gene symbol. This script asks whether those numbers survive
the obvious objections, using the same shrunk log2 fold changes (animals only; Arabidopsis has no ortholog table):
  id_join            rho and n of every contrast pair joined by symbol (orthologs_1to1.tsv) and by stable gene ID
                     (config/orthologs_ids_pairs.tsv, symbol_to_id.tsv from 0_cohort/build_ortholog_ids.py). Dog is joined through its
                     NCBI human ortholog. A join that loses genes non-randomly would move rho.
  common_gene_set    rho of all pairs on the genes tested in every cohort contrast, and of the mammal pairs on the genes testable in
                     Drosophila, so that 0.3 against 0.1 is not a gene-set effect (the Drosophila pairs use about 2,500 orthologs).
  direction          sign agreement with the selection on ONE contrast only (adjusted P < 0.05 in A, sign tested in B on all selected
                     genes), against the agreement expected from the two marginal shares of positive fold changes. A
                     'significant in both' concordance is conditioned on both and inflated; contrasts dominated by repression agree by chance.
  celastrol_ceiling  rho of each celastrol time point against K562 heat shock, with split-half reliability of both contrasts and the
                     disattenuated rho (rho over the square root of the two reliabilities). A rise in rho that follows the reliability is power.
All tables list the number of genes. Nothing here changes a class or a figure.

Inputs : --deseq2-table, --orthologs, --config-dir (ID tables), --results-dir
Outputs: tables/cross_species/ortholog_baselines/{id_join,common_gene_set,direction,celastrol_ceiling}.tsv
"""
import argparse
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import common

spec = importlib.util.spec_from_file_location("oc", HERE / "ortholog_conservation.py")
oc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oc)

COHORT = {"human": ("human_K562_GSE89230_2017", None), "dog": ("dog_DH82_GSE274105", None),
          "mouse": ("mouse_MEF_GSE183243", "WT"), "drosophila": ("drosophila_S2Rplus_GSE244231", None)}
CEL, HS = "human_K562_GSE96869_celastrol", "human_K562_GSE89230_2017"
N_BOOT = 300


def series(g, col):
    return g.dropna(subset=[col]).drop_duplicates("gene_name", keep=False).set_index("gene_name")[col]


def species_of(key):
    return key.split("@")[0].split("_")[0]


def to_ids(s, sp, s2i):
    """Series indexed by annotation symbol -> series indexed by stable ID (symbol before synonym, ambiguous IDs dropped)."""
    m = s2i[s2i["species"] == sp]
    m = pd.concat([m[m["kind"] != "synonym"], m[m["kind"] == "synonym"]]).drop_duplicates("symbol").set_index("symbol")["id"]
    i = pd.Series(s.index, index=s.index).map(m)
    ok = i.notna()
    out = pd.Series(s.to_numpy()[ok.to_numpy()], index=i[ok].to_numpy())
    return out[~out.index.duplicated(keep=False)]


def join_ids(ka, kb, ids, pairs):
    """Matched value arrays of two ID-indexed contrasts; dog is in human ID space, so dog pairs use the human pairs."""
    a, b = species_of(ka), species_of(kb)
    xa, xb = ids[ka], ids[kb]
    ha, hb = ("human" if a == "dog" else a), ("human" if b == "dog" else b)
    if ha == hb:
        sh = xa.index.intersection(xb.index)
        return xa.loc[sh].to_numpy(), xb.loc[sh].to_numpy()
    flip = (ha, hb) not in pairs
    m = pairs[(hb, ha) if flip else (ha, hb)]
    xl, xr = (xb, xa) if flip else (xa, xb)
    m = m[m.index.isin(xl.index) & m.isin(xr.index)]
    left, right = xl.loc[list(m.index)].to_numpy(), xr.loc[list(m.values)].to_numpy()
    return (right, left) if flip else (left, right)


def join_symbols(ka, kb, lfc, orth):
    a, b = species_of(ka), species_of(kb)
    ma = orth.dropna(subset=[a]).drop_duplicates(a, keep=False).set_index(a)["_grp"]
    mb = orth.dropna(subset=[b]).drop_duplicates(b, keep=False).set_index(b)["_grp"]
    sa, sb = lfc[ka][lfc[ka].index.isin(ma.index)], lfc[kb][lfc[kb].index.isin(mb.index)]
    sa.index, sb.index = ma.loc[sa.index].to_numpy(), mb.loc[sb.index].to_numpy()
    sh = sa.index.intersection(sb.index)
    return sa.loc[sh], sb.loc[sh]


def boot_ci(x, y, rng):
    b = [oc.spearman(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))]
    return float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deseq2-table", required=True)
    ap.add_argument("--orthologs", required=True)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    _, out = common.script_output_dirs(args.outdir, "ortholog_baselines")
    rng = np.random.default_rng(0)

    de = pd.read_csv(args.deseq2_table, sep="\t", low_memory=False)
    de["arm_label"] = de["arm_label"].fillna("")
    orth = pd.read_csv(args.orthologs, sep="\t")
    orth["_grp"] = np.arange(len(orth))
    cfg = Path(args.config_dir)
    s2i = pd.read_csv(cfg / "symbol_to_id.tsv", sep="\t", dtype=str)
    pp = pd.read_csv(cfg / "orthologs_ids_pairs.tsv", sep="\t", dtype=str)
    pairs = {(a, b): x.set_index("id_a")["id_b"] for (a, b), x in pp.groupby(["species_a", "species_b"])}

    lfc, padj = {}, {}
    for sp, (ds, arm) in COHORT.items():
        sub = de[(de["dataset"] == ds) & (de["arm_label"] == (arm or ""))]
        tp = float(sub["treated_timepoint_min"].iloc[0])
        key = f"{sp}@{tp:g}"
        lfc[key], padj[key] = series(sub, "log2FoldChange_shrunk"), series(sub, "padj")
    cohort = list(lfc)
    ids = {k: to_ids(v, species_of(k), s2i) for k, v in lfc.items()}
    for k in lfc:
        print(f"{k}: {len(lfc[k])} tested symbols, {len(ids[k])} with a stable ID")

    # id_join
    rows = []
    for ka, kb in itertools.combinations(lfc, 2):
        if species_of(ka) == species_of(kb):
            continue
        a, b = join_symbols(ka, kb, lfc, orth)
        c, d = join_ids(ka, kb, ids, pairs)
        lo, hi = boot_ci(np.asarray(c), np.asarray(d), rng)
        row = dict(contrast_a=ka, contrast_b=kb, n_symbol=len(a), rho_symbol=oc.spearman(a.to_numpy(), b.to_numpy()),
                   n_id=len(c), rho_id=oc.spearman(c, d), ci_lo_id=lo, ci_hi_id=hi)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "id_join.tsv", sep="\t", index=False)

    # common_gene_set (symbol join, ortholog groups)
    grp = {k: join_symbols(k, k, lfc, orth)[0] for k in cohort}
    inter = grp[cohort[0]].index
    for k in cohort[1:]:
        inter = inter.intersection(grp[k].index)
    fly = [k for k in cohort if species_of(k) == "drosophila"][0]
    rows = []
    for ka, kb in itertools.combinations(cohort, 2):
        sa, sb = join_symbols(ka, kb, lfc, orth)
        sh_f = sa.index.intersection(grp[fly].index)
        x, y = sa.loc[inter].to_numpy(), sb.loc[inter].to_numpy()
        lo, hi = boot_ci(x, y, rng)
        rows.append(dict(contrast_a=ka, contrast_b=kb, n_pair=len(sa), rho_pair=oc.spearman(sa.to_numpy(), sb.to_numpy()),
                         n_common=len(inter), rho_common=oc.spearman(x, y), ci_lo_common=lo, ci_hi_common=hi,
                         n_fly_testable=len(sh_f), rho_fly_testable=oc.spearman(sa.loc[sh_f].to_numpy(), sb.loc[sh_f].to_numpy())))
    pd.DataFrame(rows).to_csv(out / "common_gene_set.tsv", sep="\t", index=False)

    # direction, selection on one contrast only
    rows = []
    for ka, kb in itertools.permutations(cohort, 2):
        sa, sb = join_symbols(ka, kb, lfc, orth)
        pa, pb = join_symbols(ka, kb, padj, orth)
        sh = sa.index.intersection(pa.index).intersection(pb.index)
        sel = sh[(pa.loc[sh] < 0.05).to_numpy()]
        if len(sel) < 50:
            continue
        sga, sgb = np.sign(sa.loc[sel].to_numpy()), np.sign(sb.loc[sel].to_numpy())
        p_a, p_b = float((sga > 0).mean()), float((sb.loc[sh].to_numpy() > 0).mean())
        both = sel[(pb.loc[sel] < 0.05).to_numpy()]
        rows.append(dict(selected_in=ka, tested_in=kb, n_selected=len(sel), observed=float((sga == sgb).mean()),
                         expected_by_marginals=p_a * p_b + (1 - p_a) * (1 - p_b),
                         excess=float((sga == sgb).mean() - (p_a * p_b + (1 - p_a) * (1 - p_b))),
                         n_both_significant=len(both),
                         concordance_both_significant=float((np.sign(sa.loc[both].to_numpy()) == np.sign(sb.loc[both].to_numpy())).mean()) if len(both) else np.nan))
    pd.DataFrame(rows).to_csv(out / "direction.tsv", sep="\t", index=False)

    # celastrol ceiling
    cnt_h, cnt_c = common.load_replicate_counts(args.results_dir, HS), common.load_replicate_counts(args.results_dir, CEL)

    def halves(cnt, g):
        r0 = g.iloc[0]
        h = oc.split_half_halves(cnt, r0["baseline_condition"], r0["treated_condition"], r0["treated_timepoint_min"], set(g["gene_name"].dropna()))
        return h.dropna(subset=["gene_name"]).drop_duplicates("gene_name", keep=False).set_index("gene_name")

    hs = de[de["dataset"] == HS]
    hs_l, hh = series(hs, "log2FoldChange_shrunk"), halves(cnt_h, hs)
    hs_m = series(hs, "log2FoldChange")
    rel_h = oc.reliability(hh["h1"].to_numpy(), hh["h2"].to_numpy())
    rows = []
    # rho on the shrunk fold changes (as every cross-species rho) and on the unshrunk ones (MLE);
    # the split-half reliability is computed on unshrunk pseudo-contrasts, so rho_mle_disattenuated is the like-for-like corrected value
    for tp, g in de[de["dataset"] == CEL].groupby("treated_timepoint_min"):
        l, lm = series(g, "log2FoldChange_shrunk"), series(g, "log2FoldChange")
        sh = l.index.intersection(hs_l.index)
        rho = oc.spearman(l.loc[sh].to_numpy(), hs_l.loc[sh].to_numpy())
        shm = lm.index.intersection(hs_m.index)
        rho_mle = oc.spearman(lm.loc[shm].to_numpy(), hs_m.loc[shm].to_numpy())
        h = halves(cnt_c, g)
        idx = h.index.intersection(sh)
        rel = oc.reliability(h.loc[idx, "h1"].to_numpy(), h.loc[idx, "h2"].to_numpy())
        rows.append(dict(celastrol_min=tp, n_induced=int(((g["padj"] < 0.05) & (g["log2FoldChange"] > 0)).sum()),
                         n_repressed=int(((g["padj"] < 0.05) & (g["log2FoldChange"] < 0)).sum()), n_genes=len(sh), rho=rho,
                         rho_mle=rho_mle, reliability_celastrol=rel, reliability_heat_shock=rel_h, rho_disattenuated=oc.disattenuate(rho, rel, rel_h),
                         rho_mle_disattenuated=oc.disattenuate(rho_mle, rel, rel_h)))
    pd.DataFrame(rows).to_csv(out / "celastrol_ceiling.tsv", sep="\t", index=False)
    for f in ("id_join", "common_gene_set", "direction", "celastrol_ceiling"):
        print(f"\n== {f}\n", pd.read_csv(out / f"{f}.tsv", sep="\t").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
