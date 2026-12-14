#!/usr/bin/env python3
"""Synthetic TrackTx results/ tree with PLANTED ground truth, for testing the
analysis scripts without real data. Layout mirrors what common.py reads:

  <results>/<ds>/11_reports/cohort/global_summary.tsv
  <results>/<ds>/08b_pol_metrics_per_replicate/pol_gene_metrics_per_replicate.tsv
  <results>/<ds>/08_pol_metrics/<sample_id>/pol_gene_metrics.tsv
  <results>/<ds>/02_alignments/<sample_id>/<sample_id>{,_spikein}.idxstats

Planted truth:
  human_K562_TEST  -- 2 reps, spike-in; 60% of genes x0.5 under HS (global attenuation),
                      first N_HSP genes (named HSPX*) x16 and their TSS/body ratio x3 (planted delta-PI log2 = 1.58).
  dog_TEST         -- same design, milder attenuation (x0.7 on 60% of genes), HSPX x12.
  arab_TEST        -- NO spike-in, same attenuation as human: median-of-ratios must hide it.
  mouse_TEST       -- WT / HSF1KO / HSF2KO x control/heat_shock x 3 reps; HSPX induction
                      x32 in WT and HSF2KO, x1 in HSF1KO (=> interaction log2FC -5 for HSF1KO).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_GENES = 1500
N_HSP = 30


def _dataset(root, ds, conds, reps, atten, hsp_fold_by_cond, spike=True, seed=0, gene_prefix="G",
             hsp_pause_by_cond=None):
    """conds: list of (condition, timepoint). atten / hsp_fold_by_cond: {condition: factor}."""
    rng = np.random.default_rng(seed)
    gene_ids = [f"{gene_prefix}{i:05d}" for i in range(N_GENES)]
    gene_names = [f"{gene_prefix.lower()}sym{i}" for i in range(N_GENES)]
    for i in range(N_HSP):
        gene_names[i] = f"HSPX{i}"
    base_body = rng.gamma(2.0, 60.0, N_GENES) + 15
    base_body[:N_HSP] = base_body[:N_HSP] * 0.2 + 8      # HSP genes: low basal expression, strongly induced
    pause = rng.uniform(1.5, 6.0, N_GENES)
    down = np.zeros(N_GENES, bool)
    down[N_HSP:N_HSP + int(0.6 * (N_GENES - N_HSP))] = True
    droot = Path(root) / ds
    (droot / "11_reports/cohort").mkdir(parents=True, exist_ok=True)
    (droot / "08b_pol_metrics_per_replicate").mkdir(parents=True, exist_ok=True)
    (droot / "11_reports/cohort/global_summary.tsv").write_text("sample\tx\nfake\t1\n")
    meta_rows = []
    spike_total = 200_000
    for cond, tp in conds:
        for rep in reps:
            sid = f"{cond}_{tp}_rep{rep}"
            fold = np.ones(N_GENES)
            fold[down] *= atten.get(cond, 1.0)
            fold[:N_HSP] *= hsp_fold_by_cond.get(cond, 1.0)
            body = rng.poisson(base_body * fold * rng.lognormal(0, 0.10, N_GENES))
            tss_fold = fold.copy()
            tss_fold[:N_HSP] *= (hsp_pause_by_cond or {}).get(cond, 1.0)   # planted pausing change
            tss = rng.poisson(base_body * pause * tss_fold * rng.lognormal(0, 0.10, N_GENES))
            pol = pd.DataFrame({"gene_id": gene_ids, "gene_name": gene_names, "tss_count": tss,
                                "body_count": body, "is_truncated": 0})
            (droot / "08_pol_metrics" / sid).mkdir(parents=True, exist_ok=True)
            pol.to_csv(droot / "08_pol_metrics" / sid / "pol_gene_metrics.tsv", sep="\t", index=False)
            pi = (tss / 100.0) / np.maximum(body / 900.0, 1e-9)
            meta_rows.append(pd.DataFrame({
                "sample_id": sid, "condition": cond, "timepoint": tp, "replicate": rep,
                "gene_id": gene_ids, "gene_name": gene_names, "pi_len_norm": pi}))
            (droot / "02_alignments" / sid).mkdir(parents=True, exist_ok=True)
            main = int(body.sum() + tss.sum())
            (droot / "02_alignments" / sid / f"{sid}.idxstats").write_text(f"chr1\t1000\t{main}\t0\n*\t0\t0\t5\n")
            if spike:
                # equal spike-in per cell number -> ~constant spike reads (+8% noise)
                sp = int(spike_total * rng.lognormal(0, 0.08))
                (droot / "02_alignments" / sid / f"{sid}_spikein.idxstats").write_text(
                    f"chrS\t1000\t{sp}\t0\n*\t0\t0\t2\n")
    pd.concat(meta_rows).to_csv(droot / "08b_pol_metrics_per_replicate/pol_gene_metrics_per_replicate.tsv",
                                sep="\t", index=False)


def build(root):
    root = Path(root)
    hs = [("no_heat_shock", 0), ("heat_shock", 30)]
    _dataset(root, "human_K562_TEST", hs, (1, 2), {"heat_shock": 0.5}, {"heat_shock": 16.0}, seed=1,
             hsp_pause_by_cond={"heat_shock": 3.0})
    _dataset(root, "dog_TEST", hs, (1, 2), {"heat_shock": 0.7}, {"heat_shock": 12.0}, seed=2,
             hsp_pause_by_cond={"heat_shock": 3.0})
    _dataset(root, "arab_TEST", [("no_heat_shock", 0), ("heat_shock", 5)], (1, 2),
             {"heat_shock": 0.5}, {"heat_shock": 10.0}, spike=False, seed=3)
    conds = [(f"{g}_{t}", tp) for g in ("WT", "HSF1KO", "HSF2KO") for t, tp in (("control", 0), ("heat_shock", 60))]
    hsp = {"WT_heat_shock": 32.0, "HSF2KO_heat_shock": 32.0, "HSF1KO_heat_shock": 1.0}
    _dataset(root, "mouse_TEST", conds, (1, 2, 3), {}, hsp, seed=4)
    rows = [
        ("human_K562_TEST", "human", "no_heat_shock", "heat_shock", "", "dm6"),
        ("dog_TEST", "dog", "no_heat_shock", "heat_shock", "", "dm6"),
        ("arab_TEST", "arabidopsis", "no_heat_shock", "heat_shock", "", "none"),
        ("mouse_TEST", "mouse", "WT_control", "WT_heat_shock", "WT", "dm6"),
        ("mouse_TEST", "mouse", "HSF1KO_control", "HSF1KO_heat_shock", "HSF1KO", "dm6"),
        ("mouse_TEST", "mouse", "HSF2KO_control", "HSF2KO_heat_shock", "HSF2KO", "dm6"),
    ]
    pd.DataFrame(rows, columns=["dataset_dir", "organism", "baseline_condition", "treated_condition",
                                "arm_label", "spikein_genome"]).to_csv(
        root.parent / "datasets_manifest.tsv", sep="\t", index=False)
    # stand-in for a BioMart ortholog table: HSPX symbols are shared, others are not
    names = [f"HSPX{i}" for i in range(N_HSP)] + [f"gsym{i}" for i in range(N_HSP, N_GENES)]
    orth = pd.DataFrame({sp: names for sp in ("human", "dog", "mouse")})
    orth.to_csv(root.parent / "orthologs_1to1.tsv", sep="\t", index=False)
    chap = pd.DataFrame([{"organism": o, "group": "Inducible HSP70", "gene_symbols": ";".join(f"HSPX{i}" for i in range(N_HSP))}
                         for o in ("human", "dog", "mouse", "arabidopsis")])
    chap.to_csv(root.parent / "chaperone_ortholog_manifest.tsv", sep="\t", index=False)


def build_enhancer_fixture(root, ds="human_K562_TEST", n_regions=300, n_induced=20, seed=11):
    """BAMs + baseline/stressed enhancer catalogs for enhancer_de.py.
    Regions 0..n_induced-1 are induced x5 under heat shock and are called ONLY in the stressed
    catalog ("gained"); the rest are unchanged and called in both. Needs samtools."""
    import subprocess
    root = Path(root)
    rng = np.random.default_rng(seed)
    starts = np.arange(n_regions) * 5000 + 10_000
    reg = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + 500,
                        "region_id": [f"r{i}" for i in range(n_regions)], "sicpm_total": 5.0, "organism": "human"})
    cdir = root.parent / "tables" / ds / "eclusters_catalog"
    cdir.mkdir(parents=True, exist_ok=True)
    reg.iloc[n_induced:].to_csv(cdir / f"{ds}__baseline.tsv", sep="\t", index=False)
    reg.to_csv(cdir / f"{ds}__stressed.tsv", sep="\t", index=False)
    meta = pd.read_csv(root / ds / "08b_pol_metrics_per_replicate/pol_gene_metrics_per_replicate.tsv", sep="\t",
                       usecols=["sample_id", "condition"]).drop_duplicates()
    for sid, cond in zip(meta["sample_id"], meta["condition"]):
        lam = np.full(n_regions, 30.0)
        if cond == "heat_shock":
            lam[:n_induced] *= 5
        lines = ["@HD\tVN:1.6\tSO:unsorted", f"@SQ\tSN:chr1\tLN:2000000"]
        k = 0
        for i, n in enumerate(rng.poisson(lam * rng.lognormal(0, 0.1, n_regions))):
            for _ in range(n):
                pos = int(starts[i] + rng.integers(0, 450)) + 1
                lines.append(f"r{k}\t0\tchr1\t{pos}\t60\t50M\t*\t0\t0\t{'A' * 50}\t{'I' * 50}")
                k += 1
        d = root / ds / "02_alignments" / sid
        sam = d / f"{sid}.sam"
        sam.write_text("\n".join(lines) + "\n")
        subprocess.run(["samtools", "sort", "-o", str(d / f"{sid}.bam"), str(sam)], check=True)
        subprocess.run(["samtools", "index", str(d / f"{sid}.bam")], check=True)
        sam.unlink()


if __name__ == "__main__":
    build(sys.argv[1])
    print("built", sys.argv[1])
