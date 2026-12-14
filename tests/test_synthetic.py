#!/usr/bin/env python3
"""End-to-end check on a synthetic results tree with PLANTED truth (see
make_fake_results.py). Runs the real scripts as subprocesses and asserts they
recover the planted effects and do NOT report effects that aren't there.
No real data needed: python3 -I tests/test_synthetic.py (prints ALL PASS).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))
import common  # noqa: E402
import make_fake_results as fake  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILS.append(name)


def run(script, *args, env=None):
    e = dict(os.environ, **(env or {}))
    r = subprocess.run([sys.executable, str(next(SCRIPTS.glob('*/' + script))), *map(str, args)], capture_output=True, text=True, env=e)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit(f"{script} exited {r.returncode}")
    return r.stdout


def load_script(name):
    """Import a numbered script as a module (their filenames are not valid identifiers)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("mod_" + name.split(".")[0], next(SCRIPTS.glob("*/" + name)))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def planted_pause_matrix(organism, n_genes, mu, sd, seed):
    """Fake 04 'sense' matrix: Poisson counts around a normal pause (mean mu nt,
    spread sd nt) in the first 100 nt downstream of the TSS anchor."""
    import style
    s = style.organism_window_scale(organism)
    tss, cps = round(750 * s), round(500 * s)
    rng = np.random.default_rng(seed)
    m = np.zeros((n_genes, 2 * tss + 1000 + 2 * cps), dtype=np.float32)
    pos = np.arange(100)
    for i in range(n_genes):
        pdf = np.exp(-0.5 * ((pos - (mu + rng.integers(-3, 4))) / sd) ** 2)
        m[i, tss:tss + 100] = rng.poisson(pdf / pdf.sum() * rng.gamma(2, 300))
    return m


def planted_architecture_matrices(organism, n_genes, pause, body, anti, seed):
    """Fake 04 baseline matrices with known levels: pause window (first 100 nt) = pause,
    everything else downstream = body, upstream antisense (last 250 nt) = anti, each times
    a per-gene scale and 5% noise. Expected pausing index = pause / body."""
    import style
    s = style.organism_window_scale(organism)
    tss, cps = round(750 * s), round(500 * s)
    rng = np.random.default_rng(seed)
    scale = rng.gamma(2.0, 1.0, n_genes)[:, None]
    noise = lambda: rng.lognormal(0, 0.05, (n_genes, 1))  # noqa: E731
    sense = np.zeros((n_genes, 2 * tss + 1000 + 2 * cps), dtype=np.float32)
    sense[:, :tss] = 0.1 * body * scale
    sense[:, tss:tss + 100] = pause * scale * noise()
    sense[:, tss + 100:2 * tss] = body * scale * noise()
    sense[:, 2 * tss:] = body * scale * noise()
    ant = np.zeros((n_genes, tss), dtype=np.float32)
    ant[:, -250:] = anti * scale * noise()
    return sense, ant


def main():
    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="tracktx_synth_"))
    res, out = tmp / "results", tmp / "out"
    try:
        fake.build(res)
        have_bam_tools = bool(shutil.which("samtools") and shutil.which("bedtools"))
        if have_bam_tools:
            fake.build_enhancer_fixture(res)
        common_args = ["--results-dir", res, "--manifest-dir", tmp, "--outdir", out]
        de_table = out / "tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv"
        cohort = json.dumps([["human_K562_TEST", None, "human"], ["dog_TEST", None, "dog"],
                             ["mouse_TEST", "WT", "mouse"], ["arab_TEST", None, "arabidopsis"]])
        env = {"TRACKTX_COHORT_OVERRIDE": cohort}

        print("differential expression (+ shrinkage, interaction, provenance)")
        run("differential_expression.py", *common_args)
        de = pd.read_csv(de_table, sep="\t")
        med_h = de[de.dataset == "human_K562_TEST"].log2FoldChange.median()
        med_a = de[de.dataset == "arab_TEST"].log2FoldChange.median()
        check("spike-in datasets flagged", (de[de.dataset == "human_K562_TEST"].normalization == "spikein").all())
        check("no-spike dataset flagged median_of_ratios", (de[de.dataset == "arab_TEST"].normalization == "median_of_ratios").all())
        check("global shift visible with spike-in, hidden without",
              med_h < -0.5 and med_a > -0.35, f"(human {med_h:.2f}, arab {med_a:.2f})")
        check("shrunk LFC column present", "log2FoldChange_shrunk" in de.columns)
        inter = pd.read_csv(out / "tables/cross_species/differential_expression/differential_expression_interaction.tsv", sep="\t")
        h = inter[inter.gene_name.str.startswith("HSPX")]
        k1, k2 = h[h.test_arm == "HSF1KO"], h[h.test_arm == "HSF2KO"]
        check("interaction recovers HSF1-dependence (planted -5)", -5.6 < k1.log2FoldChange.median() < -4.4 and (k1.padj < 0.05).all(),
              f"(median {k1.log2FoldChange.median():.2f})")
        check("interaction: HSF2KO ~ WT (planted 0)", abs(k2.log2FoldChange.median()) < 0.4 and (k2.padj < 0.05).mean() < 0.1)
        nh = inter[~inter.gene_name.str.startswith("HSPX")]
        check("interaction: few false positives", (nh.padj < 0.05).mean() < 0.02, f"({(nh.padj < 0.05).mean():.3%})")

        print("spike-in QC")
        run("spikein_qc.py", *common_args)
        sh = pd.read_csv(out / "tables/cross_species/spikein_qc/spikein_qc_contrast_shift.tsv", sep="\t")
        hs = sh[sh.dataset == "human_K562_TEST"].iloc[0]
        check("self-normalization removes the planted shift", hs.shift_removed_by_self_normalization < -0.3,
              f"({hs.shift_removed_by_self_normalization:.2f})")
        ps = pd.read_csv(out / "tables/cross_species/spikein_qc/spikein_qc_per_sample.tsv", sep="\t")
        check("no-spike dataset reported as no_spikein", (ps[ps.dataset == "arab_TEST"].status == "no_spikein").all())

        print("fixed-gene-set pausing")
        run("hsp_pausing.py", *common_args, "--deseq2-table", de_table, "--dataset", "human_K562_TEST")
        traj = pd.read_csv(out / "tables/human_K562_TEST/hsp_pausing/hsp_pausing_trajectory_human_K562_TEST.tsv", sep="\t")
        check("same gene set at every timepoint",
              traj.genome_wide_n_genes.nunique() == 1 and traj.hsp_panel_n_genes.nunique() == 1,
              f"({traj.genome_wide_n_genes.tolist()}, {traj.hsp_panel_n_genes.tolist()})")
        check("per-gene delta-PI table written",
              (out / "tables/human_K562_TEST/hsp_pausing/pausing_delta_human_K562_TEST.tsv").exists())

        m07 = load_script("hsp_pausing.py")
        check("07: celastrol uses its own 17-gene panel, others the pooled organism panel",
              len(m07.gene_panel_for("human_K562_GSE96869_celastrol", "human", tmp)) == 17 and
              "HSPX0" in m07.gene_panel_for("human_K562_TEST", "human", tmp) and
              ("human_K562_GSE96869_celastrol", None) in m07.DEFAULT_DATASETS)

        print("ortholog conservation")
        run("ortholog_conservation.py", "--deseq2-table", de_table, "--orthologs", tmp / "orthologs_1to1.tsv",
            "--pausing-root", out / "tables", "--results-dir", res, "--outdir", out, "--n-boot", "50", env=env)
        pw = pd.read_csv(out / "tables/cross_species/ortholog_conservation/ortholog_pairwise_correlation.tsv", sep="\t")
        ind = pw[pw.measure == "induction_log2FC"]

        def rho(a, b):
            m = ind[(ind.contrast_a.str.startswith(a) & ind.contrast_b.str.startswith(b)) |
                    (ind.contrast_a.str.startswith(b) & ind.contrast_b.str.startswith(a))]
            return float(m.spearman_rho.iloc[0])

        check("human-dog (same attenuated genes) agree more than human-mouse", rho("Human", "Dog") > rho("Human", "Mouse") + 0.2,
              f"(human-dog {rho('Human', 'Dog'):.2f}, human-mouse {rho('Human', 'Mouse'):.2f})")

        rel_path = out / "tables/cross_species/ortholog_conservation/ortholog_contrast_reliability.tsv"
        rel_t = pd.read_csv(rel_path, sep="\t") if rel_path.exists() else pd.DataFrame()
        check("26 on the fixture: split-half reliability written for every 2-replicate contrast, in [0, 1]",
              len(rel_t) >= 2 and rel_t["reliability"].between(0, 1).all(), f"({len(rel_t)} contrasts)")

        print("expression stratification")
        strat_path = out / "tables/cross_species/ortholog_conservation/ortholog_pairwise_correlation_by_expression.tsv"
        check("by-expression table written", strat_path.exists() and len(pd.read_csv(strat_path, sep="\t")) > 0)
        m26 = load_script("ortholog_conservation.py")
        rng = np.random.default_rng(3)
        n = 2000
        genes = pd.Index(np.arange(n))
        expr = pd.Series(rng.lognormal(3, 1, n), index=genes)
        rank = expr.rank().to_numpy() / n
        as_s = lambda v: pd.Series(v, index=genes)  # noqa: E731
        confounded = {"A|x": as_s(rank + rng.normal(0, 0.3, n)), "B|x": as_s(rank + rng.normal(0, 0.3, n))}
        latent = rng.normal(0, 1, n)
        shared = {"A|x": as_s(latent + rng.normal(0, 1, n)), "B|x": as_s(latent + rng.normal(0, 1, n))}
        exprs = {"A|x": expr, "B|x": expr * rng.lognormal(0, 0.3, n)}
        st_c = m26.stratified(confounded, exprs, "t", 4, 100, 20)
        st_s = m26.stratified(shared, exprs, "t", 4, 100, 20)
        pooled_c = m26.spearman(confounded["A|x"].to_numpy(), confounded["B|x"].to_numpy())
        check("agreement driven only by expression: pooled rho high, within-bin rho collapses",
              pooled_c > 0.35 and st_c.spearman_rho.mean() < 0.2,
              f"(pooled {pooled_c:.2f}, within-bin {st_c.spearman_rho.mean():.2f})")
        check("real shared signal survives within expression bins", st_s.spearman_rho.mean() > 0.3,
              f"(within-bin {st_s.spearman_rho.mean():.2f})")

        print("reliability correction (split-half, Spearman-Brown)")
        latent = rng.normal(0, 1, n)
        # two replicate halves per contrast: signal + noise; the full contrast is the half average
        ha1, ha2 = as_s(latent + rng.normal(0, 1.0, n)), as_s(latent + rng.normal(0, 1.0, n))
        hb1, hb2 = as_s(latent + rng.normal(0, 0.5, n)), as_s(latent + rng.normal(0, 0.5, n))
        full_a, full_b = (ha1 + ha2) / 2, (hb1 + hb2) / 2
        noise = ({"A|x": ha1, "B|x": hb1}, {"A|x": ha2, "B|x": hb2})
        rel_pair = m26.pairwise({"A|x": full_a, "B|x": full_b}, 100, 20, "induction_log2FC", noise=noise).iloc[0]
        check("noisy but truly identical responses: raw rho ~0.77, corrected rho ~1",
              0.65 < rel_pair.spearman_rho < 0.85 and rel_pair.rho_disattenuated > 0.9,
              f"(raw {rel_pair.spearman_rho:.2f}, corrected {rel_pair.rho_disattenuated:.2f})")
        check("planted reliabilities recovered (1/(1+s^2/2): 0.67 and 0.89)",
              abs(rel_pair.reliability_a - 2 / 3) < 0.06 and abs(rel_pair.reliability_b - 8 / 9) < 0.06,
              f"({rel_pair.reliability_a:.2f}, {rel_pair.reliability_b:.2f})")
        ind_a1, ind_a2 = as_s(rng.normal(0, 1.4, n)), as_s(rng.normal(0, 1.4, n))
        ind_b1, ind_b2 = as_s(rng.normal(0, 1.1, n)), as_s(rng.normal(0, 1.1, n))
        rel_ind = m26.pairwise({"A|x": (ind_a1 + ind_a2) / 2, "B|x": (ind_b1 + ind_b2) / 2}, 100, 20, "induction_log2FC",
                               noise=({"A|x": ind_a1, "B|x": ind_b1}, {"A|x": ind_a2, "B|x": ind_b2})).iloc[0]
        check("independent halves (no signal): reliability 0, correction left empty, no inflated rho",
              rel_ind.reliability_a < 0.1 and (np.isnan(rel_ind.rho_disattenuated) or abs(rel_ind.rho_disattenuated) < 0.15),
              f"({rel_ind.reliability_a:.2f}, {rel_ind.rho_disattenuated})")

        print("yardstick summary (cross-species vs within-human ceiling and cross-stressor)")
        res_l = pd.DataFrame([
            dict(contrast_a="Human|A@30", contrast_b="Human|B@25", n_shared_orthologs=900, spearman_rho=0.6, ci_lo=.5, ci_hi=.7, same_organism=True),
            dict(contrast_a="Human|A@30", contrast_b="Dog|C@30", n_shared_orthologs=900, spearman_rho=0.3, ci_lo=.2, ci_hi=.4, same_organism=False)])
        res_c = pd.DataFrame([dict(contrast_a="Human|celastrol@40", contrast_b="Human|A@30", n_shared_orthologs=900,
                                   spearman_rho=0.5, ci_lo=.4, ci_hi=.6, same_organism=True)])
        ys = m26.yardstick_summary(res_l, res_c, {"Human|celastrol@40"}).iloc[0]
        check("rho 0.3 is 0.5 of the 0.6 ceiling and 0.6 of the 0.5 cross-stressor reference",
              abs(ys.rho_over_ceiling - 0.5) < 1e-9 and abs(ys.rho_over_cross_stressor - 0.6) < 1e-9)

        print("dual-normalization robustness table")
        m36 = load_script("gene_end_normalization.py")
        gid = [f"g{i}" for i in range(60)]
        lfc_a = np.r_[np.full(10, 3.0), np.linspace(-1, 1, 50)]                 # 10 chaperone-like genes induced
        spike_t = pd.DataFrame({"gene_id": gid, "gene_name": [f"HSP{i}" for i in range(10)] + [f"X{i}" for i in range(50)],
                                "log2FoldChange": lfc_a, "padj": np.r_[np.full(10, 1e-5), np.full(50, 0.5)],
                                "pvalue": np.r_[np.full(10, 1e-5), np.full(50, 0.5)], "dataset": "d",
                                "arm_label": "", "treated_timepoint_min": 30.0, "normalization": "spikein"})
        ge_ok = spike_t.assign(log2FoldChange=lfc_a - 0.4, normalization="gene_end")             # constant shift: ranks identical
        ge_flip = spike_t.assign(log2FoldChange=np.r_[np.full(10, -2.0), lfc_a[10:]], normalization="gene_end")
        panel = {"d": {f"HSP{i}" for i in range(10)}}
        r_ok = m36.robustness_table(spike_t, ge_ok, panel).iloc[0]
        r_bad = m36.robustness_table(spike_t, ge_flip, panel).iloc[0]
        check("constant normalization shift: rank agreement 1, chaperone direction kept",
              r_ok.rho_log2fc_between_normalizations > 0.999 and r_ok.hsp_direction_kept and r_ok.hsp_panel_n == 10)
        check("chaperone genes flipping to repressed under the other normalization are flagged",
              not r_bad.hsp_direction_kept and r_bad.hsp_median_log2fc_b < 0 < r_bad.hsp_median_log2fc_a)

        print("multimapper recount (fractional 1/NH assignment over tandem paralogs)")
        try:
            import pysam
        except ImportError:
            pysam = None
        if pysam is None:
            print("  [SKIP] pysam not installed")
        else:
            m39 = load_script("multimapper_recount.py")
            bam_dir = tmp / "bam39"
            bam_dir.mkdir()
            hdr = {"HD": {"VN": "1.5", "SO": "unsorted"}, "SQ": [{"SN": "chr1", "LN": 10000}]}
            raw = bam_dir / "raw.bam"
            with pysam.AlignmentFile(str(raw), "wb", header=hdr) as bf:
                def add(name, start, rev, nh, length=30):
                    r = pysam.AlignedSegment()
                    r.query_name, r.reference_id, r.reference_start = name, 0, start
                    r.query_sequence, r.cigartuples, r.mapping_quality = "A" * length, [(0, length)], 255
                    r.flag = 16 if rev else 0
                    r.set_tag("NH", nh)
                    bf.write(r)
                for i in range(20):                       # 20 reads shared by two identical paralogs: one hit in each
                    add(f"m{i}", 1100 + i, False, 2)
                    add(f"m{i}", 3100 + i, False, 2)
                for i in range(10):                       # antisense reads in G1: not counted
                    add(f"a{i}", 1200 + i, True, 1)
                for i in range(8):                        # unique reverse-strand reads in minus gene G3
                    add(f"u{i}", 5100 + i, True, 1)
                add("edge", 1990, False, 1)               # starts in G1, 3' end (2019) beyond it: not counted
            srt = bam_dir / "s.bam"
            pysam.sort("-o", str(srt), str(raw))
            pysam.index(str(srt))
            genes = pd.DataFrame({"gene_name": ["G1", "G2", "G3"], "chr": "chr1", "start": [1001, 3001, 5001],
                                  "end": [2000, 4000, 6000], "strand": ["+", "+", "-"]})
            cnt = m39.count_gene_3prime(srt, genes).set_index("gene_name")
            check("paralog reads split 1/NH: 10 in each copy, 20 over the pair (unique-only view sees 0)",
                  cnt.loc["G1", "frac_count"] == 10 and cnt.loc["G2", "frac_count"] == 10 and
                  cnt.loc[["G1", "G2"], "nh1_count"].sum() == 0 and cnt.loc["G1", "frac_count"] + cnt.loc["G2", "frac_count"] == 20)
            check("unique minus-strand gene counted once per read, antisense and out-of-gene 3' ends ignored",
                  cnt.loc["G3", "frac_count"] == 8 and cnt.loc["G3", "nh1_count"] == 8)
            lfc, per = m39.group_log2fc(pd.Series({"baseline_rep1": 10, "baseline_rep2": 10, "treated_rep1": 40, "treated_rep2": 40.0}),
                                        pd.Series(1.0, index=["baseline_rep1", "baseline_rep2", "treated_rep1", "treated_rep2"]),
                                        ["baseline_rep1", "baseline_rep2"], ["treated_rep1", "treated_rep2"])
            check("group log2FC = log2(40.5 / 10.5) with both replicate pairs reported", abs(lfc - np.log2(40.5 / 10.5)) < 1e-9 and len(per) == 2)

        print("per-replicate enhancer DE")
        if have_bam_tools:
            run("enhancer_de.py", *common_args, "--catalog-dir", tmp / "tables", "--dataset", "human_K562_TEST",
                "--regions-per-mb", "50", "--regions-per-mb", "100")
            e_all = pd.read_csv(out / "tables/human_K562_TEST/enhancer_de/enhancer_de_replicate_human_K562_TEST.tsv", sep="\t")
            e = e_all[(e_all.rule == "all") & (e_all.norm_variant == "primary")]
            gained = e[e.origin == "stressed_only"]
            rest = e[e.origin == "both"]
            check("planted induced regions significant up", len(gained) == 20 and ((gained.padj < 0.05) & (gained.log2FoldChange > 1)).mean() > 0.9,
                  f"({((gained.padj < 0.05) & (gained.log2FoldChange > 1)).mean():.0%} of {len(gained)})")
            check("unchanged regions: few false positives", (rest.padj < 0.05).mean() < 0.03, f"({(rest.padj < 0.05).mean():.1%})")
            top = e_all[(e_all.rule == "top50_per_mb") & (e_all.norm_variant == "primary")]
            check("fixed-density rule keeps the 50/Mb x 2 Mb = 100 highest pooled-count regions, including the planted induced ones",
                  len(top) == 100 and (top.origin == "stressed_only").sum() >= 18 and
                  set(e_all.rule) == {"all", "top50_per_mb", "top100_per_mb"}, f"({len(top)} regions, {(top.origin == 'stressed_only').sum()} induced)")
            stab = pd.read_csv(out / "tables/cross_species/enhancer_de/enhancer_direction_stability.tsv", sep="\t")
            check("planted gain is a stable direction under every rule", bool(stab.direction_stable.iloc[0]) and stab.classes.iloc[0] == "gain",
                  f"({stab.classes.iloc[0]})")
            m28 = load_script("enhancer_de.py")
            check("direction classes: gain / loss / mixed / none",
                  [m28.direction_class(300, 100), m28.direction_class(10, 90), m28.direction_class(50, 40), m28.direction_class(0, 0)] ==
                  ["gain", "loss", "mixed", "none"])
        else:
            print("  [SKIP] samtools/bedtools not found")

        print("pause position and clade-specific definition (planted pause at 40 nt)")
        mdir = out / "tables" / "human_K562_TEST" / "metagene_profile"
        mdir.mkdir(parents=True, exist_ok=True)
        mat = planted_pause_matrix("human", 600, 40, 6, seed=0)
        mat[:, 1500:] = 5.0                                   # gene body (2 * tss_window onward)
        mat[:, 750 + 100:1500] = 5.0
        common.atomic_savez_compressed(mdir / "matrices_human_K562_TEST_baseline_empirical.npz",
                                       gene_ids=np.array([f"G{k}" for k in range(600)], dtype=object),
                                       sense=mat, antisense=np.zeros((600, 750), np.float32))
        run("baseline_architecture.py", "--outdir", out, "--manifest-dir", tmp)
        ps = pd.read_csv(out / "tables/cross_species/baseline_architecture/baseline_architecture_summary.tsv", sep="\t")
        vih = ps[(ps.dataset == "human_K562_TEST") & (ps.definition == "vihervaara")].iloc[0]
        check("planted pause position (40 nt) recovered by the 50 nt maximum window", abs(vih.median_pause_pos_nt - 40) <= 4,
              f"({vih.median_pause_pos_nt:.1f})")
        check("animals: vihervaara is the primary definition, vera and fixed100_top50 are sensitivity rows",
              set(ps[(ps.dataset == "human_K562_TEST") & ps.primary].definition) == {"vihervaara"} and
              set(ps[ps.dataset == "human_K562_TEST"].definition) == {"vihervaara", "vera", "fixed100_top50"})

        print("gene body starts at +500 (animals): length-weighted raw nt and scaled bins")
        out_b = tmp / "out_body"
        mdir_b = out_b / "tables" / "dog_BODY_TEST" / "metagene_profile"
        mdir_b.mkdir(parents=True)
        sb = np.ones((200, 3500), np.float32)
        sb[:, 750:850] = 208.0                                # pause plateau, 50 nt window mean 208
        sb[:, 1250:1500] = 100.0                              # raw nt +500..+750 of the body
        common.atomic_savez_compressed(mdir_b / "matrices_dog_BODY_TEST_baseline_empirical.npz",
                                       gene_ids=np.array([f"B{k}" for k in range(200)], dtype=object),
                                       sense=sb, antisense=np.zeros((200, 750), np.float32))
        pd.DataFrame({"gene_id": [f"B{k}" for k in range(200)], "tss_annot": 10000, "promoter_tsn_pos": np.nan,
                      "cps_peak_pos": 12250}).to_csv(mdir_b / "gene_calls_dog_BODY_TEST_empirical.tsv", sep="\t", index=False)
        run("baseline_architecture.py", "--outdir", out_b, "--manifest-dir", tmp)
        bt = pd.read_csv(out_b / "tables/cross_species/baseline_architecture/baseline_architecture_summary.tsv", sep="\t").set_index("definition")
        check("weighted body = (250 nt x 100 + 1000 bins x 1) / 1250 = 20.8, so vihervaara PI = 10 (bins-only would give 208)",
              abs(bt.loc["vihervaara", "median_pausing_index"] - 10) < 0.5 and bt.loc["vihervaara", "body_start_nt"] == 500,
              f"({bt.loc['vihervaara', 'median_pausing_index']:.2f})")
        check("fixed100_top50 sensitivity keeps the scaled bins alone (PI 208, body starts +750)",
              abs(bt.loc["fixed100_top50", "median_pausing_index"] - 208) < 1 and bt.loc["fixed100_top50", "body_start_nt"] == 750)

        print("baseline architecture (planted pausing and divergence levels)")
        out31 = tmp / "out31"
        for i, (ds, org, P, A) in enumerate((("human_K562_TEST", "human", 20.0, 16.0), ("dog_TEST", "dog", 3.0, 0.3),
                                              ("mouse_TEST", "mouse", 1.5, 0.15))):
            sense, ant = planted_architecture_matrices(org, 600, P, 1.0, A, seed=40 + i)
            d31 = out31 / "tables" / ds / "metagene_profile"
            d31.mkdir(parents=True)
            common.atomic_savez_compressed(d31 / f"matrices_{ds}_baseline_empirical.npz",
                                           gene_ids=np.array([f"G{k}" for k in range(600)], dtype=object),
                                           sense=sense, antisense=ant)
        run("baseline_architecture.py", "--outdir", out31, "--manifest-dir", tmp)
        ba = pd.read_csv(out31 / "tables/cross_species/baseline_architecture/baseline_architecture_summary.tsv", sep="\t")
        ba = ba[ba.primary].set_index("dataset")
        check("log2 pausing index recovered (human 4.32, dog 1.58)",
              abs(ba.loc["human_K562_TEST", "median_log2_pausing_index"] - np.log2(20)) < 0.15 and
              abs(ba.loc["dog_TEST", "median_log2_pausing_index"] - np.log2(3)) < 0.15,
              f"({ba.loc['human_K562_TEST', 'median_log2_pausing_index']:.2f}, {ba.loc['dog_TEST', 'median_log2_pausing_index']:.2f})")
        check("divergence index recovered (human 1.86, dog 0.167)",
              abs(ba.loc["human_K562_TEST", "median_divergence_index"] / 1.86 - 1) < 0.15 and
              abs(ba.loc["dog_TEST", "median_divergence_index"] / 0.1667 - 1) < 0.15,
              f"({ba.loc['human_K562_TEST', 'median_divergence_index']:.2f}, {ba.loc['dog_TEST', 'median_divergence_index']:.3f})")
        check("share of genes with pausing index > 2 separates strong from weak pausing",
              ba.loc["human_K562_TEST", "frac_pausing_index_gt_2"] > 0.95 and ba.loc["mouse_TEST", "frac_pausing_index_gt_2"] < 0.05)

        print("resource benchmark (planted trace.txt)")
        m17 = load_script("pipeline_resources.py")
        check("17: memory units parse to GB", abs(m17._parse_memory_to_gb("512 MB") - 0.512) < 1e-9 and m17._parse_memory_to_gb("2 GB") == 2.0 and
              m17._parse_memory_to_gb("-") is None)
        check("17: durations parse to hours", abs(m17._parse_duration_to_hours("1h 3m 2s") - (3600 + 180 + 2) / 3600) < 1e-9 and
              abs(m17._parse_duration_to_hours("998ms") - 0.998 / 3600) < 1e-9)
        tdir = res / "human_K562_TEST/trace"
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "trace.txt").write_text(
            "task_id\tprocess\tpeak_rss\tduration\tcpus\n"
            "1\tALIGN\t4 GB\t2h\t8\n2\tALIGN\t6 GB\t1h\t8\n3\tCOUNT\t1 GB\t30m\t2\n")
        run("pipeline_resources.py", "--results-dir", res, "--outdir", out, env=env)
        t17 = next((out / "tables/cross_species/pipeline_resources").glob("*.tsv"))
        r17 = pd.read_csv(t17, sep="\t").iloc[0]
        check("17: summary from trace (3 tasks, peak 6 GB, 25 cpu-hours, top process ALIGN)",
              r17.n_tasks == 3 and r17.peak_rss_max_gb == 6 and abs(r17.total_cpu_time_hours - 25) < 1e-6 and r17.top_process == "ALIGN")

        print("replicate concordance audit")
        out22 = tmp / "out22"
        run("replicate_concordance.py", "--results-dir", res, "--outdir", out22, env=env)
        check("22: no reports yet -> clean exit, no table",
              not (out22 / "tables/cross_species/replicate_concordance/cohort_concordance_summary.tsv").exists())
        if have_bam_tools:
            mdir = res / "conc_TEST/02_alignments/_merged"
            mdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([
                {"condition": "no_heat_shock", "timepoint": 0, "samples": "no_heat_shock_0_rep1 no_heat_shock_0_rep2", "min_corr": 0.62, "method": "bin", "merged": "no_failed"},
                {"condition": "heat_shock", "timepoint": 30, "samples": "heat_shock_30_rep1 heat_shock_30_rep2", "min_corr": 0.98, "method": "bin", "merged": "yes"},
                {"condition": "solo", "timepoint": 5, "samples": "solo_5_rep1", "min_corr": np.nan, "method": "bin", "merged": "no_single"},
            ]).to_csv(mdir / "concordance_report.tsv", sep="\t", index=False)
            # planted discordance: 20 bins of 10 kb; bins 0-13 similar in both replicates, bins 14-19 signal in rep1 only
            rr = np.random.default_rng(22)
            n_common = rr.integers(20, 60, 14)
            for sid, per_bin in (("no_heat_shock_0_rep1", list(n_common) + [25] * 6),
                                 ("no_heat_shock_0_rep2", list(n_common) + [0] * 6)):
                adir = res / "conc_TEST/02_alignments" / sid
                adir.mkdir(parents=True, exist_ok=True)
                sam = ["@HD\tVN:1.6\tSO:coordinate", "@SQ\tSN:chr1\tLN:200000"]
                for b, n in enumerate(per_bin):
                    sam += [f"r{b}_{k}\t0\tchr1\t{b * 10000 + 100 + 10 * k}\t60\t50M\t*\t0\t0\t{'A' * 50}\t{'I' * 50}" for k in range(n)]
                (adir / f"{sid}.sam").write_text("\n".join(sam) + "\n")
                subprocess.run(["samtools", "view", "-b", "-o", str(adir / f"{sid}.bam"), str(adir / f"{sid}.sam")], check=True)
            run("replicate_concordance.py", "--results-dir", res, "--outdir", out22, env=env)
            t22 = out22 / "tables/cross_species/replicate_concordance"
            c22 = pd.read_csv(t22 / "cohort_concordance_summary.tsv", sep="\t")
            check("22: statuses FAIL / pass / single_replicate", dict(zip(c22.condition, c22.status)) ==
                  {"no_heat_shock": "FAIL", "heat_shock": "pass", "solo": "single_replicate"})
            g22 = pd.read_csv(t22 / "bin_level_diagnostics.tsv", sep="\t").iloc[0]
            check("22: recomputed diagnostic finds the 6 planted one-sided bins of 20 and a correlation below 0.9",
                  g22.n_bins == 20 and g22.n_one_sided_bins == 6 and g22.recomputed_pearson_log2 < 0.9,
                  f"({g22.n_one_sided_bins} of {g22.n_bins}, r={g22.recomputed_pearson_log2:.2f})")

        print("helpers with an empty panel (no panel symbol matches the annotation)")
        m07 = load_script("hsp_pausing.py")
        tbl = pd.DataFrame({"gene_id": ["g1", "g2"], "gene_name": ["a", "b"], "condition": ["c0", "c1"], "timepoint": [0, 30],
                            "replicate": [1, 1], "pi_len_norm": [1.0, 2.0], "body_count": [50, 50], "is_truncated": [0, 0]})
        med, used = m07.gated_gene_timepoint_medians(tbl, gene_ids={"nomatch"}, min_body_count=10)
        check("empty panel gives an empty trajectory, not a crash", med.empty and list(med.columns)[:2] == ["condition", "timepoint"] and used == {})

        print("heat shock element counting, odds ratio and matrix score (planted)")
        import importlib.util
        FS = ROOT / "scripts" / "4_enhancers"
        try:
            from pyfaidx import Fasta
            h8 = importlib.util.module_from_spec(importlib.util.spec_from_file_location("h8t", FS / "hse_sensitivity.py"))
            h8.__spec__.loader.exec_module(h8)
            h8c = importlib.util.module_from_spec(importlib.util.spec_from_file_location("h8ct", FS / "hse_adjusted.py"))
            h8c.__spec__.loader.exec_module(h8c)
            h8d = importlib.util.module_from_spec(importlib.util.spec_from_file_location("h8dt", FS / "hse_pwm.py"))
            h8d.__spec__.loader.exec_module(h8d)
            fa_path = tmp / "hse.fa"
            seq = ["C"] * 3000
            seq[500:513] = list("GAACCTTCAAGAA")          # three repeats at 500
            seq[1500:1508] = list("GAACCTTC")             # two repeats only at 1500
            fa_path.write_text(">chrT\n" + "".join(seq) + "\n")
            fa = Fasta(str(fa_path))
            loci = pd.DataFrame({"chr": ["chrT"] * 4, "pos": [510, 1510, 2500, 505]})
            three, two = h8.DEFS["three repeats"], h8.DEFS["two repeats"]
            check("three-repeat element found at 2 of 4 loci within 300 nt, two-repeat at 3 of 4 (planted)",
                  h8.count(fa, loci, three, 300) == (2, 4) and h8.count(fa, loci, two, 300) == (3, 4), f"({h8.count(fa, loci, three, 300)}, {h8.count(fa, loci, two, 300)})")
            orr, lo_, hi_ = h8c.woolf(20, 100, 10, 100)
            check("Woolf odds ratio 20/100 against 10/100 is 2.2 with an interval around it", abs(orr - (20.5 * 90.5) / (80.5 * 10.5)) < 1e-9 and lo_ < orr < hi_ and lo_ < 1.0 < hi_, f"({orr:.2f}, {lo_:.2f}-{hi_:.2f})")
            cnt = np.zeros((4, 8)) + 1.0
            for i, b in enumerate("ACGTACGT"):
                cnt[("ACGT").index(b), i] += 48
            lo_m = np.log2((cnt + 0.5) / (cnt + 0.5).sum(axis=0) / 0.25)
            lo_rc = lo_m[::-1, ::-1]
            s_fwd = h8d.best_score("TTTTACGTACGTTTTT", lo_m, lo_rc)
            s_rc = h8d.best_score("TTTTACGTACGTTTTT".translate(str.maketrans("ACGT", "TGCA"))[::-1], lo_m, lo_rc)
            s_bg = h8d.best_score("TTTTTTTTTTTTTTTT", lo_m, lo_rc)
            check("matrix score: motif and its reverse complement score alike and far above background",
                  abs(s_fwd - s_rc) < 1e-9 and s_fwd > s_bg + 5, f"({s_fwd:.1f}, {s_rc:.1f}, {s_bg:.1f})")
        except ImportError as exc:
            print(f"  [SKIP] pyfaidx not installed ({exc})")

        print("ortholog permutation null (planted correlation 0.6 and none)")
        od = tmp / "orth_perm"
        (od / "tables/cross_species/ortholog_conservation").mkdir(parents=True)
        g0 = np.random.default_rng(5).normal(size=1500)
        pd.DataFrame({"A": g0, "B": 0.6 * g0 + 0.8 * np.random.default_rng(6).normal(size=1500), "C": np.random.default_rng(7).normal(size=1500)},
                     index=[f"g{i}" for i in range(1500)]).to_csv(od / "tables/cross_species/ortholog_conservation/ortholog_lfc_matrix.tsv", sep="\t")
        run("ortholog_permutation_null.py", "--outdir", od)
        pn = pd.read_csv(next((od / "tables/cross_species").glob("ortholog_permutation_null/*.tsv")), sep="\t").set_index(["contrast_a", "contrast_b"])
        check("permutation null: planted 0.6 correlation far above the null, uncorrelated pair inside it, null mean ~0",
              pn.loc[("A", "B"), "rho_observed"] > 0.5 and pn.loc[("A", "B"), "p_perm"] < 0.01 and pn.loc[("A", "C"), "p_perm"] > 0.05 and abs(pn["rho_null_mean"]).max() < 0.02,
              f"({pn['rho_observed'].round(2).to_dict()})")
    finally:
        if keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    print("\nALL PASS" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
