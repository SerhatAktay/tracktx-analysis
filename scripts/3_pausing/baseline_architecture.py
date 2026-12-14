#!/usr/bin/env python3
"""baseline_architecture.py -- baseline pausing and divergent-transcription architecture of all datasets, with one pausing definition per clade.

Every dataset is scored with the same code. The definition that applies to its clade is the primary one; the others are reported as
sensitivity rows, never mixed.

Pausing definitions (sense 3' end signal per gene, from the matrices of metagene_profile.py)
  vihervaara  (primary for animals; Vihervaara 2017, Himanen 2022, 2025)
              pause = highest mean signal of any 50 nt window within -100..+400 nt of the TSS anchor; body = mean gene-body signal.
              Also gives the pause position (signal-weighted centre of that window, nt from the anchor).
  vera        (primary for plants; Lozano 2021 G3)
              pause = mean signal -100..+300 nt of the TSS anchor; body = mean gene-body signal.
  fixed100_top50  (sensitivity only)
              pause = mean of the first 100 nt; only the top half of genes by body signal. The gate makes n depend on depth.
Gene body: vihervaara starts +500 nt from the anchor, vera +300 nt. The matrices hold raw nt out to +tss_window (750; 375 in Drosophila)
and then a length-scaled body block (body_bins bins), so the body mean per nt is the length-weighted mean of the raw nt from the start
offset and the scaled bins. The body length comes from the gene_calls file of metagene_profile.py (|CPS - TSS| minus both flanks); a gene
without one, or a dataset without the file, falls back to the scaled bins alone (body then starts at +tss_window; the summary column
`body_start_nt` records which). Drosophila's start offset is clipped to its 375 nt window. The body ends cps_window (500 nt) before the CPS.
fixed100_top50 always uses the scaled bins alone.
Expressed gene = scaled-body signal > 0, the same set for every definition. The matrices hold normalised coverage, so a raw-read floor is
not possible here.

Divergence index (all expressed genes): antisense signal in the 250 nt upstream of the TSS / sense signal in the 250 nt downstream, the
hallmark of divergent initiation at mammalian promoters. The TSS metaplot is normalised to each dataset's mean gene-body level.

Caveats: GRO-seq (Arabidopsis) has lower resolution than PRO-seq; annotation quality and read depth differ by orders of magnitude, and the
single-sample plant datasets have noisier per-gene ratios. Read depth is not matched; the bootstrap interval covers gene sampling only.

Inputs: tables/<dataset>/metagene_profile/matrices_<dataset>_baseline_<variant>.npz (--tss-variant, default empirical, and the window flags
must match the metagene_profile.py run); --manifest-dir (optional, organism of each dataset).
Outputs
  tables/cross_species/baseline_architecture/baseline_architecture_summary.tsv (one row per dataset x definition; `primary` marks the clade's)
  tables/<dataset>/baseline_architecture/pausing_per_gene_<dataset>.tsv
  figures/cross_species/baseline_architecture/baseline_architecture.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
from style import apply_style, dataset_style, organism_color, resolve_windows, savefig, wrap_title, MAMMAL_WINDOW_DEFAULTS

WINDOWS = {k: MAMMAL_WINDOW_DEFAULTS[k] for k in ("tss_window", "cps_window")}
PLANTS = {"arabidopsis", "maize", "cassava", "rice"}
PRIMARY = {"plant": "vera", "animal": "vihervaara"}
PUBLISHED_FRAC_PI_GT2 = {("cassava", "vera"): 16605 / 24532}   # Lozano 2021 G3
N_BOOT = 200


def weighted_body(s, tss, body_bins, start, body_len):
    """Mean signal per nt of the gene body starting `start` nt from the anchor: raw nt
    [start, tss) of the matrix plus the scaled bins, each bin standing for body_len/body_bins nt.
    body_len = nt covered by the scaled bins (NaN or None -> scaled bins alone)."""
    bins = s[:, 2 * tss:2 * tss + body_bins].mean(axis=1)
    start = min(start, tss)
    if body_len is None or start >= tss:
        return bins
    raw = s[:, tss + start:2 * tss]
    n_raw = raw.shape[1]
    ok = np.isfinite(body_len) & (body_len > 0)
    bl = np.where(ok, body_len, 0.0)
    num = raw.sum(axis=1) + bins * bl
    return np.where(ok, num / (n_raw + bl), bins)


def gene_metrics(sense, anti, tss, body_bins, div_window, body_len=None, win=50, vih_lo=100, vih_hi=400, vera_hi=300,
                 vih_body=500, vera_body=300):
    """Per-gene pausing under every definition plus the divergence index and the
    vihervaara pause position. All arrays are over every gene in the matrix.
    sense columns [0, 2*tss) are raw nt around the anchor (column `tss` = the anchor)."""
    s = np.nan_to_num(sense.astype(float))
    lo = tss - min(vih_lo, tss)
    hi = tss + min(vih_hi, tss)
    region = s[:, lo:hi]
    body = s[:, 2 * tss:2 * tss + body_bins].mean(axis=1)
    body_vih = weighted_body(s, tss, body_bins, vih_body, body_len)
    body_vera = weighted_body(s, tss, body_bins, vera_body, body_len)
    cs = np.concatenate([np.zeros((len(s), 1)), np.cumsum(region, axis=1)], axis=1)
    sums = cs[:, win:] - cs[:, :-win]                       # sum of every `win`-nt window
    start = sums.argmax(axis=1)
    best = sums.max(axis=1) / win
    pos = np.arange(win)[None, :]
    wvals = np.take_along_axis(region, start[:, None] + pos, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        centre = (wvals * pos).sum(axis=1) / wvals.sum(axis=1)
    pause_pos = start + centre - (tss - lo)                  # nt from the anchor
    vera = s[:, lo:tss + min(vera_hi, tss)].mean(axis=1)
    fixed100 = s[:, tss:tss + min(100, tss)].mean(axis=1)
    near_sense = s[:, tss:tss + min(div_window, tss)].mean(axis=1)
    near_anti = np.nan_to_num(anti.astype(float))[:, -min(div_window, tss):].mean(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        div = np.where(near_sense > 0, near_anti / near_sense, np.nan)
    return {"body": body, "body_vihervaara": body_vih, "body_vera": body_vera, "body_fixed100": body,
            "vihervaara": best, "vera": vera, "fixed100": fixed100, "pause_pos": pause_pos, "div": div}


def definition_rows(m, top_fraction):
    """{definition: (boolean gene mask, PI array over the mask)}."""
    exp = m["body"] > 0
    top = exp.copy()
    if top.any():
        top &= m["body"] >= np.quantile(m["body"][exp], 1 - top_fraction)
    masks = {"vihervaara": exp, "vera": exp, "fixed100_top50": top}
    pause = {"vihervaara": m["vihervaara"], "vera": m["vera"], "fixed100_top50": m["fixed100"]}
    return {d: (mask, pause[d][mask] / m["body_" + ("fixed100" if d.startswith("fixed100") else d)][mask])
            for d, mask in masks.items()}


def boot_median_ci(x, rng, n_boot=N_BOOT):
    if len(x) < 2:
        return np.nan, np.nan
    meds = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def smooth(v, w):
    return np.convolve(np.pad(v, (w // 2, w // 2), mode="edge"), np.ones(w) / w, mode="valid")[:len(v)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    ap.add_argument("--manifest-dir", default=None)
    ap.add_argument("--dataset", action="append", default=None)
    ap.add_argument("--tss-variant", choices=["annotated", "empirical"], default="empirical")
    ap.add_argument("--div-window", type=int, default=250)
    ap.add_argument("--top-fraction", type=float, default=0.5, help="gate of the fixed100_top50 sensitivity row only")
    ap.add_argument("--min-genes", type=int, default=100)
    ap.add_argument("--smooth-window", type=int, default=15)
    ap.add_argument("--profile-half-width", type=int, default=500)
    ap.add_argument("--tss-window", type=int, default=None)
    ap.add_argument("--cps-window", type=int, default=None)
    ap.add_argument("--body-bins", type=int, default=1000)
    args = ap.parse_args()

    apply_style()
    rng = np.random.default_rng(0)
    outdir = Path(args.outdir)
    manifest = common.load_datasets_manifest(args.manifest_dir) if args.manifest_dir else None
    found = sorted(outdir.glob(f"tables/*/metagene_profile/matrices_*_baseline_{args.tss_variant}.npz"))
    summary, primary_pi, profiles, div_by_ds = [], {}, {}, {}
    for path in found:
        ds = path.parent.parent.name
        if args.dataset and ds not in args.dataset:
            continue
        row = common.manifest_row(manifest, ds) if manifest is not None else None
        organism = row["organism"] if row is not None and pd.notna(row["organism"]) else ds.split("_")[0].lower()
        clade = "plant" if organism in PLANTS else "animal"
        a = resolve_windows(args, organism, WINDOWS)
        width = 2 * a.tss_window + args.body_bins + 2 * a.cps_window
        z = common.safe_load_npz(path)
        if z is None or z["sense"].shape[1] != width:
            print(f"[warn] {ds}: matrix width mismatch (expected {width}); pass the window flags used for metagene_profile.py. Skipped.")
            continue
        tss = a.tss_window
        calls_path = path.parent / f"gene_calls_{ds}_{args.tss_variant}.tsv"
        body_len = None
        if calls_path.exists():
            gc = pd.read_csv(calls_path, sep="\t").drop_duplicates("gene_id").set_index("gene_id")
            anchor = gc["promoter_tsn_pos"].where(gc["promoter_tsn_pos"].notna() & (args.tss_variant == "empirical"), gc["tss_annot"])
            blen = (gc["cps_peak_pos"] - anchor).abs() - a.tss_window - a.cps_window
            body_len = pd.Series(z["gene_ids"]).map(blen).to_numpy(dtype=float)
        m = gene_metrics(z["sense"], z["antisense"], tss, args.body_bins, args.div_window, body_len)
        exp = m["body"] > 0
        n_exp = int(exp.sum())
        if n_exp < args.min_genes:
            print(f"[skip] {ds}: only {n_exp} expressed genes (< {args.min_genes})")
            continue
        defs = definition_rows(m, args.top_fraction)
        region = {"vihervaara": f"-{min(100, tss)}..+{min(400, tss)}, 50 nt max", "vera": f"-{min(100, tss)}..+{min(300, tss)}, mean",
                  "fixed100_top50": f"0..+{min(100, tss)}, mean, top half by body"}
        for d, (mask, pi) in defs.items():
            lpi = np.log2(pi[pi > 0])
            lo_ci, hi_ci = boot_median_ci(lpi, rng)
            div = m["div"][mask]
            div = div[np.isfinite(div)]
            summary.append({
                "dataset": ds, "organism": organism, "clade": clade, "definition": d,
                "primary": d == PRIMARY[clade], "n_expressed": int(mask.sum()), "n_paused": int((pi > 0).sum()),
                "median_pausing_index": float(np.median(pi)) if len(pi) else np.nan,
                "median_log2_pausing_index": float(np.median(lpi)) if len(lpi) else np.nan,
                "log2_pi_ci95_low": lo_ci, "log2_pi_ci95_high": hi_ci,
                "frac_pausing_index_gt_2": float((pi > 2).mean()) if len(pi) else np.nan,
                "frac_pausing_index_gt_3": float((pi > 3).mean()) if len(pi) else np.nan,
                "published_frac_pi_gt2": PUBLISHED_FRAC_PI_GT2.get((organism, d), np.nan),
                "body_start_nt": int(tss if (body_len is None or d.startswith("fixed100")) else min(500 if d == "vihervaara" else 300, tss)),
                "median_pause_pos_nt": float(np.nanmedian(m["pause_pos"][mask])) if d == "vihervaara" else np.nan,
                "median_divergence_index": float(np.median(div)) if len(div) else np.nan,
                "frac_zero_antisense": float((div == 0).mean()) if len(div) else np.nan,
                # share of genes with any antisense signal / with antisense at least 10% of the sense signal: the median index is
                # exactly 0 whenever more than half of the genes have no antisense signal (Arabidopsis 83%), so it hides the rest
                "frac_antisense_detected": float((div > 0).mean()) if len(div) else np.nan,
                "frac_antisense_ge_10pct": float((div >= 0.1).mean()) if len(div) else np.nan,
                "pause_region_nt": region[d]})
        pi_p = defs[PRIMARY[clade]][1]
        primary_pi[ds] = (organism, pi_p[pi_p > 0])
        dv = m["div"][exp]
        div_by_ds[ds] = (organism, dv[np.isfinite(dv)])
        _, dtab = common.script_output_dirs(outdir, "baseline_architecture", ds)
        common.atomic_write_csv(pd.DataFrame({
            "gene_id": np.asarray(z["gene_ids"])[exp], "body_signal": m["body"][exp],
            "pi_vihervaara": defs["vihervaara"][1], "pi_vera": defs["vera"][1],
            "pause_pos_nt": m["pause_pos"][exp]}), dtab / f"pausing_per_gene_{ds}.tsv", sep="\t")
        body_mean = z["sense"][exp, 2 * tss:2 * tss + args.body_bins].astype(float).mean()
        w = min(args.profile_half_width, tss)
        profiles[ds] = (organism, np.arange(-w, w),
                        smooth(z["sense"][exp, tss - w:tss + w].astype(float).mean(axis=0) / body_mean, args.smooth_window),
                        np.arange(-w, 0),
                        smooth(z["antisense"][exp, -w:].astype(float).mean(axis=0) / body_mean, args.smooth_window))
        print(f"[ok] {ds} ({organism}, {clade}): {n_exp} expressed genes, primary definition {PRIMARY[clade]}")

    if not summary:
        print(f"[done] no baseline matrices found under {outdir}/tables (run metagene_profile.py first)")
        return
    figdir, tabdir = common.script_output_dirs(outdir, "baseline_architecture")
    df = pd.DataFrame(summary)
    common.atomic_write_csv(df, tabdir / "baseline_architecture_summary.tsv", sep="\t")
    print(df[df.primary].round(3).to_string(index=False))

    order = sorted(primary_pi, key=lambda d: (primary_pi[d][0], d))
    fig, axes = plt.subplots(1, 3, figsize=(15, max(3.6, 0.42 * len(order) + 1.6)),
                             gridspec_kw={"width_ratios": [1, 1, 1.3]})
    for ax, src, xl in ((axes[0], primary_pi, "log2 pausing index (primary definition of the clade)"),
                        (axes[1], div_by_ds, "log2 divergence index (upstream antisense / downstream sense)")):
        data = [np.log2(src[d][1][src[d][1] > 0]) for d in order]
        bp = ax.boxplot(data, vert=False, showfliers=False, patch_artist=True)
        for patch, d in zip(bp["boxes"], order):
            patch.set_facecolor(organism_color(src[d][0]))
            patch.set_alpha(0.75)
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels([dataset_style(d)["label"] for d in order] if ax is axes[0] else [""] * len(order))
        ax.set_xlabel(xl, fontsize=8)
    for d in order:
        org, xs, sp, xa, ap_ = profiles[d]
        axes[2].plot(xs, sp, color=organism_color(org), lw=1.1, label=dataset_style(d)["label"])
        axes[2].plot(xa, ap_, color=organism_color(org), lw=1.1, ls="--")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("position relative to TSS anchor (nt); dashed = upstream antisense")
    axes[2].set_ylabel("signal / mean gene-body signal")
    axes[2].legend(fontsize=6, frameon=False)
    fig.suptitle(wrap_title("Baseline pausing and divergent transcription (pausing: Vihervaara 50 nt maximum for animals, "
                            "Lozano -100..+300 mean for plants; depth not matched)"), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    savefig(fig, figdir / "baseline_architecture.png")
    plt.close(fig)
    print(f"Done. Tables in {tabdir}")


if __name__ == "__main__":
    main()
