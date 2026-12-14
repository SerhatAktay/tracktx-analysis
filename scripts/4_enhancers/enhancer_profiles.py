#!/usr/bin/env python3
"""
enhancer_profiles.py -- enhancer metaprofiles, heat maps and the heat shock element, per organism.

Enhancers are the pipeline's own divergent-transcription calls. Two sets:
  baseline set   the calls at baseline at least 1 kb from every TSS, intragenic calls kept (ana.load_enh), every organism
  response set   the pipeline's enhancer table with replicates (union of baseline and stressed calls), with DESeq2
                 class: induced / repressed (p < 0.05, fold change > 1.25 / < 0.8) or unchanged (p > 0.5, fold change 0.8-1.25), as Himanen et al. 2025
Profiles are the normalised 3' end signal in 20-nt bins, +/-2 kb from the centre of the call, plus strand above the
axis and minus strand below (a divergent pair puts the plus strand to the right of the centre).

Heat shock element (HSE): occurrence of three inverted repeats GAAnnTTCnnGAA / TTCnnGAAnnTTC on either strand, as the
probability that a locus has the start of an HSE in a 20-nt bin, +/-500 nt from the +1 nt of promoters or the centre of
enhancers, for induced against unchanged loci.

Figures (figures/enhancers/): Enhancers_baseline, Enhancers_response, Enhancers_heatmaps_<species>
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ana
import common

EDGES = ana.ENH_EDGES
X = ana.centers(EDGES)
HSE = re.compile(r"(?=(GAA..TTC..GAA|TTC..GAA..TTC))")
COMP = str.maketrans("ACGT", "TGCA")


def region_matrix(ds, cond, reg):
    """(pos, neg) matrices, rows = regions in the order of reg, columns = bins around each centre."""
    sigs = ana.open_condition(ds, cond)
    n = len(reg)
    out = {k: np.full((n, len(EDGES) - 1), np.nan, np.float32) for k in ("pos", "neg")}
    centre = ((reg.start.to_numpy() + reg.end.to_numpy()) // 2).astype(np.int64)
    for chrom, cg in reg.groupby("chr", sort=False):
        idx = cg.index.to_numpy()
        e = centre[idx, None] + EDGES[None, :]
        for k in ("pos", "neg"):
            out[k][idx] = sigs[k].genome_bins(chrom, e)
    for s in sigs.values():
        s.close()
    return out["pos"], out["neg"]


def enhancer_sets(s):
    ds = s["dataset"]
    calls = ana.load_enh(ds)
    base = calls[["chr", "start", "end"]].drop_duplicates().reset_index(drop=True)
    resp = None
    e = ana.enhancer_de(ds, ana.hs_minutes(s)) if s["treated"] else None
    if e is not None:
        e = e.dropna(subset=["pvalue"]).rename(columns={"chrom": "chr"}).reset_index(drop=True)
        e["cls"] = ana.classify(e.pvalue, e.log2FoldChange)
        e = e[~e["chr"].map(ana.skip_chrom)].reset_index(drop=True)
        e = e[ana.enhancer_mask(ds, e)].reset_index(drop=True)     # >= 1 kb from every TSS, intragenic calls kept
        cl, _ = ana.gene_classes(ds, ana.hs_minutes(s))
        e = e[(ana.host_gene_class(ds, e, cl) == "none").to_numpy()].reset_index(drop=True)      # response analyses: not inside a responding gene
        resp = e[["chr", "start", "end", "cls", "log2FoldChange", "baseMean"]]
    return base, resp


def build_cache(s):
    ds = s["dataset"]
    f = ana.DATA / ds / "enh_mat.npz"
    base, resp = enhancer_sets(s)
    ids = {k: np.array([f"{r.chr}:{r.start}-{r.end}" for r in x.itertuples()]) for k, x in (("base_id", base), ("resp_id", resp)) if x is not None}
    inputs = [ana.RES / ds / "05_normalized_tracks" / c for c in (s["baseline"], s.get("treated")) if c]
    if common.is_fresh(f, *inputs):
        out = dict(np.load(f, allow_pickle=True))
        if all(k in out and np.array_equal(out[k], v) for k, v in ids.items()):     # same regions, same tracks
            if resp is not None:
                out["resp_cls"] = resp.cls.to_numpy().astype(str)     # the signal is cached, the class rule is not
            return out
        print("  region set changed, recomputing", flush=True)
    p, n = region_matrix(ds, s["baseline"], base)
    out = dict(base_bp=p, base_bn=n, **ids)
    if resp is not None:
        p0, n0 = region_matrix(ds, s["baseline"], resp)
        p1, n1 = region_matrix(ds, s["treated"], resp)
        out.update(resp_b_pos=p0, resp_b_neg=n0, resp_s_pos=p1, resp_s_neg=n1, resp_cls=resp.cls.to_numpy().astype(str))
    tmp = ana.DATA / ds / "enh_mat.tmp.npz"
    np.savez_compressed(tmp, **out)
    tmp.replace(f)
    return out


def hse_curve(fa, loci, w=500, step=20):
    """Probability per bin that a locus has an HSE start. loci: DataFrame chr, pos, strand."""
    nb = (2 * w) // step
    hit, tot = np.zeros(nb), 0
    for r in loci.itertuples():
        lo = int(r.pos) - w
        if lo < 0 or r.chr not in fa:
            continue
        sq = str(fa[r.chr][lo:int(r.pos) + w]).upper()
        if len(sq) != 2 * w:
            continue
        if r.strand == "-":
            sq = sq.translate(COMP)[::-1]
        tot += 1
        bins = {m.start() // step for m in HSE.finditer(sq)}
        for b in bins:
            if b < nb:
                hit[b] += 1
    return (hit / max(tot, 1)), tot


def hse_count(fa, loci, w=300):
    """(loci with at least one HSE within +/-w nt of the anchor, loci examined). loci: chr, pos, strand."""
    hit = tot = 0
    for r in loci.itertuples():
        lo = int(r.pos) - w
        if lo < 0 or r.chr not in fa:
            continue
        sq = str(fa[r.chr][lo:int(r.pos) + w]).upper()
        if len(sq) != 2 * w:
            continue
        tot += 1
        hit += bool(HSE.search(sq))
    return hit, tot


def smooth3(a):
    return np.convolve(a, np.ones(3) / 3, "same")


def profile(ax, pos, neg, color, n_boot=60):
    for m, sgn in ((pos, 1), (neg, -1)):
        mean, lo, hi, n = ana.mean_ci(m, n_boot=n_boot)
        ax.fill_between(X / 1000, sgn * smooth3(lo), sgn * smooth3(hi), color=color, alpha=0.25, lw=0)
        ax.plot(X / 1000, sgn * smooth3(mean), color=color, lw=0.9)
    return pos.shape[0]


MIN_FRAC = 0.25     # loci with less than this fraction of the median locus total are dropped as noise (same rule in every species)


def cap_loci(*mats):
    """Give every locus the same weight: each locus is divided by its total signal over all matrices (baseline and heat shock share the
    factor, so their ratio is kept), after dropping loci with almost no signal. A few strong loci, often unannotated genes, would
    otherwise set the whole class average. Returns the matrices of the kept loci."""
    tot = sum(np.nan_to_num(m).sum(axis=1) for m in mats)
    keep = tot >= MIN_FRAC * np.median(tot)
    return [m[keep] / tot[keep, None] for m in mats]


def fig_baseline(sams, caches):
    n = len(sams)
    ncol = 4
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.4, 1.5 * nrow + 0.4), sharex=True, gridspec_kw={"wspace": 0.75, "hspace": 0.8})
    axes = np.atleast_2d(axes)
    for ax, s in zip(axes.ravel(), sams):
        c = caches[s["species"]]
        n_loci = profile(ax, *cap_loci(c["base_bp"], c["base_bn"]), ana.NHS)
        ax.axhline(0, color="k", lw=0.4)
        ax.axvline(0, color="#999", lw=0.5, ls=":")
        ax.set_title(f"{s['label']}\nn = {n_loci:,}", fontsize=7.5, loc="left")
        ax.set_xlim(-1.5, 1.5)
        ax.set_xticks([-1, 0, 1])
        ax.set_xlabel("from centre (kb)", fontsize=7)
        ax.tick_params(labelsize=6.5)
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    for r in range(nrow):
        axes[r, 0].set_ylabel("engaged Pol II\n(share of locus signal)", fontsize=7)
    ana.panel_label(axes[0, 0], "A", -0.7)
    ana.save(fig, "Enhancers_baseline", "enhancers")
    plt.close(fig)


def fig_response(sams, caches, name="Enhancers_response", min_n=50):
    """Enhancers that go up or down with heat shock: baseline black, heat shock red, + strand above, - strand below."""
    n = len(sams)
    fig, axes = plt.subplots(2, n, figsize=(7.2, 3.3), gridspec_kw={"hspace": 0.85, "wspace": 0.85})
    for j, s in enumerate(sams):
        c = caches[s["species"]]
        for i, cls in enumerate(("induced", "repressed")):
            ax = axes[i, j]
            r = (c["resp_cls"] == cls) if "resp_cls" in c else np.zeros(0, bool)
            if r.sum() < min_n:
                ax.text(0.5, 0.5, f"{cls}:\nonly {int(r.sum())}\nenhancers", ha="center", va="center", transform=ax.transAxes, fontsize=6, color="#777")
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(s["label"], fontsize=6.5, loc="left", pad=8)
                continue
            bp, bn, sp, sn = cap_loci(c["resp_b_pos"][r], c["resp_b_neg"][r], c["resp_s_pos"][r], c["resp_s_neg"][r])
            profile(ax, bp, bn, ana.NHS)
            profile(ax, sp, sn, ana.HS)
            ax.axhline(0, color="k", lw=0.4)
            ax.set_xlim(-1.5, 1.5)
            ax.set_title((s["label"] + "\n" if i == 0 else "") + f"{cls}, n = {bp.shape[0]:,}", fontsize=6.2, loc="left",
                         color=ana.CLASS_COLORS[cls] if i else "black")
            ax.set_xlabel("from the enhancer centre (kb)", fontsize=6)
            ax.tick_params(labelsize=5.5)
            if j == 0:
                ax.set_ylabel("engaged Pol II\n(share of locus signal)")
    lx = -0.8 * max(1, n / 3)  # panels narrow with more columns, so the letters move out with them
    ana.panel_label(axes[0, 0], "B", lx)
    ana.panel_label(axes[1, 0], "C", lx)
    ana.save(fig, name, "enhancers")
    plt.close(fig)


def fmt_p(p):
    """P value as text: plain for P >= 0.01, mathtext power of ten below."""
    if p >= 0.01:
        return f"{p:.2f}".rstrip("0").rstrip(".") if p < 0.995 else "1"
    e = int(np.floor(np.log10(p)))
    return r"$%d\times10^{%d}$" % (round(p / 10 ** e), e)


def fig_hse(sams, caches, fas):
    """Heat shock element (HSF binding site): share of loci with an HSE within 300 nt, induced against unchanged."""
    from scipy.stats import fisher_exact
    n = len(sams)
    fig, axes = plt.subplots(2, n, figsize=(7.4, 3.5), gridspec_kw={"hspace": 0.95, "wspace": 0.8})
    for j, s in enumerate(sams):
        fa = fas[s["species"]]
        for i, (what, loci_ind, loci_un) in enumerate(hse_sets(s, caches)):
            ax = axes[i, j]
            res = []
            for loci in (loci_un, loci_ind):
                if len(loci) < 15:
                    res.append((np.nan, 0, 0))
                    continue
                k, tot = hse_count(fa, loci)
                res.append((k / max(tot, 1) * 100, k, tot))
            vals = [r[0] if np.isfinite(r[0]) else 0 for r in res]
            ax.bar([0, 1], vals, color=[ana.CLASS_COLORS["unchanged"], ana.CLASS_COLORS["induced"]], width=0.7)
            for x, r, v in zip([0, 1], res, vals):
                ax.text(x, v, f"{v:.1f}%" if np.isfinite(r[0]) else "n < 15", ha="center", va="bottom", fontsize=6)
            title = (s["label"] + "\n" if i == 0 else "") + f"{what}"
            if all(np.isfinite(r[0]) for r in res):
                p = fisher_exact([[res[1][1], res[1][2] - res[1][1]], [res[0][1], res[0][2] - res[0][1]]])[1]
                title += ", P = " + fmt_p(p)
            ax.set_title(title, fontsize=6, loc="left")
            ax.set_xticks([0, 1])
            ax.set_xticklabels([f"unchanged\nn = {res[0][2]:,}", f"induced\nn = {res[1][2]:,}"], fontsize=5.6, linespacing=1.15)
            ax.set_ylim(0, max(vals + [1]) * 1.5)
            ax.tick_params(labelsize=5.5)
            if j == 0:
                ax.set_ylabel("loci with a heat shock\nelement within 300 nt (%)", fontsize=6)
    ana.panel_label(axes[0, 0], "A", -0.75)
    ana.panel_label(axes[1, 0], "B", -0.75)
    ana.save(fig, "Motif_HSE", "enhancers")
    plt.close(fig)


def hse_sets(s, caches):
    """[(label, induced loci, unchanged loci)] for enhancers and promoters; loci have chr, pos, strand."""
    ds = s["dataset"]
    out = []
    c = caches[s["species"]]
    if "resp_cls" in c:
        _, resp = enhancer_sets(s)
        ctr = pd.DataFrame({"chr": resp["chr"], "pos": (resp.start + resp.end) // 2, "strand": "+", "cls": resp.cls})
        out.append(("enhancers", ctr[ctr.cls == "induced"], ctr[ctr.cls == "unchanged"]))
    g, _ = ana.load(s)
    g = g[~g.outlier]                       # same exclusion as hse_adjusted
    pr = pd.DataFrame({"chr": g["chr"], "pos": np.where(g.tsn.notna(), g.tsn, g.tss), "strand": g.strand, "cls": g.cls})
    pr = pr[g.has_tsn.to_numpy()] if g.has_tsn.mean() > 0.3 else pr
    ind, un = pr[pr.cls == "induced"], pr[pr.cls == "unchanged"]
    out.append(("promoters", ind, un))
    return out


def fig_heatmaps(s, c):
    if "resp_cls" not in c:
        return
    r = np.flatnonzero(c["resp_cls"] == "induced")
    if len(r) < 20:
        return
    tot = np.nan_to_num(c["resp_b_pos"][r]).sum(axis=1) + np.nan_to_num(c["resp_b_neg"][r]).sum(axis=1) \
        + np.nan_to_num(c["resp_s_pos"][r]).sum(axis=1) + np.nan_to_num(c["resp_s_neg"][r]).sum(axis=1)
    order = r[np.argsort(-tot)][:300]
    sel = (X >= -1000) & (X <= 1000)
    def rebin(m):
        """Sum of both strands, 20-nt bins pooled to 60 nt and smoothed over three bins, so single reads do not dominate a row."""
        m = np.nan_to_num(m)[:, sel]
        k = m.shape[1] // 3 * 3
        m = m[:, :k].reshape(m.shape[0], -1, 3).mean(axis=2)
        return np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, "same"), 1, m)
    A = rebin(c["resp_b_pos"][order] + c["resp_b_neg"][order])
    B = rebin(c["resp_s_pos"][order] + c["resp_s_neg"][order])
    pos = np.concatenate([A[A > 0], B[B > 0]])
    from matplotlib.colors import LogNorm
    norm = LogNorm(vmin=np.percentile(pos, 5), vmax=np.percentile(pos, 99.5))
    eps = np.percentile(pos, 5)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), gridspec_kw={"wspace": 0.12})
    for ax, M, t, cm, kw in ((axes[0], A, "baseline", "Greys", dict(norm=norm)), (axes[1], B, "heat shock", "Greys", dict(norm=norm)),
                             (axes[2], np.log2((B + eps) / (A + eps)), "log2 HS / baseline", "RdBu_r", dict(vmin=-3, vmax=3))):
        im = ax.imshow(np.maximum(M, 1e-12) if "norm" in kw else M, aspect="auto", cmap=cm, interpolation="nearest",
                       extent=(-1, 1, len(order), 0), **kw)
        ax.set_title(t, fontsize=6.5)
        ax.set_xlabel("from centre (kb)")
        ax.set_yticks([])
    plt.colorbar(im, ax=axes[2], fraction=0.05, pad=0.03)
    axes[0].set_ylabel(f"induced enhancers (n = {len(r):,}; strongest {len(order)} shown; both strands summed)", color=ana.CLASS_COLORS["induced"])
    fig.suptitle(s["label"], fontsize=8, x=0.1, ha="left")
    ana.save(fig, f"Enhancers_heatmaps_{s['species']}", "enhancers")
    plt.close(fig)


def main():
    ana.apply_style()
    from pyfaidx import Fasta
    sams = [s for s in ana.samples() if ana.DATA.joinpath(s["dataset"], "calls_enh.tsv.gz").exists()]
    caches, fas = {}, {}
    for s in sams:
        print("enhancer matrices", s["species"], flush=True)
        caches[s["species"]] = build_cache(s)
        build, _ = ana.genes_for(s["dataset"])
        fas[s["species"]] = Fasta(str(ana.fasta_for(s["dataset"], build)))
    fig_baseline(sams, caches)
    hs = [s for s in sams if s["treated"] and ana.ready(s)]
    if hs:
        fig_response([s for s in hs if s["species"] in ("human", "mouse", "dog")], caches)          # main figure: the mammals
        fig_response(hs, caches, "Enhancers_response_all")                                             # supplement: every dataset
        fig_hse(hs, caches, fas)
        for s in hs:
            fig_heatmaps(s, caches[s["species"]])


if __name__ == "__main__":
    main()
