"""
ana.py -- shared code for the ANALYSIS figure scripts.

Reads TrackTx results read-only (RES, from $TRACKTX_RESULTS) and the shared library in lib/ (gene catalog, cohort samples).
Writes only under results/ (figure_data/, figures/).

Everything is oriented in transcript coordinates: position 0 is the anchor nucleotide, positive is
downstream. Signal is |value| of the 3' end bigWig (the active site of Pol II in PRO-seq), summed
exactly over bins with prefix integrals of each chromosome's step intervals, so a whole chromosome
is read once and any number of windows are binned without further disk access.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(os.environ.get("TRACKTX_RESULTS", "TRACKTX_RESULTS_NOT_SET"))        # TrackTx results folder: one sub-folder per dataset
TT = Path(__file__).resolve().parents[2]         # repository root (lib/, config/, scripts/)
TRACKTX = RES.parent                             # TrackTx checkout (assets/annotation/...)
OUT = TT / "results"
DATA, FIG = OUT / "figure_data", OUT / "figures" / "profiles"
sys.path.insert(0, str(TT / "scripts" / "lib"))
import cohort_samples  # noqa: E402  (pipeline library, read-only)
from tracks import ENH_MIN_TSS, far_from_starts, transcript_starts, find_genome_build_dir, is_scaffold_chrom, load_gene_catalog, resolve_fasta_path  # noqa: E402

# --- matrix windows (transcript coordinates, see scripts/matrices.py) -------------------------
P5E = np.arange(-1000, 2001, 5.0)            # promoter window around the +1 nt, 5-nt bins
P1E = np.arange(-50, 201, 1.0)               # nucleotide-resolution window around the +1 nt
NBODY, BODY_START, BODY_END_OFF = 100, 1000, -500   # scaled body: +1000 nt to 500 nt before the annotated TES
# nt-resolution promoter window of the metaprofile ends here, then the body is scaled to the gene (to 500 nt before the TES).
# Chosen where the sense pause-decay tail is within ~10% of its plateau (see metaprofiles.py); mammals decay slowest.
NT_END = {"human": 2000, "mouse": 2000, "dog": 2000, "drosophila": 1000, "arabidopsis": 500, "maize": 750, "cassava": 1500, "rice": 1000}
MIN_BODY = 1000                                       # shortest scaled body (nt) that still gives 100 bins of >= 10 nt
ENH_EDGES = np.arange(-2000, 2001, 20.0)    # enhancer matrices (08 writes them), nt from the centre of the call
CE = np.arange(-1000, 6001, 25.0)            # annotated TES window incl. termination, 25-nt bins


def centers(edges):
    return (edges[:-1] + edges[1:]) / 2


# --- colours: conditions are fixed everywhere (as in the Vihervaara / Lis figures) --------------
NHS, HS = "#000000", "#e41a1c"
PLUS, MINUS = "#e41a1c", "#377eb8"                       # strand colours of tracks
CLASS_COLORS = {"induced": "#e41a1c", "repressed": "#377eb8", "unchanged": "#808080"}
SPECIES_ORDER = ["human", "mouse", "dog", "drosophila", "arabidopsis", "maize", "cassava", "rice"]
SPECIES_LABEL = {"human": "Human K562", "mouse": "Mouse MEF", "dog": "Dog DH82", "drosophila": "Drosophila S2R+",
                 "arabidopsis": "Arabidopsis", "maize": "Maize", "cassava": "Cassava", "rice": "Rice"}
HS_SPECIES = ["human", "mouse", "dog", "drosophila", "arabidopsis"]
ORGANELLE = ("M", "MT", "Mt", "Pt", "C", "Pltd", "Mito", "chrM", "chrMT")


def bar_titles():
    """Panel titles in bold (titles that set a colour or a box keep their own look)."""
    import matplotlib.axes as mx
    if getattr(mx.Axes.set_title, "_bar", False):
        return
    orig = mx.Axes.set_title

    def set_title(self, label, fontdict=None, loc=None, pad=None, *, y=None, **kw):
        if label and "bbox" not in kw and "color" not in kw and fontdict is None:
            kw.setdefault("fontweight", "bold")
        return orig(self, label, fontdict, loc, pad, y=y, **kw)
    set_title._bar = True
    mx.Axes.set_title = set_title


def apply_style():
    import matplotlib
    from matplotlib import font_manager
    fams = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in ("Arial", "Helvetica", "Helvetica Neue") if f in fams), "DejaVu Sans")
    matplotlib.rcParams.update({
        "font.family": fam, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.dpi": 300,
        "figure.dpi": 110, "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.facecolor": "white"})
    bar_titles()


def panel_label(ax, s, x=-0.18, y=1.05):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")


def save(fig, name, sub=""):
    d = FIG / sub if sub else FIG
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches="tight", dpi=250 if ext == "png" else None)
    print("saved", d / name, flush=True)


# --- datasets -----------------------------------------------------------------------------------
def samples(heat_shock_only=False):
    """Cohort samples as dicts (key, dataset, species, label, baseline, treated). Celastrol is dropped;
    maize and cassava are baseline only."""
    out = []
    for s in cohort_samples.samples(RES, TT / "config"):
        if "celastrol" in s["dataset"]:
            continue
        if heat_shock_only and not s["treated"]:
            continue
        s = dict(s)
        s["label"] = SPECIES_LABEL[s["species"]]
        out.append(s)
    out.sort(key=lambda s: SPECIES_ORDER.index(s["species"]))
    return out


def sample(species):
    return next(s for s in samples() if s["species"] == species)


def celastrol_sample():
    """The celastrol sample (K562, stressed = 160 min)."""
    ds = "human_K562_GSE96869_celastrol"
    return {"dataset": ds, "species": "human", "label": "hs1",
            "baseline": cohort_samples.condition_folder(RES, ds, "no_treatment"),
            "treated": cohort_samples.condition_folder(RES, ds, "celastrol")}


def manifest_row(dataset):
    man = pd.read_csv(TT / "config" / "datasets_manifest.tsv", sep="\t", dtype=str).fillna("")
    return man[man.dataset_dir == dataset].iloc[0]


def signal_end(dataset):
    """End of the read that marks the active site: 3' for PRO-seq, 5' for GRO-seq (as in the pipeline)."""
    return "5p" if manifest_row(dataset).assay_type == "GRO-seq" else "3p"


def uses_spikein(dataset):
    return manifest_row(dataset).spikein_genome not in ("", "none")


def genes_for(dataset):
    build, gpath = find_genome_build_dir(RES, dataset)
    return build, load_gene_catalog(gpath)


def fasta_for(dataset, build):
    return resolve_fasta_path(TRACKTX / "assets" / "references", build, dataset)


def skip_chrom(c):
    c = str(c)
    return c in ORGANELLE or is_scaffold_chrom(c) or c.lower().startswith("scaf")


# --- normalised track access ----------------------------------------------------------------------
def norm_scale(dataset, cond):
    """(track kind, multiplier). Spike-in datasets: the CPM bigWig times siCPM factor / CPM factor of the
    merged condition (pooled replicates). Datasets without a spike-in: the pipeline's gene-end tracks."""
    f = RES / dataset / "05_normalized_tracks" / cond / "normalization_factors.tsv"
    fac = {}
    for line in f.read_text().splitlines()[1:]:
        parts = line.replace("\t", " ").split()
        if len(parts) >= 2:
            fac[parts[0]] = float(parts[1])
    if uses_spikein(dataset) and fac.get("siCPM", 0) > 0 and fac.get("CPM", 0) > 0:
        return "cpm", fac["siCPM"] / fac["CPM"]
    return "geneend", 1.0


def norm_label(dataset):
    return "spike-in" if uses_spikein(dataset) else "gene-end"


def track_path(dataset, cond, end, strand, kind):
    return RES / dataset / "05_normalized_tracks" / cond / end / f"{cond}.{end}.{strand}.{kind}.bw"


def raw_track_path(dataset, cond, end, strand):
    d = RES / dataset / "03_genome_tracks" / cond / end
    hits = [p for p in d.glob(f"*.{end}.{strand}.bw") if "allMap" not in p.name]
    return hits[0]


class Sig:
    """One strand bigWig: |value| x scale as step intervals, loaded one chromosome at a time."""

    def __init__(self, path, scale=1.0):
        import pyBigWig
        self.bw, self.scale, self.cur = pyBigWig.open(str(path)), scale, None
        self.sizes = self.bw.chroms()

    def load(self, chrom):
        if self.cur == chrom:
            return
        iv = self.bw.intervals(chrom) if chrom in self.sizes else None
        if not iv:
            self.st = self.en = self.v = np.zeros(0)
        else:
            a = np.array(iv, dtype=np.float64)
            self.st, self.en, self.v = a[:, 0], a[:, 1], np.abs(np.nan_to_num(a[:, 2])) * self.scale
        self.cum = np.concatenate([[0.0], np.cumsum((self.en - self.st) * self.v)])
        self.cur = chrom

    def prefix(self, x):
        """Signal integral over positions < x, x any float array."""
        if self.st.size == 0:
            return np.zeros_like(x, dtype=np.float64)
        k = np.searchsorted(self.en, x, side="right")
        kk = np.minimum(k, self.st.size - 1)
        part = np.where(k < self.st.size, np.clip(x - self.st[kk], 0, None) * self.v[kk], 0.0)
        return self.cum[k] + part

    def bins(self, chrom, anchor, strand, rel_edges):
        """Mean signal per nt in transcript-oriented bins. anchor: (n,) genome positions of transcript
        position 0; rel_edges: (nb+1,) or (n, nb+1) transcript-relative edges. Returns (n, nb)."""
        self.load(chrom)
        anchor = np.asarray(anchor, dtype=np.float64)
        rel = np.asarray(rel_edges, dtype=np.float64)
        if rel.ndim == 1:
            rel = np.broadcast_to(rel, (anchor.size, rel.size))
        minus = np.asarray(strand) == "-"
        g = np.where(minus[:, None], anchor[:, None] - rel + 1, anchor[:, None] + rel)
        d = np.diff(self.prefix(g.ravel()).reshape(g.shape), axis=1)
        d = np.where(minus[:, None], -d, d)
        return (d / np.diff(rel, axis=1)).astype(np.float32)

    def genome_bins(self, chrom, edges):
        """Mean signal per nt in genome-ascending bins; edges (nb+1,) or (n, nb+1)."""
        self.load(chrom)
        e = np.asarray(edges, dtype=np.float64)
        p = self.prefix(e.ravel()).reshape(e.shape)
        return (np.diff(p, axis=-1) / np.diff(e, axis=-1)).astype(np.float32)

    def close(self):
        self.bw.close()


def open_condition(dataset, cond, end=None):
    """{'pos': Sig, 'neg': Sig} of the policy-normalised active-site track of one merged condition."""
    end = end or signal_end(dataset)
    kind, scale = norm_scale(dataset, cond)
    return {s: Sig(track_path(dataset, cond, end, s, kind), scale) for s in ("pos", "neg")}


# --- gene selection ---------------------------------------------------------------------------------
def select_genes(dataset, baseline, treated=None, min_len=2500, min_reads=20):
    """One row per distinct (chr, strand, tss), no organelle or scaffold contigs, gene at least min_len
    long, and at least min_reads engaged Pol II (promoter + body) summed over the merged conditions."""
    build, genes = genes_for(dataset)
    genes = genes[~genes["chr"].map(skip_chrom)].copy()
    genes["len"] = (genes["end"] - genes["start"]).abs() + 1
    genes = genes[genes["len"] >= min_len].drop_duplicates(["chr", "strand", "tss"])
    tot = None
    for cond in filter(None, [baseline, treated]):
        t = pd.read_csv(RES / dataset / "08_pol_metrics" / cond / "pausing_index.tsv", sep="\t",
                        usecols=["gene_id", "tss_count", "gene_body_count"])
        s = (t["tss_count"].fillna(0) + t["gene_body_count"].fillna(0)).groupby(t["gene_id"]).sum()
        tot = s if tot is None else tot.add(s, fill_value=0)
    keep = tot[tot >= min_reads].index
    return build, genes[genes["gene_id"].isin(keep)].reset_index(drop=True)


# Response classes, the rule of Himanen et al. 2025 (Cell Rep): induced = p < P_SIG and fold change > FC_UP, repressed = p < P_SIG and
# fold change < FC_DOWN (DESeq2 p-value, not adjusted). Unchanged (ours; the paper has none): p > P_UNCH and FC_DOWN < fold change < FC_UP.
P_SIG, P_UNCH, FC_UP, FC_DOWN = 0.05, 0.5, 1.25, 0.8


def classify(p, lfc):
    """Series of induced / repressed / unchanged / excluded from DESeq2 p-values and log2 fold changes (same index)."""
    cls = pd.Series("excluded", index=p.index)
    lo, hi = np.log2(FC_DOWN), np.log2(FC_UP)
    cls[(p > P_UNCH) & (lfc > lo) & (lfc < hi)] = "unchanged"
    cls[(p < P_SIG) & (lfc > hi)] = "induced"
    cls[(p < P_SIG) & (lfc < lo)] = "repressed"
    return cls


def gene_classes(dataset, treated_min):
    """(Series gene_id -> induced / repressed / unchanged / excluded, DE frame) from the pipeline's
    gene-body DESeq2 table (wild-type arm), classes by classify()."""
    de = pd.read_csv(TT / "results/tables/cross_species/differential_expression/differential_expression_all_contrasts.tsv",
                     sep="\t", low_memory=False, usecols=["gene_id", "gene_name", "baseMean", "log2FoldChange", "padj", "pvalue",
                                                         "dataset", "arm_label", "treated_timepoint_min"])
    de = de[(de.dataset == dataset) & (de.treated_timepoint_min == treated_min)]
    de = de[de.arm_label.isna() | (de.arm_label == "WT")].drop_duplicates("gene_id").set_index("gene_id")
    return classify(de.pvalue, de.log2FoldChange), de


def hs_minutes(s):
    import re
    m = re.search(r"_(\d+)(?:_\d+)?_merged$", s["treated"] or "")
    return int(m.group(1)) if m else None


# --- loading the matrices -----------------------------------------------------------------------------
def zipfile_ok(f):
    import zipfile
    return zipfile.is_zipfile(f)


def load(s):
    """(gene table, {'base': arrays, 'stress': arrays}) of one sample, rows aligned. The gene table has the
    landmark calls, has_tsn, clean_cps and, for stressed samples, the DESeq2 class (cls) and log2FC (lfc)."""
    ds = s["dataset"]
    g = pd.read_csv(DATA / ds / "calls_genes.tsv.gz", sep="\t", dtype={"chr": str})
    mats = {}
    for tag in ("base", "stress"):
        f = DATA / ds / f"mat_{tag}.npz"
        if f.exists():
            mats[tag] = dict(np.load(f))
    if "base" in mats:
        g["has_tsn"] = mats["base"]["has_tsn"]
        g["clean_cps"] = mats["base"]["clean_cps"]
        if "clean_cps400" in mats["base"]:
            g["clean_cps400"] = mats["base"]["clean_cps400"]
        g["anchor"] = mats["base"]["anchor"]
        bm = np.nanmean(mats["base"]["B"], axis=1)
        ref = np.nanpercentile(bm[bm > 0], 99) if (bm > 0).any() else 1.0
        pc = (centers(P5E) > -250) & (centers(P5E) < 250)
        pm = np.nanmean(mats["base"]["P5s"][:, pc], axis=1)
        refp = np.nanpercentile(pm[pm > 0], 99) if (pm > 0).any() else 1.0
        g["outlier"] = (np.nan_to_num(bm) > 100 * ref) | (np.nan_to_num(pm) > 100 * refp)   # ribosomal DNA and similar repeats
        for tag in mats:
            f = DATA / ds / f"matbn_{tag}.npz"
            if f.exists() and zipfile_ok(f):
                mats[tag]["BN"] = np.load(f)["BN"]
    if s.get("treated"):
        cls, de = gene_classes(ds, hs_minutes(s))
        g["cls"] = g.gene_id.map(cls).fillna("excluded")
        g["lfc"] = g.gene_id.map(de.log2FoldChange)
    return g, mats


def mean_ci(m, n_boot=100, cap_q=99.9, seed=0):
    """Mean over rows (genes) of m with each gene's value capped at the cap_q percentile of the matrix, and the
    12.5-87.5% bootstrap interval of the mean (as in the Vihervaara figures). NaN rows are dropped."""
    m = m[np.isfinite(m).all(axis=1)]
    n = m.shape[0]
    if n == 0:
        z = np.full(m.shape[1], np.nan)
        return z, z, z, 0
    pos = m[m > 0]
    cap = np.percentile(pos, cap_q) if pos.size else 1.0
    m = np.minimum(m, cap)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)]).astype(np.float32)
    boots = counts @ m / n
    return m.mean(axis=0), np.percentile(boots, 12.5, axis=0), np.percentile(boots, 87.5, axis=0), n


def ready(s, need_stress=True):
    """True when the baseline (and stressed) matrices of a sample exist and are complete zip files."""
    import zipfile
    tags = ["base"] + (["stress"] if need_stress and s.get("treated") else [])
    return all((DATA / s["dataset"] / f"mat_{t}.npz").exists() and zipfile.is_zipfile(DATA / s["dataset"] / f"mat_{t}.npz")
               for t in tags)


def enhancer_de(dataset, minutes):
    """Enhancer DESeq2 table for one timepoint, or None when the dataset has none. The pipeline table holds every region once per
    selection rule (all, top20_per_mb, top5_per_mb) and per normalisation variant; the main analysis is rule "all", primary."""
    f = TT / f"results/tables/{dataset}/enhancer_de/enhancer_de_replicate_{dataset}.tsv"
    if not f.exists():
        return None
    e = pd.read_csv(f, sep="\t", low_memory=False, dtype={"chrom": str})
    e = e[(e.treated_timepoint_min == minutes) & (e.rule == "all") & (e.norm_variant == "primary")]
    return e.reset_index(drop=True)


def enhancer_mask(dataset, reg):
    """Boolean mask of the regions (chr or chrom, start, end) that count as enhancers: at least ENH_MIN_TSS nt from every annotated
    transcript start (the dog paper's rule). Enhancers inside gene bodies are kept: they are common and real."""
    col = "chr" if "chr" in reg else "chrom"
    return far_from_starts(transcript_starts(RES, dataset), reg[col], reg.start, reg.end, ENH_MIN_TSS)


def host_gene_class(dataset, reg, cls, dog=10000):
    """Series (index of reg) with the response class of the gene(s) a region lies in: "induced" or "repressed" when it overlaps
    at least one such gene (any strand), else "none". For induced genes the span is extended `dog` nt past the gene end, where heat
    shock makes transcription read through. cls: Series gene_id -> class (gene_classes). Used by the response analyses only:
    an enhancer-like call inside or just after a gene that itself changes mostly follows that gene."""
    _, genes = genes_for(dataset)
    col = "chr" if "chr" in reg else "chrom"
    gcls = genes.gene_id.map(cls).fillna("none").to_numpy()
    out = np.full(len(reg), "none", dtype=object)
    chroms = reg[col].astype(str).to_numpy()
    st, en = reg.start.to_numpy(), reg.end.to_numpy()
    for c in np.unique(chroms):
        gi = np.flatnonzero((genes["chr"] == c).to_numpy())
        if gi.size == 0:
            continue
        gs, ge, gc = np.minimum(genes.start.to_numpy()[gi], genes.end.to_numpy()[gi]), np.maximum(genes.start.to_numpy()[gi], genes.end.to_numpy()[gi]), gcls[gi]
        plus, ind = (genes.strand.to_numpy()[gi] == "+"), gc == "induced"
        ge = np.where(ind & plus, ge + dog, ge)
        gs = np.where(ind & ~plus, gs - dog, gs)
        resp = np.isin(gc, ["induced", "repressed"])
        for i in np.flatnonzero(chroms == c):
            hit = (gs <= en[i]) & (ge >= st[i]) & resp
            if hit.any():
                out[i] = gc[hit][0]
    return pd.Series(out, index=reg.index)


def intergenic(dataset, reg):
    """Boolean mask of regions (chr or chrom, start, end) that overlap no annotated gene (any strand). Enhancer-like
    divergent calls inside an induced gene follow that gene's own change, so the response analyses use these only."""
    _, genes = genes_for(dataset)
    col = "chr" if "chr" in reg else "chrom"
    lim = {c: (np.minimum(g.start, g.end).to_numpy(), np.maximum(g.start, g.end).to_numpy()) for c, g in genes.groupby("chr")}
    keep = np.ones(len(reg), bool)
    chroms = reg[col].astype(str).to_numpy()
    st, en = reg.start.to_numpy(), reg.end.to_numpy()
    for c in np.unique(chroms):
        if c not in lim:
            continue
        s0, e0 = lim[c]
        o = np.argsort(s0)
        s0, pm = s0[o], np.maximum.accumulate(e0[o])
        idx = np.flatnonzero(chroms == c)
        k = np.searchsorted(s0, en[idx], side="right")
        keep[idx] = ~((k > 0) & (pm[np.maximum(k - 1, 0)] >= st[idx]))
    return keep


def load_enh(dataset):
    """Baseline enhancer calls (calls_enh.tsv.gz): the pipeline's divergent-transcription regions at least ENH_MIN_TSS (1 kb) from
    every annotated TSS (enhancer_mask), as in the dog paper; intragenic calls are kept."""
    e = pd.read_csv(DATA / dataset / "calls_enh.tsv.gz", sep="\t", dtype={"chr": str})
    reg = e[["chr", "start", "end"]].drop_duplicates().reset_index(drop=True)
    keep = reg[enhancer_mask(dataset, reg)]
    return e.merge(keep, on=["chr", "start", "end"])


def load_module(name, path):
    """import a sibling script by path (its folder name starts with a digit, so `import` cannot)"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
