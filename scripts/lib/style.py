"""
style.py -- shared plotting style of the analysis figures: fonts and sizes (apply_style), colours (organism, dataset,
functional region; Okabe-Ito and Paul Tol palettes, colour-blind safe), markers, and small plotting helpers.
Lookups for an organism or dataset without an entry fall back to a deterministic colour or marker.
"""

import hashlib
import os
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

# ---------------------------------------------------------------------------
# Base style
# ---------------------------------------------------------------------------

FONT_FAMILY = "DejaVu Sans"  # widely available; swap for "Arial" if available at build time
BASE_FONTSIZE = 9
TITLE_FONTSIZE = 10
LABEL_FONTSIZE = 9
TICK_FONTSIZE = 8
LEGEND_FONTSIZE = 8
DPI = 300

FIGSIZE_SINGLE = (3.6, 3.2)     # single-panel figure, inches
FIGSIZE_WIDE = (7.2, 3.2)       # wide multi-panel figure
FIGSIZE_TALL_MULTI = (7.2, 6.0) # grid of panels


def apply_style():
    """Apply the global matplotlib rcParams (transparent figure and axes backgrounds). Call once per script.
    """
    matplotlib.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": BASE_FONTSIZE,
        "axes.titlesize": TITLE_FONTSIZE,
        "axes.labelsize": LABEL_FONTSIZE,
        "xtick.labelsize": TICK_FONTSIZE,
        "ytick.labelsize": TICK_FONTSIZE,
        "legend.fontsize": LEGEND_FONTSIZE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.dpi": 120,       # on-screen preview
        "savefig.dpi": DPI,      # export resolution
        "savefig.bbox": "tight",
        "svg.fonttype": "none",
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "legend.framealpha": 0.0,
    })


# ---------------------------------------------------------------------------
# Organism-level palette (Okabe-Ito inspired, colorblind-safe)
# ---------------------------------------------------------------------------

ORGANISM_COLORS = {
    "human":       "#0072B2",  # blue
    "drosophila":  "#E69F00",  # orange
    "dog":         "#009E73",  # green
    "mouse":       "#CC79A7",  # pink
    "arabidopsis": "#D55E00",  # vermillion
}
# Arabidopsis has its own color rather than gray: gray would read as muted.

# Remaining Okabe-Ito colors, the fallback pool for organisms not in ORGANISM_COLORS.
_FALLBACK_ORGANISM_POOL = ["#56B4E9", "#F0E442", "#000000"]


def organism_color(organism_key):
    """ORGANISM_COLORS lookup with a graceful fallback.

    An organism not yet in ORGANISM_COLORS (e.g. a newly landed dataset for
    an organism this project hasn't characterized/added a hand-picked color
    for yet) gets a deterministic color from _FALLBACK_ORGANISM_POOL instead
    of crashing the caller -- deterministic (hashed on the organism name) so
    the same uncurated organism gets the same color across figures/runs
    until someone adds it to ORGANISM_COLORS by hand.
    """
    if organism_key in ORGANISM_COLORS:
        return ORGANISM_COLORS[organism_key]
    idx = int(hashlib.sha1(organism_key.encode()).hexdigest(), 16) % len(_FALLBACK_ORGANISM_POOL)
    return _FALLBACK_ORGANISM_POOL[idx]


# ---------------------------------------------------------------------------
# Functional-region palette (Paul Tol "bright" qualitative set, colorblind-safe)
# ---------------------------------------------------------------------------
# Encodes TrackTx's functional-region categories (07_functional_regions). A separate palette from ORGANISM_COLORS.

# Keys match TrackTx's func_<category> column names (e.g. "DivergentTx"), so REGION_COLORS[col.replace("func_", "")] works.
# Colors are TrackTx's own (itemRgb of functional_regions.bed), so a legend means the same here as in the pipeline report.
# "Non-localized polymerase" has no TrackTx color; gray marks the unassigned remainder.
REGION_COLORS = {
    "Promoter":                   "#f38400",  # TrackTx: 243,132,0
    "DivergentTx":                 "#b23bd4",  # TrackTx: 178,59,212
    "Enhancers":                   "#73d47a",  # TrackTx: 115,212,122
    "Gene body":                   "#000000",  # TrackTx: 0,0,0 (black)
    "CPS":                         "#67c8f9",  # TrackTx: 103,200,249
    "Termination window":          "#ff3662",  # TrackTx: 255,54,98
    "Non-localized polymerase":    "#BBBBBB",  # gray -- not a TrackTx BED category, see note above
}

# Human-readable display label for each region key above.
REGION_LABELS = {
    "Promoter": "Promoter",
    "DivergentTx": "Divergent Tx",
    "Enhancers": "Enhancers",
    "Gene body": "Gene body",
    "CPS": "CPS",
    "Termination window": "Termination window",
    "Non-localized polymerase": "Non-localized",
}

# Canonical stacking/legend order (5' -> 3' transcription-unit order, with
# the two "off-gene" categories -- Enhancers, Non-localized -- at the ends).
FUNCTIONAL_REGION_ORDER = [
    "Promoter", "DivergentTx", "Gene body", "CPS", "Termination window",
    "Enhancers", "Non-localized polymerase",
]

ORGANISM_LABELS = {
    "human": "Human (K562)",
    "drosophila": "Drosophila (S2)",
    "dog": "Dog (DH82)",
    "mouse": "Mouse",
    "arabidopsis": "Arabidopsis",
}


def organism_label(organism_key):
    """ORGANISM_LABELS lookup with a title-cased fallback for an organism
    not yet added to the dict by hand."""
    return ORGANISM_LABELS.get(organism_key, organism_key.replace("_", " ").title())


# Within an organism: baseline = lighter/desaturated, stressed = full organism color
def condition_color(organism, is_baseline):
    base = organism_color(organism)
    if is_baseline:
        return _lighten(base, 0.55)
    return base


def _lighten(hex_color, amount):
    """Blend a hex color toward white by `amount` (0=no change, 1=white)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r = int(r + (255 - r) * amount)
    g = int(g + (255 - g) * amount)
    b = int(b + (255 - b) * amount)
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------------------------------------------------------------------
# Per-dataset styling (label and marker columns of config/datasets_manifest.tsv)
# Distinguishes datasets sharing an organism (e.g. the three human datasets)
# by marker shape while keeping the organism color family.
# ---------------------------------------------------------------------------

def _manifest_styles():
    """dataset_dir -> {organism, label, marker} from config/datasets_manifest.tsv (label, marker columns)."""
    import csv
    out = {}
    try:
        with open(Path(__file__).resolve().parents[2] / "config" / "datasets_manifest.tsv", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("label"):
                    out.setdefault(r["dataset_dir"], {"organism": r["organism"], "label": r["label"],
                                                      "marker": r.get("marker") or "o"})
    except OSError:
        pass
    return out


DATASET_STYLE = _manifest_styles()

_FALLBACK_MARKER_POOL = ["o", "s", "^", "D", "v", "P", "X", "*", "d", "p"]


def dataset_style(dataset_dir):
    """DATASET_STYLE lookup with a graceful fallback for a dataset folder
    not yet added to the dict by hand (e.g. a new results/<dataset_dir>
    that landed mid-cohort-rerun). Organism is inferred from the part of
    the folder name before the first underscore (this project's own naming
    convention, e.g. "maize_B73shoot_..." -> "maize"); label falls back to
    the folder name itself; marker is a deterministic pick from a fixed
    pool so repeated calls for the same uncurated dataset stay consistent.
    """
    if dataset_dir in DATASET_STYLE:
        return DATASET_STYLE[dataset_dir]
    organism = dataset_dir.split("_")[0].lower()
    idx = int(hashlib.sha1(dataset_dir.encode()).hexdigest(), 16) % len(_FALLBACK_MARKER_POOL)
    return {
        "organism": organism,
        "label": dataset_dir,
        "marker": _FALLBACK_MARKER_POOL[idx],
    }


# Organisms whose polymerase lacks the eukaryotic Pol II mechanisms several figures are built around (Initiator motif,
# NELF/DSIF pausing, enhancers). Calling these features there would overstate the claim. Keyed by organism_key
# (dataset_dir prefix before the first "_", see common.infer_organism).
NO_CANONICAL_POL_II_ORGANISMS = set()


def organism_scope_caveat(organism_key):
    """One-line caveat to print/annotate when organism_key is in
    NO_CANONICAL_POL_II_ORGANISMS, else None. Callers should both print
    this loudly to the console AND fold it into the figure itself (e.g.
    appended to a wrap_title() call) -- a console-only warning doesn't
    reach a reader looking at the saved PNG."""
    if organism_key not in NO_CANONICAL_POL_II_ORGANISMS:
        return None
    return (f"{organism_key} uses a different RNA polymerase with no NELF/DSIF pausing "
            f"factors and no enhancers in the mammalian sense -- terminology here (Initiator "
            f"motif / pause peak / enhancer) names the analogous signal-calling method, not a "
            f"claim of the same eukaryotic mechanism")


# Organism-scale multiplier for the promoter, pause, TSS and CPS window parameters, mirroring TrackTx's own per-organism
# window scaling (params/*.yaml: prom_up/prom_down/tss_active_pm = 500/500/250 for mammals, 250/250/150 for drosophila).
# Plants are not scaled (1.0). Missing organisms default to 1.0.
WINDOW_SCALE = {
    "drosophila": 0.5,
}


# Window sizes (nt) at mammal/plant scale for the per-gene matrices that
# metagene_profile.py extracts; scaled per organism by resolve_windows().
# Scripts that read those matrices (29, 31) must resolve the same windows.
MAMMAL_WINDOW_DEFAULTS = {
    "tss_window": 750, "pause_window": 150, "cps_window": 500,
    "cps_call_window": 500, "promoter_call_window": 50, "min_body_nt": 200,
}


def organism_window_scale(organism_key):
    """WINDOW_SCALE lookup, default 1.0 (unscaled) for any organism not
    in the dict -- matches current/original behavior for mammals and
    plants, only drosophila actually changes."""
    return WINDOW_SCALE.get(organism_key, 1.0)


def resolve_windows(args, organism_key, mammal_defaults):
    """Shared by tsn_motifs.py and metagene_profile.py. Returns a
    shallow copy of args with any window-parameter CLI flag left at its
    None default resolved to an organism-scaled value (mammal_defaults[attr]
    * organism_window_scale(organism_key), rounded); any flag the user
    explicitly passed a value for is left untouched. Call once per
    dataset (organism varies per dataset, args does not).

    mammal_defaults : dict of {argparse attribute name: mammal/plant-scale
    (1.0x) default value} -- each caller passes its own, since the callers
    do not scale exactly the same set of parameters (metagene_profile.py also has
    cps_call_window/promoter_call_window; tsn_motifs.py does not).
    """
    import copy
    resolved = copy.copy(args)
    scale = organism_window_scale(organism_key)
    for attr, mammal_default in mammal_defaults.items():
        if getattr(resolved, attr) is None:
            setattr(resolved, attr, round(mammal_default * scale))
    return resolved


def wrap_title(text, width=68):
    """Wrap a title string to `width` chars/line.

    savefig.bbox="tight" expands the whole saved canvas to fit an unwrapped
    suptitle that overflows the axes -- an unwrapped long title silently
    blows up the figure into mostly whitespace. Call this on every
    fig.suptitle()/ax.set_title() argument that isn't already short.
    """
    return "\n".join(textwrap.wrap(text, width=width))


def volcano_panel(ax, d, color, padj_threshold, top_label_n, tp,
                   x_col="log2FoldChange", y_col="padj", label_col="gene_name"):
    """Shared single-panel volcano renderer (dog/human/etc DESeq2 contrasts).

    Non-significant points are gray; significant points are colored by
    direction (up = full organism color, down = lightened) rather than one
    color for both, so direction reads from color as well as sign(x).
    Top-N labels use adjustText to avoid overlap when significant genes
    cluster close together, falling back to plain offset labels if
    adjustText isn't installed. Returns (n_up, n_down) for the caller's
    panel title/summary.
    """
    d = d.dropna(subset=[y_col])
    sig = d[y_col] < padj_threshold
    up = sig & (d[x_col] > 0)
    down = sig & (d[x_col] < 0)

    def _neglog10(mask):
        return -np.log10(d.loc[mask, y_col].clip(lower=1e-300))

    ax.scatter(d.loc[~sig, x_col], _neglog10(~sig), s=4, color="#BBBBBB", alpha=0.5, linewidths=0)
    ax.scatter(d.loc[up, x_col], _neglog10(up), s=6, color=color, alpha=0.85, linewidths=0)
    ax.scatter(d.loc[down, x_col], _neglog10(down), s=6, color=_lighten(color, 0.5), alpha=0.85, linewidths=0)

    top = d[sig].reindex(d.loc[sig, y_col].sort_values().index).head(top_label_n)
    # Alternate right/left of the point, stepping down: the strongest genes often tie on padj, so labels at the
    # same height would collide (adjustText did not separate them).
    for k, (_, r) in enumerate(top.iterrows()):
        right = (r[x_col] > 0) == (k % 2 == 0)
        ax.annotate(r[label_col], (r[x_col], -np.log10(max(r[y_col], 1e-300))), fontsize=6,
                    xytext=(4 if right else -4, -2 - 4 * (k // 2)), textcoords="offset points",
                    ha="left" if right else "right", va="center")
    ax.margins(x=0.15)

    ax.axhline(-np.log10(padj_threshold), color="black", linewidth=0.5, linestyle=":")
    n_up, n_down = int(up.sum()), int(down.sum())
    head = f"{tp:g} min" if isinstance(tp, (int, float)) else str(tp)  # str: caller supplies e.g. "HSF1KO, 60 min"
    ax.set_title(f"{head}\n{n_up} up / {n_down} down", fontsize=8)
    ax.set_xlabel("log2 fold change")
    return n_up, n_down


def savefig(fig, path):
    """Save a figure with the project's standard export settings.

    transparent=True is passed explicitly (in addition to the rcParams set
    in apply_style()) so backgrounds stay transparent even if a script
    builds a figure before apply_style() has run in this process.
    """
    path = Path(path)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", transparent=True)
    # Journals want vector art: every PNG also gets a PDF twin (set TRACKTX_NO_PDF=1 to skip).
    if path.suffix.lower() == ".png" and not os.environ.get("TRACKTX_NO_PDF"):
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
