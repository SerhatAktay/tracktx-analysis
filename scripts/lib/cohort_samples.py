"""
cohort_samples.py -- The samples the paper's cross-species figures are drawn from.

One place that says which samples exist, which TrackTx condition folder is the baseline and
which is the stressed one, and what to call them in a figure. Scripts 50, 52 and 53 import
samples() so the sample list is never typed twice. Labels come from the manifest (short_label).

Included: every manifest row with include_in_cross_species == yes that is a wild-type or
single-arm design (the HSF1 and HSF2 knockout arms and the primed Arabidopsis arm are not
samples here), plus the two baseline-only plants (cassava, maize). The K562 time course is
excluded (common.EXCLUDED_DATASETS, no manifest row). Celastrol is a K562 sample whose stressed condition is the
latest timepoint.
"""
import re
from pathlib import Path

import pandas as pd

ORDER = ["arabidopsis", "maize", "cassava", "rice", "drosophila", "dog", "mouse", "human"]
BASELINE_ONLY = ("cassava", "maize", "rice")


def condition_folder(results, dataset, cond, sub="03_genome_tracks"):
    """Name of the merged folder of condition `cond` (latest timepoint) under results/<dataset>/<sub>, else None."""
    base = Path(results) / dataset / sub
    pat = re.compile(rf"{re.escape(cond)}_([\d_]+)_merged")
    hits = [(float(m.group(1).replace("_", ".")), p.name) for p in base.glob(f"{cond}_*_merged")
            if (m := pat.fullmatch(p.name))]
    return max(hits)[1] if hits else None


def samples(results, manifest_dir):
    """List of dicts: key, dataset, species, label, baseline, treated (folder names; treated may be None)."""
    man = pd.read_csv(Path(manifest_dir) / "datasets_manifest.tsv", sep="\t", dtype=str).fillna("")
    out = []
    for r in man.itertuples():
        d = r.dataset_dir
        baseline_only = r.organism in BASELINE_ONLY
        if not baseline_only and (r.include_in_cross_species != "yes" or r.arm_label not in ("", "WT")):
            continue
        base = condition_folder(results, d, r.baseline_condition)
        if base is None and baseline_only:  # single-library datasets: one sample folder
            hits = sorted((Path(results) / d / "03_genome_tracks").glob("*_rep1_r1"))
            base = hits[0].name if hits else None
        if base is None:
            continue
        treated = None if baseline_only else condition_folder(results, d, r.treated_condition)
        out.append({"key": d, "dataset": d, "species": r.organism, "label": r.short_label or r.label or d,
                    "baseline": base, "treated": treated})
    out.sort(key=lambda s: (ORDER.index(s["species"]) if s["species"] in ORDER else 99, s["key"]))
    return out


def roster(results, manifest_dir):
    """One row per folder under `results`: dataset, species, in_manifest, n_samples (03_genome_tracks folders).
    Species of a folder with no manifest row is the part of its name before the first underscore."""
    man = pd.read_csv(Path(manifest_dir) / "datasets_manifest.tsv", sep="\t", dtype=str).fillna("")
    species = dict(zip(man.dataset_dir, man.organism))
    from common import EXCLUDED_DATASETS
    rows = []
    for p in sorted(Path(results).iterdir()):
        if p.is_dir() and p.name not in EXCLUDED_DATASETS and (p / "03_genome_tracks").is_dir():
            rows.append({"dataset": p.name, "species": species.get(p.name, p.name.split("_")[0].lower()),
                         "in_manifest": p.name in species,
                         "n_samples": sum(1 for q in (p / "03_genome_tracks").iterdir() if q.is_dir())})
    return pd.DataFrame(rows)
