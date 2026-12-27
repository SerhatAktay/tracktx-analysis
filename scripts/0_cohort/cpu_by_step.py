#!/usr/bin/env python3
"""
cpu_by_step.py -- CPU hours of every dataset split by pipeline step.

Datasets whose Nextflow logs are given are summed over all invocations (as in pipeline_resources_from_logs.py); the others from the trace of
their run, which has to be complete (checked: it holds download, preprocessing and alignment tasks).

Run: python3 cpu_by_step.py --results-dir <results> --logs <log folder> ...     Output: results/tables/supplement/cpu_by_step.tsv
"""
import argparse
import collections
import sys
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "lib"))
import common  # noqa: E402
import pipeline_resources_from_logs as logs  # noqa: E402

STEPS = (("download", "download_sra"), ("trim", "preprocess"), ("align", "align_reads"), ("tracks", "coverage_tracks"),
         ("tracks", "check_and_merge"), ("caller", "detect_divergent"))


def step(process):
    return next((s for s, key in STEPS if key in process), "other")


def hours(duration):
    units = {"ms": 1 / 3.6e6, "s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}
    return sum(float(v) * units[u] for v, u in __import__("re").findall(r"([\d.]+)(ms|[dhms])", str(duration)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--params-dir", default=str(HERE.parents[1] / "config/tracktx_runs/params"))
    args = ap.parse_args()
    cores = logs.cores_per_process(args.results_dir)

    dataset_of = {f.stem: Path(yaml.safe_load(f.read_text())["output_dir"]).name for f in Path(args.params_dir).glob("*.yaml")}
    files = [f for p in map(Path, args.logs) for f in ([p] if p.is_file() else sorted(p.glob("*.log*")))]
    seen, total = set(), collections.defaultdict(collections.Counter)
    for f in files:
        key, params, tasks = logs.parse_log(f)
        if params in dataset_of and key not in seen:
            seen.add(key)
            for process, _, _, seconds in tasks:
                total[dataset_of[params]][step(process)] += seconds * cores.get(process, 1) / 3600

    for trace in sorted(Path(args.results_dir).glob("*/trace/trace.txt")):
        dataset = trace.parents[1].name
        if dataset in total or dataset in common.EXCLUDED_DATASETS:
            continue
        t = pd.read_csv(trace, sep="\t")
        for needed in ("download_sra", "preprocess", "align_reads"):
            assert t.process.str.contains(needed).any(), f"{dataset}: trace without {needed} tasks, not a complete run"
        for r in t.itertuples():
            total[dataset][step(r.process)] += hours(r.duration) * r.cpus

    cols = ["download", "trim", "align", "tracks", "caller", "other"]
    out = pd.DataFrame([{"dataset_dir": d, **{c: round(v[c], 4) for c in cols}} for d, v in sorted(total.items()) if (Path(args.results_dir) / d).is_dir()])
    out.to_csv(HERE.parents[1] / "results/tables/supplement/cpu_by_step.tsv", sep="\t", index=False)
    print(out.assign(total=out[cols].sum(axis=1)).to_string(index=False))


if __name__ == "__main__":
    main()
