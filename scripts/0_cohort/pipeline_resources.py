#!/usr/bin/env python3
"""pipeline_resources.py -- compute cost of the TrackTx runs per dataset, from Nextflow's trace.txt.

Reads results/<dataset_dir>/trace/trace.txt (the per-process resource log of Nextflow) and reports per dataset
  n_tasks               number of process invocations logged
  peak_rss_max_gb       largest peak_rss of a single task (decides node memory)
  total_cpu_time_hours  sum of duration x cpus over tasks (core-hours; not `realtime`, which double-counts parallel tasks)
  top_process           process with the largest total duration
  longest_single_task   duration and process of the longest task (a floor for the wall-clock time of a run)
A trace of an unfinished or resumed run holds only some of the tasks; n_tasks shows this. pipeline_resources_from_logs.py
rebuilds the CPU cost of resumed runs from the Nextflow logs.

Inputs: --results-dir (TrackTx results/, read-only), --outdir
Outputs: tables/cross_species/pipeline_resources/resource_summary.tsv, figures/cross_species/pipeline_resources/resource_benchmark.png
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common
import re

from style import apply_style, dataset_style, organism_color, savefig, wrap_title

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|[dhms])")


def _parse_memory_to_gb(s):
    s = str(s).strip()
    if not s or s.lower() in ("na", "nan", "-"):
        return None
    try:
        val, unit = s.split()
        val = float(val)
    except ValueError:
        return None
    unit = unit.upper()
    scale = {"B": 1 / 1e9, "KB": 1 / 1e6, "MB": 1 / 1e3, "GB": 1.0, "TB": 1e3}
    return val * scale.get(unit, 1.0)


_DURATION_SCALE_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1, "ms": 1 / 1000}


def _parse_duration_to_hours(s):
    """Nextflow duration strings look like '29m 9s', '1h 3m 2s', '998ms'."""
    s = str(s).strip()
    if not s or s.lower() in ("na", "nan", "-"):
        return None
    total_s = sum(float(val) * _DURATION_SCALE_SECONDS[unit] for val, unit in _DURATION_RE.findall(s))
    return total_s / 3600.0


def summarize_trace(trace_path):
    df = pd.read_csv(trace_path, sep="\t")
    if df.empty:
        return None
    df["peak_rss_gb"] = df["peak_rss"].apply(_parse_memory_to_gb)
    df["duration_h"] = df["duration"].apply(_parse_duration_to_hours)
    df["cpus"] = pd.to_numeric(df["cpus"], errors="coerce").fillna(1.0)
    df["core_hours"] = df["duration_h"] * df["cpus"]

    by_process = df.groupby("process")["duration_h"].sum().sort_values(ascending=False)
    longest_row = df.loc[df["duration_h"].idxmax()] if df["duration_h"].notna().any() else None

    return {
        "n_align_tasks": int((df["process"] == "align_reads_to_genome").sum()),
        "n_tasks": len(df),
        "peak_rss_max_gb": df["peak_rss_gb"].max(),
        "total_cpu_time_hours": df["core_hours"].sum(),
        "top_process": by_process.index[0] if len(by_process) else None,
        "top_process_hours": by_process.iloc[0] if len(by_process) else None,
        "longest_single_task_process": longest_row["process"] if longest_row is not None else None,
        "longest_single_task_hours": longest_row["duration_h"] if longest_row is not None else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True, help="Path to TrackTx results/ directory (read-only)")
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    figdir, tabdir = common.script_output_dirs(args.outdir, "pipeline_resources")

    old = tabdir / "resource_summary.tsv"
    previous = pd.read_csv(old, sep="\t").set_index("dataset_dir") if old.exists() else pd.DataFrame()
    rows = []
    for trace_path in sorted(results_dir.glob("*/trace/trace.txt")):
        dataset_dir = trace_path.parent.parent.name
        if dataset_dir in common.EXCLUDED_DATASETS:
            continue
        summary = summarize_trace(trace_path)
        if summary is None:
            print(f"[skip] {dataset_dir}: empty trace.txt")
            continue
        summary["dataset_dir"] = dataset_dir
        # input size and library count from the raw FASTQ cache; a trace is complete when every library was aligned in it
        # (a resumed run only logs the tasks it re-executed, so its CPU total and peak memory are underestimates)
        cache = results_dir / dataset_dir / "00_sra_cache"
        libs = [d for d in cache.iterdir() if d.is_dir()] if cache.exists() else []
        fq = [f for d in libs for f in d.iterdir() if f.name.endswith((".fastq", ".fastq.gz"))]
        summary["n_libraries"] = len(libs)
        summary["input_fastq_gb"] = round(sum(f.stat().st_size for f in fq) / 1e9, 1)
        n = len(libs)
        if not libs and dataset_dir in previous.index:  # FASTQ cache deleted after the run: same accessions, keep the recorded input size
            n, summary["n_libraries"] = int(previous.n_libraries[dataset_dir]), int(previous.n_libraries[dataset_dir])
            summary["input_fastq_gb"] = previous.input_fastq_gb[dataset_dir]
        summary["trace_complete"] = bool(n) and summary["n_align_tasks"] >= n
        c = summary["trace_complete"]
        summary["cpu_hours_per_library"] = summary["total_cpu_time_hours"] / n if c else None
        summary["cpu_hours_per_gb_fastq"] = summary["total_cpu_time_hours"] / summary["input_fastq_gb"] if c and summary["input_fastq_gb"] else None
        rows.append(summary)
        print(f"[info] {dataset_dir}: {summary['n_tasks']} tasks, "
              f"peak_rss_max={summary['peak_rss_max_gb']:.2f}GB, "
              f"total_cpu_time={summary['total_cpu_time_hours']:.2f}h, libraries={summary['n_libraries']}, "
              f"input={summary['input_fastq_gb']} GB, trace {'complete' if summary['trace_complete'] else 'INCOMPLETE (resumed run)'}")

    if not rows:
        print("[done] No trace.txt files found under", results_dir)
        return

    summary_df = pd.DataFrame(rows).set_index("dataset_dir").reset_index()
    summary_df = summary_df.sort_values("total_cpu_time_hours", ascending=False)
    common.atomic_write_csv(summary_df, tabdir / "resource_summary.tsv", sep="\t")
    print(f"Wrote {len(summary_df)} rows to {tabdir / 'resource_summary.tsv'}")

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = [organism_color(dataset_style(d)["organism"]) for d in summary_df["dataset_dir"]]

    ax1.barh([dataset_style(d)["label"] for d in summary_df["dataset_dir"]], summary_df["total_cpu_time_hours"], color=colors)
    ax1.set_xlabel("Total CPU-time (core-hours)")
    ax1.set_title("Compute cost", fontsize=10)
    ax1.invert_yaxis()

    ax2.barh(summary_df["dataset_dir"], summary_df["peak_rss_max_gb"], color=colors)
    ax2.set_xlabel("Peak memory, single task (GB)")
    ax2.set_title("Memory footprint", fontsize=10)
    ax2.invert_yaxis()
    ax2.set_yticklabels([])

    fig.suptitle(wrap_title("TrackTx compute-resource benchmark, per dataset (from Nextflow trace.txt)"),
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    savefig(fig, figdir / "resource_benchmark.png")
    plt.close(fig)
    print(f"Wrote {figdir / 'resource_benchmark.png'}")


if __name__ == "__main__":
    main()
