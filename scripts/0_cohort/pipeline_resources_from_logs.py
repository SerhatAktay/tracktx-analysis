#!/usr/bin/env python3
"""
pipeline_resources_from_logs.py -- CPU cost of every TrackTx run, rebuilt from the Nextflow logs of all its attempts.

Why: trace.txt of a run holds only the tasks of its LAST invocation. A run that was interrupted and resumed (-resume) therefore
reports only the tasks it re-ran, and its CPU total is an underestimate. The Nextflow log (.nextflow.log, DEBUG level) of every
invocation records, for every task, the time it was submitted and the time it completed; their difference is the `duration` of the
trace (completion minus submission), and cores per process are fixed by the pipeline configuration (read here from the traces).
CPU-hours of a task = duration x cores, as in pipeline_resources.py. Tasks served from the cache do not run and are not counted.

A run's attempts are found by the `-params-file` in the launch line of each log, whose `output_dir` names the dataset. The same
invocation can appear in two log folders; invocations are de-duplicated by their start time and params file.

Check: for runs whose trace is complete (every library aligned in it) the log-based total is compared with the trace-based total.
Inputs : --results-dir (traces and FASTQ cache), --logs (files or folders with Nextflow logs; several allowed), --params-dir.
Output : tables/cross_species/pipeline_resources/resource_from_logs.tsv  (one row per dataset)
"""
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import common  # noqa: E402

TS = re.compile(r"^([A-Z][a-z]{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}) ")
SUB = re.compile(r"\[([0-9a-f]{2}/[0-9a-f]{6})\] Submitted process > (.+)$")
DONE = re.compile(r"Task completed > TaskHandler\[id: \d+; name: (.+?); status: (COMPLETED|FAILED); exit: (-?\d+).*?workDir: \S*?/([0-9a-f]{2}/[0-9a-f]{6})")
PARAMS = re.compile(r"-params-file[= ]+(\S+)")


def ts(s):
    return datetime.strptime("2026-" + s, "%Y-%b-%d %H:%M:%S.%f")


def parse_log(path):
    """Return (invocation key, params file name, list of (process, tag, hash, seconds)) for one log file."""
    first, params, sub, tasks = None, None, {}, []
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = TS.match(line)
        if not m:
            continue
        if first is None:
            first = m.group(1)
        if params is None and "Launcher - $>" in line:
            p = PARAMS.search(line)
            params = Path(p.group(1)).stem if p else None
        s = SUB.search(line)
        if s:
            sub[s.group(1)] = (ts(m.group(1)), s.group(2))
            continue
        d = DONE.search(line)
        if d and d.group(4) in sub:
            t0, name = sub[d.group(4)]
            proc = name.split(" (")[0]
            tasks.append((proc, name, d.group(4), (ts(m.group(1)) - t0).total_seconds()))
    return (first, params), params, tasks


def cores_per_process(results_dir):
    rows = []
    for f in Path(results_dir).glob("*/trace/trace.txt"):
        t = pd.read_csv(f, sep="\t", usecols=["process", "cpus"])
        rows.append(t)
    t = pd.concat(rows)
    c = t.groupby("process")["cpus"].agg(lambda s: sorted(set(s)))
    bad = c[c.map(len) > 1]
    if len(bad):
        print("[warn] processes with more than one core count (largest used):", bad.to_dict())
    return t.groupby("process")["cpus"].max().to_dict()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--logs", nargs="+", required=True, help="Nextflow log files or folders (files named *.log, *.log.N or .nextflow.log*)")
    ap.add_argument("--params-dir", default=str(Path(__file__).resolve().parents[2] / "config/tracktx_runs/params"))
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parents[2] / "results"))
    a = ap.parse_args()
    R = Path(a.results_dir)
    cores = cores_per_process(R)
    files = []
    for x in a.logs:
        x = Path(x)
        files += [x] if x.is_file() else sorted(p for p in x.iterdir() if p.is_file() and re.search(r"\.log(\.\d+)?$|\.attempt\d+\.log$", p.name))
    seen, per_ds = set(), {}
    for f in files:
        key, params, tasks = parse_log(f)
        if not params or key in seen or not tasks and key[0] is None:
            continue
        py = Path(a.params_dir) / f"{params}.yaml"
        if not py.exists():
            print(f"[skip] {f.name}: no parameter file {py.name}")
            continue
        seen.add(key)
        ds = Path(yaml.safe_load(py.read_text())["output_dir"]).name
        e = per_ds.setdefault(ds, {"invocations": 0, "tasks": []})
        e["invocations"] += 1
        e["tasks"] += tasks
        print(f"[info] {f.name}: {ds}, {len(tasks)} tasks logged")
    out = []
    for ds, e in per_ds.items():
        df = pd.DataFrame(e["tasks"], columns=["process", "name", "hash", "seconds"])
        df["cores"] = df.process.map(cores)
        miss = sorted(df[df.cores.isna()].process.unique())
        if miss:
            print(f"[warn] {ds}: no core count for {miss}; counted as 1")
            df["cores"] = df.cores.fillna(1)
        df["core_hours"] = df.seconds / 3600 * df.cores
        by = df.groupby("process").core_hours.sum().sort_values(ascending=False)
        tr = None
        tp = R / ds / "trace/trace.txt"
        if tp.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("pr", Path(__file__).with_name("pipeline_resources.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            tr = mod.summarize_trace(tp)
        out.append(dict(dataset_dir=ds, n_invocations=e["invocations"], n_tasks_logged=len(df), cpu_hours_from_logs=round(df.core_hours.sum(), 2),
                        top_process_from_logs=by.index[0], top_process_share=round(by.iloc[0] / by.sum(), 3),
                        cpu_hours_last_trace=round(tr["total_cpu_time_hours"], 2) if tr else None,
                        n_tasks_last_trace=tr["n_tasks"] if tr else None))
    res = pd.DataFrame(out).sort_values("dataset_dir")
    _, tabdir = common.script_output_dirs(a.outdir, "pipeline_resources")
    common.atomic_write_csv(res, tabdir / "resource_from_logs.tsv", sep="\t")
    print(res.to_string(index=False))
    print("Wrote", tabdir / "resource_from_logs.tsv")
    # final table: log-based CPU-hours with library count, input size and (complete traces only) peak memory; run pipeline_resources.py first
    rs = tabdir / "resource_summary.tsv"
    if rs.exists():
        s = pd.read_csv(rs, sep="\t")[["dataset_dir", "n_libraries", "input_fastq_gb", "trace_complete", "peak_rss_max_gb"]]
        f = s.merge(res[["dataset_dir", "n_invocations", "n_tasks_logged", "cpu_hours_from_logs", "top_process_from_logs"]], on="dataset_dir", how="left")
        f["peak_rss_max_gb"] = f["peak_rss_max_gb"].where(f["trace_complete"])   # peak memory is only in traces: unknown for a resumed run
        f["cpu_hours_per_library"] = (f.cpu_hours_from_logs / f.n_libraries).round(2)
        f["cpu_hours_per_gb_fastq"] = (f.cpu_hours_from_logs / f.input_fastq_gb).round(3)
        f["run_status"] = ["complete" if r.n_invocations == 1 and r.trace_complete else ("several invocations" if r.n_invocations > 1 else "unfinished") for r in f.itertuples()]
        common.atomic_write_csv(f.sort_values("cpu_hours_from_logs", ascending=False), tabdir / "resource_cost.tsv", sep="\t")
        print(f.sort_values("input_fastq_gb", ascending=False).round(2).to_string(index=False))
        print("Wrote", tabdir / "resource_cost.tsv")


if __name__ == "__main__":
    main()
