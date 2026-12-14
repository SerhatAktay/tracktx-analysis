#!/usr/bin/env python3
"""
compute_cost_table.py -- compute cost of the TrackTx runs of the nine datasets in one table (supplementary table 'compute_cost').

Assembles the tables written by scripts/0_cohort/pipeline_resources.py (trace based) and pipeline_resources_from_logs.py (CPU-hours from the Nextflow
logs of every invocation, so resumed runs are counted in full). Per dataset: libraries, FASTQ size, invocations, tasks, CPU-hours (duration x cores),
CPU-hours per library and per GB of FASTQ, the process with the most time, and the largest peak resident memory of a task. Peak memory is given only
where the trace of the run is complete (a resumed run's trace holds the tasks of its last invocation only). Where the logs of a run are not available
(rice) the complete trace is used and the source column says so.

Run: python3 compute_cost_table.py        Output: results/tables/supplement/compute_cost.tsv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/tables/cross_species/pipeline_resources"
OUT = ROOT / "results/tables/supplement/compute_cost.tsv"
ORDER = [("human_K562_GSE89230_2017", "K562 heat shock"), ("human_K562_GSE96869_celastrol", "K562 celastrol"), ("dog_DH82_GSE274105", "Dog DH82"),
         ("mouse_MEF_GSE183243", "Mouse MEF"), ("drosophila_S2Rplus_GSE244231", "Drosophila S2R+"), ("arabidopsis_GSE128698", "Arabidopsis"),
         ("maize_GSE114758", "Maize"), ("cassava_GSE114758", "Cassava"), ("rice_PRJNA586887", "Rice")]

cost = pd.read_csv(R / "resource_cost.tsv", sep="\t").set_index("dataset_dir")
summ = pd.read_csv(R / "resource_summary.tsv", sep="\t").set_index("dataset_dir")
rows = []
for ds, name in ORDER:
    s = summ.loc[ds]
    c = cost.loc[ds] if ds in cost.index else None
    from_logs = c is not None and pd.notna(c.cpu_hours_from_logs)
    if from_logs:
        cpu, tasks, inv, top, src = c.cpu_hours_from_logs, c.n_tasks_logged, c.n_invocations, c.top_process_from_logs, "Nextflow logs of all invocations"
    else:
        assert bool(s.trace_complete), f"{ds}: no logs and an incomplete trace"
        cpu, tasks, inv, top, src = s.total_cpu_time_hours, s.n_tasks, np.nan, s.top_process, "trace of the complete run (logs not available)"
    rows.append({"dataset": name, "libraries": int(s.n_libraries), "fastq_gb": round(s.input_fastq_gb, 1), "invocations": inv, "tasks": int(tasks),
                 "cpu_hours": round(cpu, 2), "cpu_hours_per_library": round(cpu / s.n_libraries, 2), "cpu_hours_per_gb_fastq": round(cpu / s.input_fastq_gb, 2),
                 "process_with_most_time": top, "peak_memory_gb_largest_task": round(s.peak_rss_max_gb, 1) if bool(s.trace_complete) else np.nan,
                 "trace_complete": bool(s.trace_complete), "source": src})
d = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(OUT, sep="\t", index=False)
print(d.drop(columns=["source"]).to_string(index=False))
print(f"cpu-hours per library {d.cpu_hours_per_library.min():.2f}-{d.cpu_hours_per_library.max():.2f}; per GB {d.cpu_hours_per_gb_fastq.min():.2f}-{d.cpu_hours_per_gb_fastq.max():.2f}; "
      f"peak memory {d.peak_memory_gb_largest_task.min():.1f}-{d.peak_memory_gb_largest_task.max():.1f} GB over {int(d.peak_memory_gb_largest_task.notna().sum())} complete traces")
print("wrote", OUT)
