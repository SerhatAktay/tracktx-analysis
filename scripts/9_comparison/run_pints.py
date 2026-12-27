#!/usr/bin/env python3
"""Run PINTS 1.3.0 at the fixed operating points on one BAM; log wall time and peak memory.
usage: run_pints.py BAM TAG [--threads 8] [--only name ...]   -> pints/<TAG>/<point>/, pints/timing.tsv"""
import argparse, os, re, shutil, subprocess, time
from pathlib import Path
HERE = Path(os.environ.get("COMPARISON_DIR", Path(__file__).resolve().parents[2] / "results/comparison"))
PINTS = os.environ.get("PINTS_CALLER") or shutil.which("pints_caller") or "pints_caller"
POINTS = {"default": [], "sensitive": ["--sensitive"], "strict": ["--fdr-target", "0.01", "--stringent-pairs-only"],
          "topthr085": ["--top-peak-threshold", "0.85"], "nosmall": ["--disable-small"]}
ap = argparse.ArgumentParser(); ap.add_argument("bam"); ap.add_argument("tag"); ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--only", nargs="*"); ap.add_argument("--extra", nargs="*", default=[]); ap.add_argument("--exp", default="PROseq")
a = ap.parse_args()
for name, flags in POINTS.items():
    if a.only and name not in a.only:
        continue
    out = HERE / "pints" / a.tag / name
    if list(out.glob("*_divergent_peaks.bed")):
        continue
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["/usr/bin/time", "-l", PINTS, "--bam-file", a.bam, "--save-to", str(out), "--file-prefix", "p",
           "--exp-type", a.exp, "--thread", str(a.threads), "--dont-check-updates", *flags, *a.extra]
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t
    (out / "stderr.txt").write_text(r.stderr)
    mem = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    with open(HERE / "pints/timing.tsv", "a") as f:
        f.write(f"{a.tag}\t{name}\t{a.threads}\t{wall:.1f}\t{int(mem[1]) / 1e9 if mem else ''}\t{r.returncode}\n")
    print(a.tag, name, f"{wall:.0f}s", "rc", r.returncode, flush=True)
