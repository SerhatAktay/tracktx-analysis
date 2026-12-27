#!/usr/bin/env python3
"""Timing on an otherwise idle machine (run only when no other job is running): K562 baseline.
chr21 subset (6.68 M reads): PINTS default at 1, 4 and 16 threads vs TrackTx track generation (bedtools genomecov, as in module 06) + detector (default settings, threshold 3).
Full genome: TrackTx genomecov + detector on the full merged BAM/tracks; PINTS default on the full BAM at 16 threads with --full-pints.
Wall time and peak memory from /usr/bin/time -l.  -> results/timing_clean.tsv"""
import argparse, os, re, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("COMPARISON_DIR", ROOT / "results/comparison"))
BT = "bedtools"
DET = Path(os.environ.get("TRACKTX_DETECTOR", ROOT.parent / "TrackTx/bin/detect_divergent_transcription.py"))
PINTS = os.environ.get("PINTS_CALLER") or shutil.which("pints_caller") or "pints_caller"
W = HERE / "work/timing"; W.mkdir(parents=True, exist_ok=True)
rows = []


def timed(label, scope, cmd, shell=False):
    full = ["/usr/bin/time", "-l"] + (["sh", "-c", cmd] if shell else cmd)
    t = time.time(); r = subprocess.run(full, capture_output=True, text=True); wall = time.time() - t
    m = re.search(r"(\d+)\s+maximum resident set size", r.stderr)
    rows.append((scope, label, round(wall, 1), round(int(m[1]) / 1e9, 2) if m else "", r.returncode)); print(rows[-1], flush=True)


ap = argparse.ArgumentParser(); ap.add_argument("--full-pints", action="store_true"); ap.add_argument("--full", action="store_true"); a = ap.parse_args()
sub = HERE / "work/k562_nhs_chr21.bam"
for thr in (1, 4, 16):
    out = W / f"pints_chr21_t{thr}"; out.mkdir(exist_ok=True)
    timed(f"PINTS default, {thr} thread(s)", "chr21", [PINTS, "--bam-file", str(sub), "--save-to", str(out), "--file-prefix", "p", "--exp-type", "PROseq", "--thread", str(thr), "--dont-check-updates"])
def tracktx(bam, scope, tag):
    timed("TrackTx tracks (genomecov, + strand)", scope, f"{BT} genomecov -ibam {bam} -3 -strand + -bg | LC_ALL=C sort -k1,1 -k2,2n > {W}/{tag}.pos.bedgraph", shell=True)
    timed("TrackTx tracks (genomecov, - strand)", scope, f"{BT} genomecov -ibam {bam} -3 -strand - -bg -scale -1 | LC_ALL=C sort -k1,1 -k2,2n > {W}/{tag}.neg.bedgraph", shell=True)
    timed("TrackTx detector, default (threshold 3)", scope, [sys.executable, str(DET), "--sample", tag, "--pos", str(W / f"{tag}.pos.bedgraph"), "--neg", str(W / f"{tag}.neg.bedgraph"), "--out", str(W / f"{tag}.bed"),
          "--fdr", "0.7", "--balance", "0.0", "--nt-window", "500", "--merge-gap", "150", "--bin-gap", "50", "--bg-window", "1000", "--target-peaks", "400000",
          "--calibration-sum-multiplier", "1.5", "--no-report", "--quiet", "--threshold", "3", "--sum-thr", "4.5"])
tracktx(sub, "chr21", "chr21")
if a.full:
    tracktx(HERE / "bams/k562_nhs.bam", "full genome", "full")
if a.full_pints:
    out = W / "pints_full_t16"; out.mkdir(exist_ok=True)
    timed("PINTS default, 16 threads", "full genome", [PINTS, "--bam-file", str(HERE / "bams/k562_nhs.bam"), "--save-to", str(out), "--file-prefix", "p", "--exp-type", "PROseq", "--thread", "16", "--dont-check-updates"])
(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results/timing_clean.tsv", "w") as f:
    f.write("scope\tstep\twall_seconds\tpeak_GB\treturncode\n"); f.writelines("\t".join(map(str, r)) + "\n" for r in rows)
