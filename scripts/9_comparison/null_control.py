#!/usr/bin/env python3
"""Null control: break the plus/minus pairing and count the calls that remain.
K562 baseline, chr21. The minus-strand signal is moved 50 kb downstream (reads of the BAM for PINTS; bedGraph rows for TrackTx), which keeps depth and
local signal on each strand but destroys real divergent pairs. Calls on the shifted data are false by construction (apart from chance pairs);
the ratio to the calls on the unshifted data is the empirical false-call rate at each operating point. Also writes a swapped-orientation control
(plus and minus exchanged) that tests whether a tool calls convergent pairs.
usage: null_control.py --results <pipeline results>   (run with the evaluation env python)  -> results/null_control.tsv"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path
import pandas as pd, pysam

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("COMPARISON_DIR", ROOT / "results/comparison"))
W = HERE / "work/null"
SHIFTS = (50_000, 250_000, 1_000_000)
DETECTOR = Path(os.environ.get("TRACKTX_DETECTOR", ROOT.parent / "TrackTx/bin/detect_divergent_transcription.py"))
PINTS = os.environ.get("PINTS_CALLER") or shutil.which("pints_caller") or "pints_caller"
# the automatic threshold is calibrated on the whole genome (3 reads for K562 baseline), so it is passed explicitly for a one-chromosome run
TT = {"default": dict(fdr=0.7, thr=3), "threshold2": dict(fdr=0.7, thr=2), "threshold10": dict(fdr=0.7, thr=10), "fdr0.05": dict(fdr=0.05, thr=3)}
PT = {"default": [], "sensitive": ["--sensitive"], "strict": ["--fdr-target", "0.01", "--stringent-pairs-only"]}


def shifted_bam(src, dst, mode, SHIFT=0):
    """mode 'shift': reverse reads +50 kb; 'swap': strand flag flipped (plus<->minus), position kept."""
    with pysam.AlignmentFile(src, "rb") as i, pysam.AlignmentFile(str(dst) + ".unsorted.bam", "wb", header=i.header) as o:
        size = {s["SN"]: s["LN"] for s in i.header["SQ"]}
        for r in i.fetch(until_eof=True):
            if mode == "shift" and r.is_reverse:
                if r.reference_start + SHIFT + r.query_length >= size[r.reference_name]:
                    continue
                r.reference_start += SHIFT
            elif mode == "swap":
                r.is_reverse = not r.is_reverse
            o.write(r)
    pysam.sort("-o", str(dst), str(dst) + ".unsorted.bam"); pysam.index(str(dst)); os.remove(str(dst) + ".unsorted.bam")


def chr_bedgraph(path, chrom):
    d = pd.read_csv(path, sep="\t", header=None, names=["chr", "start", "end", "v"], dtype={"chr": str})
    return d[d.chr == chrom]


def run_tt(name, pos, neg, setting):
    s = TT[setting]
    out = W / f"tt_{name}_{setting}.bed"
    cmd = [sys.executable, str(DETECTOR), "--sample", name, "--pos", str(pos), "--neg", str(neg), "--out", str(out), "--fdr", str(s["fdr"]), "--balance", "0.0",
           "--nt-window", "500", "--merge-gap", "150", "--bin-gap", "50", "--bg-window", "1000", "--target-peaks", "400000", "--calibration-sum-multiplier", "1.5", "--no-report", "--quiet"]
    if s["thr"]:
        cmd += ["--threshold", str(s["thr"]), "--sum-thr", str(1.5 * s["thr"])]
    t = time.time(); subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL); sec = time.time() - t
    return (len(pd.read_csv(out, sep="\t", header=None)) if out.stat().st_size else 0), sec


def run_pints(name, bam, point):
    out = W / f"pints_{name}_{point}"; out.mkdir(exist_ok=True)
    cmd = [str(PINTS), "--bam-file", str(bam), "--save-to", str(out), "--file-prefix", "p", "--exp-type", "PROseq", "--thread", "4", "--dont-check-updates", *PT[point]]
    t = time.time(); subprocess.run(cmd, check=True, capture_output=True); sec = time.time() - t
    f = next(out.glob("p_*_divergent_peaks.bed"))
    d = pd.read_csv(f, sep="\t", header=None)
    n = int(d[3].str.contains("Stringent").sum()) if point == "strict" else len(d)      # strict point reports the stringent tier
    return n, sec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
    W.mkdir(parents=True, exist_ok=True)
    base = Path(a.results) / "human_K562_GSE89230_2017/03_genome_tracks/no_heat_shock_0_merged/3p"
    pos = chr_bedgraph(base / "no_heat_shock_0_merged.3p.pos.bedgraph", "chr21")
    neg = chr_bedgraph(base / "no_heat_shock_0_merged.3p.neg.bedgraph", "chr21")
    paths = {"real": (W / "pos_real.bedgraph", W / "neg_real.bedgraph"), "swap": (W / "neg_swap_as_pos.bedgraph", W / "pos_swap_as_neg.bedgraph")}
    for sh in SHIFTS:
        paths[f"shift{sh // 1000}kb"] = (W / "pos_real.bedgraph", W / f"neg_shift{sh // 1000}kb.bedgraph")
        neg.assign(start=neg.start + sh, end=neg.end + sh).to_csv(paths[f"shift{sh // 1000}kb"][1], sep="\t", header=False, index=False)
    pos.to_csv(paths["real"][0], sep="\t", header=False, index=False); neg.to_csv(paths["real"][1], sep="\t", header=False, index=False)
    neg.assign(v=neg.v.abs()).to_csv(paths["swap"][0], sep="\t", header=False, index=False)       # minus signal presented as the plus strand
    pos.assign(v=-pos.v.abs()).to_csv(paths["swap"][1], sep="\t", header=False, index=False)
    src = HERE / "work/k562_nhs_chr21.bam"
    bams = {"real": src}
    for m in [k for k in paths if k != "real"]:
        bams[m] = W / f"k562_chr21_{m}.bam"
        if not bams[m].exists():
            shifted_bam(src, bams[m], "swap" if m == "swap" else "shift", int(m[5:-2]) * 1000 if m.startswith("shift") else 0)
    rows = []
    for cond in paths:
        for s in TT:
            n, sec = run_tt(cond, *paths[cond], s); rows.append(("TrackTx", s, cond, n, sec)); print(rows[-1], flush=True)
        for p in PT:
            n, sec = run_pints(cond, bams[cond], p); rows.append(("PINTS", p, cond, n, sec)); print(rows[-1], flush=True)
    d = pd.DataFrame(rows, columns=["tool", "point", "data", "calls", "seconds"])
    w = d.pivot_table(index=["tool", "point"], columns="data", values="calls").reset_index()
    for c in [c for c in w.columns if c not in ("tool", "point", "real")]:
        w[c + "_over_real"] = w[c] / w["real"]
    (HERE / "results").mkdir(exist_ok=True)
    d.to_csv(HERE / "results/null_control_raw.tsv", sep="\t", index=False); w.to_csv(HERE / "results/null_control.tsv", sep="\t", index=False)
    print(w.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
