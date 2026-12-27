#!/usr/bin/env python3
"""TrackTx caller (orientation-fixed) on the merged baseline tracks of mouse MEF and Drosophila S2R+, with the settings of tuning_sweep.py (one changed at a time
from the pipeline default; automatic threshold for 'default' and 'fdr0.05'). Writes tracktx_other/<species>_<setting>.bed and .seconds."""
import os, shutil, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get("COMPARISON_DIR", ROOT / "results/comparison"))
DET = Path(os.environ.get("TRACKTX_DETECTOR", ROOT.parent / "TrackTx/bin/detect_divergent_transcription.py"))
assert len(sys.argv) == 2, "usage: run_tracktx_other.py <pipeline results>"
R = Path(sys.argv[1])
DS = {"mouse": ("mouse_MEF_GSE183243", "WT_control_0_merged"), "fly": ("drosophila_S2Rplus_GSE244231", "no_heat_shock_0_merged")}
SET = {"default": dict(fdr=0.7, thr=None), **{f"threshold{v}": dict(fdr=0.7, thr=v) for v in (2, 5, 10, 25, 50, 100)}, "fdr0.05": dict(fdr=0.05, thr=None)}
out = HERE / "tracktx_other"; out.mkdir(parents=True, exist_ok=True); (HERE / "work/tracks").mkdir(parents=True, exist_ok=True)
for sp, (ds, cond) in DS.items():
    tr = {}
    for s in ("pos", "neg"):
        dst = HERE / f"work/tracks/{sp}.{s}.bedgraph"
        if not dst.exists():
            shutil.copyfile(R / ds / "03_genome_tracks" / cond / "3p" / f"{cond}.3p.{s}.bedgraph", dst)
        tr[s] = dst
    for name, s in SET.items():
        bed = out / f"{sp}_{name}.bed"
        if bed.exists():
            continue
        cmd = [sys.executable, str(DET), "--sample", cond, "--pos", str(tr["pos"]), "--neg", str(tr["neg"]), "--out", str(bed), "--fdr", str(s["fdr"]), "--balance", "0.0",
               "--nt-window", "500", "--merge-gap", "150", "--bin-gap", "50", "--bg-window", "1000", "--target-peaks", "400000", "--calibration-sum-multiplier", "1.5", "--no-report", "--quiet"]
        if s["thr"]:
            cmd += ["--threshold", str(s["thr"]), "--sum-thr", str(1.5 * s["thr"])]
        t = time.time(); r = subprocess.run(cmd, capture_output=True, text=True); sec = time.time() - t
        assert r.returncode == 0, r.stderr[-800:]
        (out / f"{sp}_{name}.seconds").write_text(f"{sec:.1f}\n"); print(sp, name, f"{sec:.0f}s rc={r.returncode}", flush=True)
