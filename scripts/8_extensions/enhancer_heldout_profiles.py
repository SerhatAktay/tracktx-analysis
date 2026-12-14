#!/usr/bin/env python3
"""
enhancer_heldout_profiles.py -- induced / unchanged / repressed enhancer profiles with sorting and drawing on different libraries.

Same enhancer regions as enh_mat.npz (response set), and the same reads as the pipeline tracks (every mapped
alignment of the main BAM, no extra MAPQ filter). Replicate pair r sorts them (log2 heat/baseline of 3'-end counts in the region:
induced > log2 1.5, repressed < -log2 1.5, unchanged within log2 1.25; >= 10 reads in the sorting pair), the OTHER pair is profiled; both
directions are stacked. One global factor per species puts the treated/baseline ratio on the scale of the merged (spike-in) tracks.
Writes results/tables/extensions/enhancer_heldout/<species>.npz and counts.tsv, with the correlation to the merged-track profile as a check.
"""
import importlib.util, re, subprocess, sys
from array import array
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib")); import ana
def mod(n, p):
    s = importlib.util.spec_from_file_location(n, HERE.parent / p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
r28 = mod("r28", "3_pausing/pause_peak_replicates.py")
OUT = ana.TT / "results/tables/extensions/enhancer_heldout"
CIG = re.compile(r"(\d+)([MDN=X])")
EDGES = ana.ENH_EDGES
SPS = ["human", "mouse", "dog", "drosophila", "arabidopsis"]

def library(job):
    """(raw pos, raw neg) read-end matrices, regions x bins, one library; read-end rule of the assay."""
    bam, end, chrom, centre = job
    pos = {}
    p = subprocess.Popen(["samtools", "view", "-F", "4", str(bam)], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        x = line.split("\t", 6); flag = int(x[1])
        a = int(x[3]) - 1; rev = bool(flag & 16)
        b = a + sum(int(n) for n, _ in CIG.findall(x[5])) - 1
        v = (a if rev else b) if end == "3p" else (b if rev else a)
        k = (x[2], rev)
        if k not in pos: pos[k] = array("i")
        pos[k].append(v)
    assert p.wait() == 0
    pos = {k: np.sort(np.frombuffer(v, dtype=np.int32)) for k, v in pos.items()}
    out = []
    for rev in (False, True):
        m = np.zeros((len(chrom), len(EDGES) - 1), np.float32)
        for i, (c, mid) in enumerate(zip(chrom, centre)):
            v = pos.get((c, rev))
            if v is not None: m[i] = np.diff(np.searchsorted(v, mid + EDGES))
        out.append(m)
    return out

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    sams = {s["species"]: s for s in ana.samples(heat_shock_only=True)}
    with Pool(4) as pool:
        for sp in SPS:
            ds = sams[sp]["dataset"]
            z = np.load(ana.DATA / ds / "enh_mat.npz", allow_pickle=True)
            ids = [re.match(r"(.*):(\d+)-(\d+)$", s).groups() for s in z["resp_id"].astype(str)]
            chrom = [c for c, _, _ in ids]; centre = np.array([(int(a) + int(b)) // 2 for _, a, b in ids])
            half = np.array([max((int(b) - int(a)) // 2, 10) for _, a, b in ids])
            bams = {k: v for k, v in r28.sample_dirs(ds).items() if k[1] in (1, 2)}
            assert len(bams) == 4, (ds, bams)
            f = OUT / f"lib_{sp}.npz"
            if f.exists():
                L = dict(np.load(f))
            else:
                res = pool.map(library, [(v, ana.signal_end(ds), chrom, centre) for v in bams.values()])
                L = {f"{k}{r}_{s}": m[i] for (k, r), m in zip(bams, res) for i, s in enumerate(("fwd", "rev"))}
                np.savez_compressed(f, **L)
            # which read orientation is the plus strand: decided against the merged baseline tracks
            merged = np.nan_to_num(z["resp_b_pos"]).sum(0)
            fwd = (L["base1_fwd"] + L["base2_fwd"]).sum(0); rev = (L["base1_rev"] + L["base2_rev"]).sum(0)
            cf, cr = np.corrcoef(merged, fwd)[0, 1], np.corrcoef(merged, rev)[0, 1]
            P, N = ("fwd", "rev") if cf >= cr else ("rev", "fwd")
            mid = (EDGES[:-1] + EDGES[1:]) / 2
            inside = np.abs(mid)[None, :] <= half[:, None]
            cnt = {(k, r): ((L[f"{k}{r}_fwd"] + L[f"{k}{r}_rev"]) * inside).sum(1) for k in ("base", "trt") for r in (1, 2)}
            mb = np.nansum(z["resp_b_pos"]) + np.nansum(z["resp_b_neg"]); ms = np.nansum(z["resp_s_pos"]) + np.nansum(z["resp_s_neg"])
            tot = {k: sum((L[f"{k}{r}_fwd"] + L[f"{k}{r}_rev"]).sum() for r in (1, 2)) for k in ("base", "trt")}
            factor = (abs(ms) / abs(mb)) / (tot["trt"] / tot["base"])
            stack = {}
            for sort, draw in ((1, 2), (2, 1)):
                lfc = np.log2((cnt["trt", sort] * factor + 1) / (cnt["base", sort] + 1))
                ok = cnt["trt", sort] + cnt["base", sort] >= 10
                for cls, sel in (("induced", lfc > np.log2(1.5)), ("repressed", lfc < -np.log2(1.5)), ("unchanged", np.abs(lfc) <= np.log2(1.25))):
                    sel = sel & ok
                    mats = [L[f"base{draw}_{P}"][sel], L[f"base{draw}_{N}"][sel], L[f"trt{draw}_{P}"][sel] * factor, L[f"trt{draw}_{N}"][sel] * factor]
                    stack.setdefault(cls, []).append(mats)
                    b, s = mats[0].sum() + mats[1].sum(), mats[2].sum() + mats[3].sum()
                    rows.append(dict(species=sp, sorted_on=sort, drawn_on=draw, cls=cls, n=int(sel.sum()), log2_in_other_pair=np.log2((s + 1) / (b + 1)),
                                     strand_r=max(cf, cr), strand_other_r=min(cf, cr), factor=factor))
            np.savez_compressed(OUT / f"{sp}.npz", **{f"{c}_{i}": np.concatenate([d[i] for d in v]) for c, v in stack.items() for i in range(4)})
            pd.DataFrame(rows).to_csv(OUT / "counts.tsv", sep="\t", index=False)
            print(sp, "done", flush=True)

if __name__ == "__main__":
    main()
