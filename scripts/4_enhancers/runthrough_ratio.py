#!/usr/bin/env python3
"""
runthrough_ratio.py -- how strong is the signal arriving at an enhancer, relative to the enhancer itself; and the example clusters that
replace two panels of the example figure.

R = signal density in the 10 kb on the side each strand comes from (1 kb next to the enhancer left out, other called enhancers cut out), both
strands, divided by the density at the enhancer (width at least 500 nt), in the condition where the enhancer's own signal is higher. R near 1:
the surroundings carry as much signal as the enhancer (run-through, a host gene or other nearby transcription; R cannot tell these apart).
An enhancer is flagged at R >= 0.5.

Replacement examples (panels REPLACE): the selection rule of scripts/4_enhancers/ecluster_figure_data.py, plus every member with a DESeq2
baseMean of at least MIN_MEMBER_READS and R below R_FLAG. These two requirements were added after the first examples had been looked at.

Outputs: data/ecluster_biology/{runthrough_ratio,ecluster_example_replacements}.tsv
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "lib"), str(HERE.parent / "lib")]
_s = importlib.util.spec_from_file_location("e42", HERE / "ecluster_biology.py")
e42 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(e42)
ana = e42.ana
import common  # noqa: E402

R_FLAG, MIN_MEMBER_READS = 0.5, 20
REPLACE = [("drosophila", "induced"), ("arabidopsis", "repressed")]


def pieces(lo, hi, st, en):
    """parts of [lo, hi) outside every enhancer interval (st sorted)"""
    out, cur = [], lo
    i = max(0, np.searchsorted(st, lo) - 5)
    while i < len(st) and st[i] < hi:
        if en[i] > cur:
            if st[i] > cur: out.append((cur, st[i]))
            cur = max(cur, en[i])
        i += 1
    if cur < hi: out.append((cur, hi))
    return out


def ratio(ds, conds, e, win=10000, skip=1000, mask=True):
    st,en,ch=e.start.to_numpy(float),e.end.to_numpy(float),e.chr.astype(str).to_numpy()
    pad=np.maximum(0,(500-(en-st))/2); a,b=np.maximum(st-pad,0),en+pad
    own,inc=[],[]
    for cond in conds:
        sig=ana.open_condition(ds,cond); O=np.zeros(len(e)); I=np.zeros(len(e))
        for c in np.unique(ch):
            ix=np.flatnonzero(ch==c)
            for key,lo in (("pos",np.maximum(st[ix]-skip-win,0)),("neg",en[ix]+skip)):
                hi=np.maximum(st[ix]-skip,1) if key=="pos" else lo+win
                hi=np.maximum(hi,lo+1)
                O[ix]+=np.nan_to_num(sig[key].genome_bins(c,np.c_[a[ix],b[ix]])[:,0])
                if not mask:
                    I[ix]+=np.nan_to_num(sig[key].genome_bins(c,np.c_[lo,hi])[:,0]); continue
                o=np.argsort(st[ix]); cs,ce=st[ix][o],en[ix][o]          # all called enhancers of this chromosome are cut out of the window
                P_=[pieces(l,h,cs,ce) for l,h in zip(lo,hi)]
                flat=np.array([q for p in P_ for q in p],float); who=np.repeat(np.arange(len(ix)),[len(p) for p in P_])
                dens=np.nan_to_num(sig[key].genome_bins(c,flat)[:,0]) if len(flat) else np.zeros(0)
                ln=flat[:,1]-flat[:,0] if len(flat) else np.zeros(0)
                tot=np.bincount(who,dens*ln,minlength=len(ix)); L=np.bincount(who,ln,minlength=len(ix))
                I[ix]+=np.where(L>=1000,tot/np.maximum(L,1),0)
        for x in sig.values(): x.close()
        own.append(O); inc.append(I)
    own,inc=np.array(own),np.array(inc); k=own.argmax(0); n=np.arange(len(e))
    return np.where(own[k,n]>0, inc[k,n]/np.maximum(own[k,n],1e-12), np.nan)

def replacement(dataset, direction, ratio_of):
    """The example row (columns of ecluster_examples.tsv) under the original rule plus the two member requirements; None if no cluster passes."""
    tdir = ana.TT / "results/tables/cross_species/ecluster_figure"
    h = pd.read_csv(tdir / "ecluster_histogram.tsv", sep="\t")
    mem = pd.read_csv(tdir / "ecluster_members.tsv", sep="\t", dtype={"chr": str})
    h, mem = h[h.dataset == dataset], mem[mem.dataset == dataset]
    mem = mem.assign(R=[ratio_of.get((c, s, e), np.nan) for c, s, e in zip(mem.chr, mem.start, mem.end)])
    good = mem.groupby("cluster").apply(lambda m: bool((m.baseMean >= MIN_MEMBER_READS).all() and (m.R < R_FLAG).all()), include_groups=False)
    h = h[h.cluster.map(good).fillna(False)]
    mappable = h.unique_frac >= 0.5
    sign = 1 if direction == "induced" else -1
    for conc, span, lfc, rule in ((0.8, 16000, 0.7, "strict"), (0.7, 25000, 0.5, "relaxed")):
        c = h[mappable & (h.n_enhancers >= 5) & (h.concordance >= conc) & (h.span <= span) & (h.mean_log2fc.abs() >= lfc) & (np.sign(h.median_log2fc) == sign)]
        if len(c):
            limit = 0.2 if (c.genic_frac <= 0.2).any() else c.genic_frac.min() + 0.2
            c = c[c.genic_frac <= limit].sort_values("signal", ascending=False)
            m = mem[mem.cluster == int(c.iloc[0].cluster)].sort_values("start")
            return dict(dataset=dataset, direction=direction, cluster=int(c.iloc[0].cluster), chr=m.chr.iloc[0], start=int(m.start.min()), end=int(m.end.max()),
                        n_enhancers=len(m), mean_log2fc=float(m.cluster_mean_log2fc.iloc[0]), genic_frac=float(m.genic.mean()), rule=rule,
                        n_passing=len(c), max_R=float(m.R.max()), min_baseMean=float(m.baseMean.min()),
                        enhancers=json.dumps([[int(a), int(b), round(float(l), 2), round(float(bm), 1)] for a, b, l, bm in zip(m.start, m.end, m.log2fc, m.baseMean)]))
    return None


def main():
    rows, picks = [], []
    for sp in e42.SPECIES:
        ds, e = e42.enhancers(sp)
        s = e42.sample(sp)
        e["R"] = ratio(ds, [s["baseline"], s["treated"]], e)
        rows.append(e[["chr", "start", "end", "cluster", "baseMean", "log2FoldChange", "R"]].assign(species=sp, dataset=ds))
        ratio_of = {(str(c), a, b): r for c, a, b, r in zip(e.chr, e.start, e.end, e.R)}
        for species, direction in REPLACE:
            if species == sp:
                got = replacement(ds, direction, ratio_of)
                print(sp, direction, "no cluster passes" if got is None else {k: v for k, v in got.items() if k != "enhancers"}, flush=True)
                if got:
                    picks.append(got)
        print(sp, "done", flush=True)
    common.atomic_write_csv(pd.concat(rows, ignore_index=True), e42.OUT / "runthrough_ratio.tsv", sep="\t")
    common.atomic_write_csv(pd.DataFrame(picks), e42.OUT / "ecluster_example_replacements.tsv", sep="\t")


if __name__ == "__main__":
    main()
