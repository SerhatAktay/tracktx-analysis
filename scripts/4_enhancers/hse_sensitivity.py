#!/usr/bin/env python3
"""
hse_sensitivity.py -- Does the heat shock element (HSE) result depend on how the element is defined?

enhancer_profiles.py counts loci with three inverted repeats (GAAnnTTCnnGAA / TTCnnGAAnnTTC, either strand) within +/-300 nt of the +1
nucleotide of a promoter or the centre of an enhancer, induced against unchanged loci. The Drosophila result (not enriched) could
be a property of that strict definition, because fly HSEs are often degenerate. This script repeats the test with

  three repeats   the paper's definition
  two repeats     GAAnnTTC / TTCnnGAA (one inverted pair)
  three repeats, one mismatch   any of the non-n positions of the three-repeat pattern may differ once

each at +/-100, 300 and 500 nt, for every dataset with a heat shock contrast, and writes counts, shares and Fisher P.

Output: data/hse_sensitivity.tsv
"""
import importlib.util
import itertools
import re
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import ana  # noqa: E402

spec = importlib.util.spec_from_file_location("enh08", HERE / "enhancer_profiles.py")
enh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enh)


def one_mismatch(core):
    """Regex alternation of a motif with '.' wildcards and at most one substitution at a fixed letter."""
    alts = {core}
    for i, ch in enumerate(core):
        if ch != ".":
            alts.update(core[:i] + sub + core[i + 1:] for sub in "ACGT" if sub != ch)
    return "|".join(sorted(alts))


DEFS = {
    "three repeats": re.compile(r"GAA..TTC..GAA|TTC..GAA..TTC"),
    "two repeats": re.compile(r"GAA..TTC|TTC..GAA"),
    "three repeats, one mismatch": re.compile(one_mismatch("GAA..TTC..GAA") + "|" + one_mismatch("TTC..GAA..TTC")),
}


def count(fa, loci, rx, w):
    hit = tot = 0
    for r in loci.itertuples():
        lo = int(r.pos) - w
        if lo < 0 or r.chr not in fa:
            continue
        sq = str(fa[r.chr][lo:int(r.pos) + w]).upper()
        if len(sq) != 2 * w:
            continue
        tot += 1
        hit += bool(rx.search(sq))
    return hit, tot


def main():
    from pyfaidx import Fasta
    sams = [s for s in ana.samples() if ana.DATA.joinpath(s["dataset"], "calls_enh.tsv.gz").exists()]
    hs = [s for s in sams if s["treated"] and ana.ready(s)]
    rows = []
    for s in hs:
        print("loci", s["species"], flush=True)
        cache = {s["species"]: enh.build_cache(s)}
        build, _ = ana.genes_for(s["dataset"])
        fa = Fasta(str(ana.fasta_for(s["dataset"], build)))
        for what, ind, un in enh.hse_sets(s, cache):
            if len(ind) < 15 or len(un) < 15:
                continue
            for (dname, rx), w in itertools.product(DEFS.items(), (100, 300, 500)):
                a, na = count(fa, ind, rx, w)
                b, nb = count(fa, un, rx, w)
                p = fisher_exact([[a, na - a], [b, nb - b]])[1]
                rows.append({"species": s["species"], "locus": what, "definition": dname, "window_nt": w, "n_induced": na, "hse_induced": a,
                             "share_induced": a / na, "n_unchanged": nb, "hse_unchanged": b, "share_unchanged": b / nb,
                             "odds_ratio": ((a + .5) / (na - a + .5)) / ((b + .5) / (nb - b + .5)), "fisher_p": p})
                print(s["species"], what, dname, w, round(a / na, 3), round(b / nb, 3), f"{p:.1e}", flush=True)
    pd.DataFrame(rows).to_csv(ana.DATA / "hse_sensitivity.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
