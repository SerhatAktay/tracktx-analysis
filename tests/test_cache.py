#!/usr/bin/env python3
"""A cached output is reused only while no input is newer. Run: python3 -I tests/test_cache.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "lib"))
from common import is_fresh  # noqa: E402

with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    (d / "tracks" / "3p").mkdir(parents=True)
    inp, out = d / "tracks" / "3p" / "a.bw", d / "out.bed"
    inp.write_text("x")
    assert not is_fresh(out, inp), "missing output is not fresh"
    out.write_text("y")
    os.utime(inp, (1000, 1000))
    os.utime(out, (2000, 2000))
    assert is_fresh(out, inp) and is_fresh(out, d / "tracks")
    os.utime(inp, (3000, 3000))
    assert not is_fresh(out, inp), "newer file input"
    assert not is_fresh(out, d / "tracks"), "newer file below a folder input"
    os.utime(inp, (1000, 1000))
    junk = d / "tracks" / "._a.bw"      # macOS metadata file on external disks
    junk.write_text("z")
    assert is_fresh(out, d / "tracks")
    try:
        is_fresh(out, d / "gone.bw")
        raise AssertionError("a missing input must raise")
    except FileNotFoundError:
        pass
print("ALL PASS")
