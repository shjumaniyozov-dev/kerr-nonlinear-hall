"""Produce the exact (Teukolsky) and semiclassical eigenphase data of the paper.

usage: python run_exact.py part      part = strong | asym | order | spin2 | inclined
Each row is appended to data_<part>.csv as soon as it is computed.
"""
import csv
import os
import sys
import mpmath as mp
import teukolsky as T
import wkb_kerr as K

mp.mp.dps = 25
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(OUT, exist_ok=True)


def row(a, w, l, m, s=1):
    L = mp.mpf(l) + mp.mpf("0.5")
    ex = T.phase_difference(l, m, a, w, s=s)
    sc = K.eigenphase_shift(L, m, a, w, s)
    try:
        sl = K.slow_rotation(L, m, a, w, s)
    except Exception:
        sl = mp.nan
    b = L / w
    return [s, a, w, l, m, "%.6f" % float(b), "%.12e" % float(ex),
            "%.12e" % float(sc), "%.12e" % float(sl)]


def jobs(part):
    if part == "strong":
        w = 10
        for a, sg, bs in ((0, 1, (5.35, 5.6, 6, 6.6, 7.5, 9, 11, 14, 18, 24, 32)),
                          (0.9, 1, (3.05, 3.25, 3.6, 4.1, 5, 6.2, 8, 11, 15, 20, 28)),
                          (0.9, -1, (6.95, 7.15, 7.5, 8.2, 9.2, 11, 13, 16, 20, 26, 34))):
            for b in bs:
                l = int(round(b * w - 0.5))
                yield (a, w, l, sg * l)
    if part == "asym":
        w = 10
        for a in (0.1, 0.5, 0.9):
            for b in (8, 10, 13, 17, 22, 30, 40):
                l = b * w
                for sg in (1, -1):
                    yield (a, w, l, sg * l)
    if part == "order":
        for a, sg in ((0, 1), (0.9, 1), (0.9, -1)):
            for w in (2, 4, 8, 16, 32):
                l = int(10 * w)
                yield (a, w, l, sg * l)
    if part == "inclined":
        for a in (0.5, 0.9):
            for m in (80, 60, 40, 20, 0, -20, -40, -60, -80):
                yield (a, 8, 80, m)
    if part == "spin2":
        for a, sg in ((0, 1), (0.5, 1), (0.5, -1), (0.9, 1), (0.9, -1)):
            yield (a, 8, 80, sg * 80, 2)


if __name__ == "__main__":
    part = sys.argv[1]
    fn = os.path.join(OUT, "data_%s.csv" % part)
    with open(fn, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["s", "a", "omega", "l", "m", "b", "exact", "semiclassical", "slow_rotation"])
        for j in jobs(part):
            r = row(*j)
            cw.writerow(r)
            f.flush()
            print(r, flush=True)
