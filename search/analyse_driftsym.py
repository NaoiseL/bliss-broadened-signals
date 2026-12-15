#!/usr/bin/env python3
# VERSION_TAG: analyse-driftsym-v1
"""
Drift dependence, re-measured on the SAME basis as Section 7 (both detectors blind over the
full clean band, matched 1% false-alarm rate, drift search = |drift| + 0.5).

This tests three claims from the original drift study, which used the older and more generous
convention:
  1. both searches IMPROVE with drift (desmear averages noise down while the signal persists)
  2. the bank's advantage erodes but survives, retaining 60-80% out to 2 Hz/s
  3. a broad-signal CEILING near 180 channels, beyond which drift makes the bank WORSE than
     its own stationary performance, because the smeared signal outgrows the widest template
Prints the bracketing check for every fit -- an unbracketed logistic extrapolates and returns
confident nonsense, which has caught this project twice.
"""
import os
import numpy as np, pandas as pd

RES = '/home/lowryn/bliss-project/results/'
WIDTHS = [20, 90, 300]
DRIFTS = [0, 2, 4, 8]
FLOOR_PCT = 99.0

def irls(x, y):
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(300):
        e = np.clip(X @ b, -500, 500)
        p = 1/(1+np.exp(-e)); W = np.maximum(p*(1-p), 1e-12)
        z = e + (y-p)/W
        A = X.T @ (W[:, None]*X) + 1e-8*np.eye(2)
        try: nb = np.linalg.solve(A, X.T @ (W*z))
        except np.linalg.LinAlgError: return None
        if not np.all(np.isfinite(nb)): return None
        if np.max(np.abs(nb-b)) < 1e-11: b = nb; break
        b = nb
    return b

def s50(s, h):
    h = np.asarray(h, float)
    if h.min() == h.max(): return np.nan
    b = irls(np.log10(np.asarray(s, float)), h)
    return float(10**(-b[0]/b[1])) if (b is not None and b[1] > 0) else np.nan

def rungs(d, col, bar):
    return sum(1 for s in sorted(d.snr.unique())
               if 0.05 < (d[d.snr == s][col] >= bar).mean() < 0.95)

bank, std, gain = {}, {}, {}
print("%-6s %-6s %10s %10s %8s   %s" % ("width","drift","bank","standard","gain","rungs b/s"))
print("-"*72)
for w in WIDTHS:
    for dr in DRIFTS:
        base = RES + 'highdrift_bank_ds_w%d_d%d' % (w, dr)
        if not os.path.exists(base + '.csv'):
            print("%-6d %-6d  (missing)" % (w, dr)); continue
        d = pd.read_csv(base + '.csv')
        n = pd.read_csv(base + '_noise.csv')
        bf = float(np.percentile(n.bank.values, FLOOR_PCT))
        sf = float(np.percentile(n.standard.values, FLOOR_PCT))
        b = s50(d.snr.values, (d.bank.values >= bf).astype(float))
        s = s50(d.snr.values, (d.standard.values >= sf).astype(float))
        nb, ns = rungs(d,'bank',bf), rungs(d,'standard',sf)
        warn = "  <-- UNDER-BRACKETED" if (nb < 2 or ns < 2) else ""
        g = s/b if np.isfinite(s) and np.isfinite(b) and b > 0 else np.nan
        bank[(w,dr)], std[(w,dr)], gain[(w,dr)] = b, s, g
        print("%-6d %-6d %10.1f %10.1f %8s   %d / %d%s"
              % (w, dr, b, s, ("%.2fx"%g) if np.isfinite(g) else "-", nb, ns, warn))

print("\n=== CLAIM 1: do BOTH searches improve with drift? ===")
for w in WIDTHS:
    b0, s0 = bank.get((w,0), np.nan), std.get((w,0), np.nan)
    print("  w=%-4d bank %s" % (w, "  ".join("d%d %+.0f%%" % (dr, 100*(bank.get((w,dr),np.nan)-b0)/b0)
          for dr in DRIFTS if np.isfinite(bank.get((w,dr),np.nan)))))
    print("        std  %s" % "  ".join("d%d %+.0f%%" % (dr, 100*(std.get((w,dr),np.nan)-s0)/s0)
          for dr in DRIFTS if np.isfinite(std.get((w,dr),np.nan))))
print("  (negative = threshold fell = detector IMPROVED)")

print("\n=== CLAIM 2: does the bank's advantage erode but survive? ===")
for w in WIDTHS:
    g0 = gain.get((w,0), np.nan)
    row = "  w=%-4d " % w
    for dr in DRIFTS:
        g = gain.get((w,dr), np.nan)
        row += "d%d %s  " % (dr, ("%.2fx"%g) if np.isfinite(g) else "-")
    if np.isfinite(g0) and g0 > 1:
        gl = gain.get((w,DRIFTS[-1]), np.nan)
        if np.isfinite(gl):
            row += "  edge kept at d%d: %.0f%%" % (DRIFTS[-1], 100*(gl-1)/(g0-1))
    print(row)

print("\n=== CLAIM 3: is there a broad-signal ceiling? ===")
print("  (bank threshold vs its OWN stationary value -- rising = drift HURTS the bank)")
for w in WIDTHS:
    b0 = bank.get((w,0), np.nan)
    print("  w=%-4d %s" % (w, "  ".join("d%d %6.1f (%+.0f%%)"
          % (dr, bank.get((w,dr),np.nan), 100*(bank.get((w,dr),np.nan)-b0)/b0)
          for dr in DRIFTS if np.isfinite(bank.get((w,dr),np.nan)))))
