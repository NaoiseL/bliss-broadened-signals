#!/usr/bin/env python3
# VERSION_TAG: analyse-symmetric-v2-matchedfa
"""
Gain vs width from the SYMMETRIC blind-search run (both detectors scan the full clean band).

Reports, per width:
  bank / standard SNR50 with bootstrap CIs, the gain, and -- critically -- how many SNR rungs
  fall inside each detector's transition. A fit with fewer than ~2 rungs in transition is
  EXTRAPOLATING and its number must not be quoted. That failure has produced confident
  nonsense twice in this project, so it is checked automatically here.
"""
import numpy as np, pandas as pd, os

RES = '/home/lowryn/bliss-project/results/'
WIDTHS = [1, 3, 8, 20, 50, 90, 150, 220, 300]
FLOOR_PCT = 99.0   # matched false-alarm rate: BOTH detectors at this pct of their own noise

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
    if b is None or b[1] <= 0: return np.nan
    return float(10**(-b[0]/b[1]))

def ci(s, h, n=1500, seed=0):
    rng = np.random.default_rng(seed); out = []
    s = np.asarray(s, float); h = np.asarray(h, float); N = len(s)
    for _ in range(n):
        i = rng.integers(0, N, N)
        v = s50(s[i], h[i])
        if np.isfinite(v): out.append(v)
    if len(out) < 50: return (np.nan, np.nan)
    return tuple(float(v) for v in np.percentile(out, [2.5, 97.5]))

def rungs_in_transition(d, col, bar):
    n = 0
    for s in sorted(d.snr.unique()):
        r = (d[d.snr == s][col] >= bar).mean()
        if 0.05 < r < 0.95: n += 1
    return n

print("SYMMETRIC BLIND SEARCH -- gain vs width   (both detectors scan the full clean band)")
print("MATCHED false-alarm rate: both detectors at the %.0fth pct of their own pure noise" % FLOOR_PCT)
print()
print("%-6s %8s  %-22s %-22s %8s   %s" % ("width", "floor", "bank SNR50 [95% CI]",
                                          "standard SNR50 [95% CI]", "GAIN", "rungs in transition"))
print("-"*118)
rows = []
for w in WIDTHS:
    base = RES + 'highdrift_bank_sym2_current_w%d' % w
    if not os.path.exists(base + '.csv'):
        print("%-6d  (missing)" % w); continue
    d = pd.read_csv(base + '.csv')
    fl = float(np.percentile(pd.read_csv(base + '_noise.csv').bank.values, FLOOR_PCT))
    sfl = float(np.percentile(pd.read_csv(base + '_noise.csv').standard.values, FLOOR_PCT))
    hb = (d.bank.values >= fl).astype(float)
    hs = (d.standard.values >= sfl).astype(float)
    b, s = s50(d.snr.values, hb), s50(d.snr.values, hs)
    bl, bh = ci(d.snr.values, hb); sl, sh = ci(d.snr.values, hs)
    nb = rungs_in_transition(d, 'bank', fl); ns = rungs_in_transition(d, 'standard', sfl)
    warn = ""
    if nb < 2 or ns < 2: warn = "  <-- UNDER-BRACKETED, do not quote"
    g = s/b if (np.isfinite(s) and np.isfinite(b) and b > 0) else np.nan
    print("%-6d %8.2f  %7.1f [%6.1f,%6.1f]  %7.1f [%6.1f,%6.1f] %8s   bank %d / std %d%s"
          % (w, fl, b, bl, bh, s, sl, sh, ("%.2fx" % g) if np.isfinite(g) else "-", nb, ns, warn))
    rows.append((w, b, s, g))

ok = [r for r in rows if np.isfinite(r[3])]
if ok:
    print()
    print("gain vs width:  " + "   ".join("w%d %.2fx" % (r[0], r[3]) for r in ok))
    print("For reference: the same data with standard held to a fixed SNR>=8 bar (UNMATCHED)")
    print("gives ~5.5-5.8x; the windowed-bank study gave 5.13x. Both are inflated relative to matched FA.")
