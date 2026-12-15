#!/usr/bin/env python3
# VERSION_TAG: make-drift-figure-v2-twopanel
"""
Drift dependence, re-measured on the same footing as Section 7 (both detectors blind over the
full clean band, matched 1% false-alarm rate, drift search = |drift| + 0.5).

Replaces the drift figures from the original study, which used the older convention.
Three panels:
  LEFT   both detection thresholds against drift, one line per width -- shows the asymmetry
         that drives everything: standard improves steeply, the bank only gently.
  CENTRE the resulting gain against drift.
Linear axes throughout.

NOTE ON THE "CEILING": the original drift study reported that beyond ~180 channels drift makes
the bank WORSE than its own stationary performance. That does NOT reproduce here -- w300
improves at every drift tested (-17%, -16%, -11%). The only cell in which drift hurt the bank
is w20 at 8 Hz/s (+13%), where the signal is smeared to ~42x its own width. That is suggestive
that the limit is governed by smear RELATIVE to width rather than by absolute width, but it is
a single cell out of twelve and is not plotted as a result -- one point does not support a
curve.
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = '/home/lowryn/bliss-project/results/'
WIDTHS = [20, 90, 300]
DRIFTS = [0, 2, 4, 8]
FLOOR_PCT = 99.0
CH_PER_HZS = 104.5            # total shear per Hz/s: 16 x 18.2536 s / 2.794 Hz
COLS = {20: '#5A141E', 90: '#C9A24B', 300: '#2E6B47'}
MKS  = {20: 'o', 90: 's', 300: 'D'}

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

bank, std = {}, {}
for w in WIDTHS:
    for dr in DRIFTS:
        base = RES + 'highdrift_bank_ds_w%d_d%d' % (w, dr)
        if not os.path.exists(base + '.csv'):
            bank[(w,dr)] = std[(w,dr)] = np.nan; continue
        d = pd.read_csv(base + '.csv'); n = pd.read_csv(base + '_noise.csv')
        bf = float(np.percentile(n.bank.values, FLOOR_PCT))
        sf = float(np.percentile(n.standard.values, FLOOR_PCT))
        bank[(w,dr)] = s50(d.snr.values, (d.bank.values >= bf).astype(float))
        std[(w,dr)]  = s50(d.snr.values, (d.standard.values >= sf).astype(float))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.1))
fig.subplots_adjust(left=0.055, right=0.99, top=0.83, bottom=0.14, wspace=0.27)

for w in WIDTHS:
    ax1.plot(DRIFTS, [std[(w,d)] for d in DRIFTS], "-",  color=COLS[w], marker=MKS[w],
             lw=2.3, ms=6, label="standard, w%d" % w)
    ax1.plot(DRIFTS, [bank[(w,d)] for d in DRIFTS], "--", color=COLS[w], marker=MKS[w],
             lw=2.3, ms=6, mfc="white", label="bank, w%d" % w)
ax1.set_xlim(-0.4, 8.4); ax1.set_ylim(bottom=0)
ax1.set_xlabel("drift rate (Hz/s)", fontsize=12)
ax1.set_ylabel("detection threshold (SNR for 50%)", fontsize=12)
ax1.set_title("Both improve with drift \u2014 standard far more", color='#5A141E',
              fontsize=12.5, loc='left', pad=9)
ax1.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
ax1.grid(True, color="#EDE4DC", lw=0.8); ax1.set_axisbelow(True)

for w in WIDTHS:
    ax2.plot(DRIFTS, [std[(w,d)]/bank[(w,d)] for d in DRIFTS], "-", color=COLS[w],
             marker=MKS[w], lw=2.5, ms=7, label="width %d" % w)
ax2.axhline(1.0, color="#6B5D5D", lw=1.2, ls="--")
ax2.text(8.3, 1.08, "no advantage", fontsize=9.5, color="#6B5D5D", ha="right")
ax2.set_xlim(-0.4, 8.4); ax2.set_ylim(0, 5.4)
ax2.set_xlabel("drift rate (Hz/s)", fontsize=12)
ax2.set_ylabel("gain (standard \u00f7 bank)", fontsize=12)
ax2.set_title("The advantage erodes but never fails", color='#5A141E',
              fontsize=12.5, loc='left', pad=9)
ax2.legend(frameon=False, fontsize=10, loc="upper right")
ax2.grid(True, color="#EDE4DC", lw=0.8); ax2.set_axisbelow(True)

fig.text(0.055, 0.935, "Both detectors blind over the full clean band at a matched 1% "
         "false-alarm rate; drift search matched to each cell (|drift| + 0.5 Hz/s)",
         fontsize=10.5, color="#6B5D5D")
fig.savefig("drift_symmetric.png", dpi=170, facecolor="white", bbox_inches="tight")
print("saved drift_symmetric.png\n")
print("%-7s %-7s %9s %9s %8s %10s" % ("width","drift","bank","standard","gain","smear/width"))
for w in WIDTHS:
    for dr in DRIFTS:
        print("%-7d %-7d %9.1f %9.1f %7.2fx %10.2f"
              % (w, dr, bank[(w,dr)], std[(w,dr)], std[(w,dr)]/bank[(w,dr)], dr*CH_PER_HZS/w))
