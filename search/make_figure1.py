#!/usr/bin/env python3
# VERSION_TAG: make-figure1-v3-smooth-fig3
"""
Regenerate Figure 1 (the recovered-sensitivity surface) from the SYMMETRIC blind-search run.

The version currently in the report is stale: it plots the old windowed-bank thresholds
(standard reaching ~400 at width 300, where the symmetric measurement gives 287.5) and its
caption claims the two threshold lines "cross near width 6". They no longer cross -- the bank
is at 1.03x already at width 1 -- so the figure contradicts the table beneath it.

Reads the sym2_* CSVs (9 widths x 24 SNR rungs x 30 reps) and draws:
  - the bank's detection fraction as a shaded surface over (width, injected SNR)
  - both 50%-detection threshold curves on top
No GPU needed. Run on the cluster where the CSVs live.
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RES = '/home/lowryn/bliss-project/results/'
WIDTHS = [1, 3, 8, 20, 50, 90, 150, 220, 300]
FLOOR_PCT = 99.0

# measured thresholds (from analyse_symmetric.py) -- hard-coded so the figure is reproducible
BANK = {1:5.8, 3:10.7, 8:17.0, 20:27.2, 50:38.4, 90:49.1, 150:59.0, 220:72.4, 300:83.7}
STD  = {1:6.0, 3:15.5, 8:32.2, 20:67.8, 50:124.5, 90:179.4, 150:216.7, 220:253.1, 300:287.5}

# ---- style: match the original Figure 1 exactly -- LINEAR axes, discrete filled
# contours, two-line centred title, legend top-left, standard matplotlib frame.
MAROON="#8B1A1A"

# ---- build the detection-fraction grid ----
snr_axis, grid = None, []
for w in WIDTHS:
    base = RES + 'highdrift_bank_sym2_current_w%d' % w
    if not os.path.exists(base + '.csv'):
        raise SystemExit("missing %s -- run run_symmetric.sh first" % base)
    d = pd.read_csv(base + '.csv')
    fl = float(np.percentile(pd.read_csv(base + '_noise.csv').bank.values, FLOOR_PCT))
    lv = np.array(sorted(d.snr.unique()), float)
    frac = np.array([ (d[d.snr == s].bank >= fl).mean() for s in lv ])
    if snr_axis is None:
        snr_axis = np.linspace(min(lv), 300.0, 240)   # linear SNR axis
    grid.append(np.interp(snr_axis, lv, frac, left=frac[0], right=frac[-1]))
Z = np.array(grid).T                      # (snr, width)

# resample onto a linear width axis so the contours are not distorted
w_lin = np.linspace(min(WIDTHS), max(WIDTHS), 240)
Zl = np.empty((len(snr_axis), len(w_lin)))
for r in range(Z.shape[0]):
    Zl[r] = np.interp(w_lin, np.array(WIDTHS, float), Z[r])

fig, ax = plt.subplots(figsize=(9.2, 6.9))
levels = np.linspace(0, 1, 11)
cf = ax.contourf(w_lin, snr_axis, Zl, levels=levels, cmap="RdYlGn", extend="neither")
cb = fig.colorbar(cf, ax=ax, ticks=np.arange(0, 1.01, 0.2))
cb.set_label("matched-bank detection fraction")

ws = np.array(WIDTHS, float)
# Smooth the two threshold lines with a MONOTONE interpolator (PCHIP) through the measured
# points. This is presentational only -- it does not move any measured value, it just removes
# the kinks from joining 9 points with straight segments. The measured points are drawn on
# top so the underlying data stays visible.
try:
    from scipy.interpolate import PchipInterpolator
    wsm = np.linspace(ws.min(), ws.max(), 400)
    std_s  = PchipInterpolator(ws, [STD[w]  for w in WIDTHS])(wsm)
    bank_s = PchipInterpolator(ws, [BANK[w] for w in WIDTHS])(wsm)
except Exception:
    wsm, std_s, bank_s = ws, [STD[w] for w in WIDTHS], [BANK[w] for w in WIDTHS]
ax.plot(wsm, std_s,  "-",  color=MAROON, lw=2.6, label="standard BLISS \u2014 50% threshold")
ax.plot(wsm, bank_s, "--", color="black", lw=2.4, label="matched bank \u2014 50% threshold")
ax.plot(ws, [STD[w]  for w in WIDTHS], "o", color=MAROON, ms=4.5, zorder=5)
ax.plot(ws, [BANK[w] for w in WIDTHS], "o", color="black",  ms=4.0, zorder=5)

ax.set_xlim(min(WIDTHS), max(WIDTHS))
ax.set_ylim(min(snr_axis), 300)
ax.set_xlabel("signal width (channels)")
ax.set_ylabel("injected SNR")
ax.set_title("Recovered sensitivity, zero drift (linear axes)\n"
             "standard BLISS (solid maroon) vs matched bank (dashed black)", fontsize=13)
ax.legend(loc="upper left", framealpha=0.95)

fig.tight_layout()
fig.savefig("figure1_sensitivity_surface.png", dpi=150, facecolor="white")
print("saved figure1_sensitivity_surface.png")
print("\nNote: the two threshold curves no longer cross -- the bank is never worse, but")
print("gives no advantage at width 1 (1.03x). The old caption said they cross near width 6.")


# ---------------------------------------------------------------------------
# FIGURE 3 -- same surface, STANDARD SEARCH ONLY (no bank overlay).
# Figure 3 in the report shows standard-BLISS detectability for reference; it should match
# Figure 1's styling exactly, minus the bank.
# ---------------------------------------------------------------------------
Zs = []
for w in WIDTHS:
    base = RES + 'highdrift_bank_sym2_current_w%d' % w
    d = pd.read_csv(base + '.csv')
    sfl = float(np.percentile(pd.read_csv(base + '_noise.csv').standard.values, FLOOR_PCT))
    lv = np.array(sorted(d.snr.unique()), float)
    frac = np.array([ (d[d.snr == s].standard >= sfl).mean() for s in lv ])
    Zs.append(np.interp(snr_axis, lv, frac, left=frac[0], right=frac[-1]))
Zs = np.array(Zs).T
Zsl = np.empty((len(snr_axis), len(w_lin)))
for r in range(Zs.shape[0]):
    Zsl[r] = np.interp(w_lin, np.array(WIDTHS, float), Zs[r])

fig3, ax3 = plt.subplots(figsize=(9.2, 6.9))
cf3 = ax3.contourf(w_lin, snr_axis, Zsl, levels=levels, cmap="RdYlGn", extend="neither")
cb3 = fig3.colorbar(cf3, ax=ax3, ticks=np.arange(0, 1.01, 0.2))
cb3.set_label("standard-search detection fraction")
ax3.plot(wsm, std_s, "-", color=MAROON, lw=2.6, label="standard BLISS \u2014 50% threshold")
ax3.plot(ws, [STD[w] for w in WIDTHS], "o", color=MAROON, ms=4.5, zorder=5)
ax3.set_xlim(min(WIDTHS), max(WIDTHS)); ax3.set_ylim(min(snr_axis), 300)
ax3.set_xlabel("signal width (channels)"); ax3.set_ylabel("injected SNR")
ax3.set_title("Standard BLISS detectability, zero drift (linear axes)\n"
              "equal total power \u2014 the penalty the matched bank has to recover", fontsize=13)
ax3.legend(loc="upper left", framealpha=0.95)
fig3.tight_layout()
fig3.savefig("figure3_standard_only.png", dpi=150, facecolor="white")
print("saved figure3_standard_only.png")
