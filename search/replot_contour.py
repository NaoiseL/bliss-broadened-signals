#!/usr/bin/env python3
"""
replot_contour.py
-----------------
Re-plots the detectability contour from contour.csv (no BLISS).
Fills the whole plane (corners extrapolated via monotonicity: brighter->detect,
wider->miss). Set LINEAR True/False. For linear, y-axis is capped to trim dead
space at the top, and the fill is forced to span the full axes so no corner is
left blank.

Run: python replot_contour.py
"""
import numpy as np, pandas as pd, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

LINEAR = True          # True = linear axes, False = log-log
Y_MAX_LINEAR = 400     # cap SNR axis for linear plot (trims blank top). None = auto

RES = os.path.expanduser("~/bliss-project/results")
df = pd.read_csv(os.path.join(RES, "contour.csv"))
agg = df.groupby(['width','snr']).agg(frac=('detected','mean')).reset_index()

if LINEAR:
    x, y = agg.width.values.astype(float), agg.snr.values.astype(float)
else:
    x, y = np.log10(agg.width.values), np.log10(agg.snr.values)
f = agg.frac.values

# --- build the plotting grid over the FULL axes range (so corners fill) ---
if LINEAR:
    x0, x1 = agg.width.min(), agg.width.max()
    y0 = agg.snr.min()
    y1 = Y_MAX_LINEAR if Y_MAX_LINEAR else agg.snr.max()
    gx = np.linspace(x0, x1, 320); gy = np.linspace(y0, y1, 320)
else:
    gx = np.linspace(x.min(), x.max(), 320); gy = np.linspace(y.min(), y.max(), 320)
GX, GY = np.meshgrid(gx, gy)

GZ  = griddata((x, y), f, (GX, GY), method='linear')
GZn = griddata((x, y), f, (GX, GY), method='nearest')   # fills everything incl. corners
GZ  = np.where(np.isnan(GZ), GZn, GZ)

PX = GX if LINEAR else 10**GX
PY = GY if LINEAR else 10**GY

fig, ax = plt.subplots(figsize=(9,6.5), dpi=140)
cf = ax.contourf(PX, PY, GZ, levels=np.linspace(0,1,11), cmap='RdYlGn')
ax.contour(PX, PY, GZ, levels=[0.5], colors='black', linewidths=2)
# only show measured dots that fall within the (possibly capped) axes
m = (agg.snr <= (Y_MAX_LINEAR if (LINEAR and Y_MAX_LINEAR) else agg.snr.max()))
ax.scatter(agg.width[m], agg.snr[m], s=4, c='k', alpha=0.2)

if not LINEAR:
    ax.set_xscale('log'); ax.set_yscale('log')
else:
    ax.set_xlim(agg.width.min(), agg.width.max())
    ax.set_ylim(agg.snr.min(), Y_MAX_LINEAR if Y_MAX_LINEAR else agg.snr.max())

ax.set_xlabel("signal width (channels)"); ax.set_ylabel("injected SNR")
ax.set_title("Standard BLISS detectability - 50% threshold (black), dots = measured")
fig.colorbar(cf, ax=ax, label="detection fraction")
fig.tight_layout()
suffix = "linear" if LINEAR else "loglog"
out = os.path.join(RES, f"contour_filled_{suffix}.png")
fig.savefig(out, bbox_inches='tight'); plt.close(fig)
print(f"frames: {len(df)}   y-cap: {Y_MAX_LINEAR if LINEAR else 'n/a'}   saved: {out}")
