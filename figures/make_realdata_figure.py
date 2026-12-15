#!/usr/bin/env python3
# VERSION_TAG: make-realdata-figure-v4
"""
Real-telescope-data figure for Section 10. Run on the cluster.

Section 10 currently has no figure at all. This gives it one, from the SYMMETRIC Voyager
run (both detectors searching the full slice):

  LEFT  response vs injected width on the REAL Voyager background, for both detectors, each
        shown RELATIVE TO ITS OWN clean false-alarm floor. Above 1 = detected. This is the
        real-background analogue of Figure 2 and shows the same shape: no bank advantage on
        narrow signals, the bank pulling ahead as the signal broadens.
  RIGHT why a clean on-sky sensitivity number is still out of reach: per-slice interference
        counts across the band, with the "usable" cut marked. Most slices are RFI-dominated.

Parses the tee'd text output rather than a CSV, since that is what voyager_inject.py writes.
Linear axes (project convention).
"""
import re, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = '/home/lowryn/bliss-project/results/'
INJ = RES + 'voyager_inject_symmetric.txt'
FLR = RES + 'voyager_floor_symmetric.txt'
MAROON="#5A141E"; MUTE="#6B5D5D"; GOLD="#C9A24B"; GREEN="#3D6B45"

txt_inj = open(INJ, encoding='utf-8', errors='ignore').read()
txt_flr = open(FLR, encoding='utf-8', errors='ignore').read()

# ---- clean floors: "CLEAN (12 slices, <= 5 hits): standard 26.18   bank 112.22"
m = re.search(r'CLEAN\s*\([^)]*\):\s*standard\s+([\d.]+)\s+bank\s+([\d.]+)', txt_flr)
if not m: raise SystemExit("could not parse the CLEAN floor line from %s" % FLR)
std_floor, bank_floor = float(m.group(1)), float(m.group(2))

# ---- summary rows: " width   amp  standard     bank  winW   gain"
rows = re.findall(r'^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s*$',
                  txt_inj, re.M)
if not rows: raise SystemExit("could not parse the summary table from %s" % INJ)
W  = np.array([int(r[0]) for r in rows])
S  = np.array([float(r[2]) for r in rows])
B  = np.array([float(r[3]) for r in rows])
WW = [int(r[4]) for r in rows]

# ---- per-slice hits: "slice 27 @ 8418.7953 MHz: standard 5.92  bank 49.59 (w300)  [0 hits]"
hits = [int(h) for h in re.findall(r'\[(\d+) hits\]', txt_flr)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.14, wspace=0.25)

# ---- LEFT: floor-relative response ----
ax1.axhline(1.0, color=MUTE, lw=1.3, ls="--")
ax1.text(max(W)*1.02, 1.06, "detection threshold", fontsize=9.5, color=MUTE, ha="right")
ax1.plot(W, S/std_floor,  "-o", color=MUTE,   lw=2.3, ms=7, label="standard search")
ax1.plot(W, B/bank_floor, "-o", color=MAROON, lw=2.6, ms=7, label="matched-filter bank")
for i_, (x_, y_, w_) in enumerate(zip(W, B/bank_floor, WW)):
    dx_, dy_ = ((-6, 12) if i_ == 0 else (8, -14) if i_ == 1 else (0, 11))
    ax1.annotate("won by w%d" % w_ if i_ == len(W)-1 else "w%d" % w_,
                 xy=(x_, y_), xytext=(dx_, dy_), textcoords="offset points",
                 ha="right" if dx_ < 0 else ("left" if dx_ > 0 else "center"),
                 fontsize=9, color=MAROON)
ax1.set_xlim(0, max(W)*1.10); ax1.set_ylim(0, max((B/bank_floor).max(), 2.5)*1.15)
ax1.set_xlabel("injected signal width (channels)", fontsize=12.5)
ax1.set_ylabel("response \u00f7 own false-alarm floor", fontsize=12.5)
ax1.set_title("Voyager background: the bank pulls ahead as signals broaden",
              color=MAROON, fontsize=13, loc="left", pad=10)
ax1.legend(frameon=False, fontsize=10.5, loc="upper left")
ax1.grid(True, color="#EDE4DC", lw=0.8); ax1.set_axisbelow(True)
for s in ("top","right"): ax1.spines[s].set_visible(False)

# ---- RIGHT: interference across the band ----
idx = np.arange(len(hits))
cols = [GREEN if h <= 5 else MAROON for h in hits]
ax2.bar(idx, hits, color=cols, width=0.82)
# Usable slices often have ZERO hits, so their bars are invisible -- mark them explicitly,
# otherwise the panel appears to contradict the count in the title.
usable = [i for i, h in enumerate(hits) if h <= 5]
ymark = max(hits)*0.045
ax2.plot(usable, [ymark]*len(usable), marker="^", ls="none", color=GREEN, ms=8, zorder=6)
ax2.axhline(5, color=GOLD, lw=1.7, ls="--")

# a real legend rather than hand-placed text, so nothing can land on top of a bar
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
ax2.legend(handles=[
    Patch(facecolor=MAROON, label="RFI-dominated slice"),
    Line2D([], [], color=GREEN, marker="^", ls="none", ms=8,
           label="usable slice (%d of %d; most have zero hits)" % (len(usable), len(hits))),
    Line2D([], [], color=GOLD, lw=1.7, ls="--", label="usable cut (\u22645 hits)"),
], loc="upper right", frameon=True, framealpha=0.95, fontsize=9.5)

ax2.set_xlim(-0.8, len(hits)-0.2); ax2.set_ylim(0, max(hits)*1.38)
ax2.set_xlabel("frequency slice across the observed band", fontsize=12.5)
ax2.set_ylabel("interference detections in slice", fontsize=12.5)
ax2.set_title("%d of %d slices are usable; the rest are RFI-dominated"
              % (sum(1 for h in hits if h <= 5), len(hits)),
              color=MAROON, fontsize=13, loc="left", pad=10)
ax2.grid(True, axis="y", color="#EDE4DC", lw=0.8); ax2.set_axisbelow(True)
for s in ("top","right"): ax2.spines[s].set_visible(False)

fig.text(0.075, 0.955, "Real Voyager 1 background, both detectors searching the full slice; "
         "responses judged against each detector's own clean floor (standard %.1f, bank %.1f)"
         % (std_floor, bank_floor), fontsize=10.5, color=MUTE)
fig.savefig("realdata_voyager.png", dpi=170, facecolor="white", bbox_inches="tight")
print("saved realdata_voyager.png")
print("clean floors: standard %.2f  bank %.2f" % (std_floor, bank_floor))
print("%-8s %10s %10s %8s" % ("width","std/floor","bank/floor","winW"))
for i, w in enumerate(W):
    print("%-8d %10.2f %10.2f %8d" % (w, S[i]/std_floor, B[i]/bank_floor, WW[i]))
print("usable slices: %d of %d" % (sum(1 for h in hits if h <= 5), len(hits)))
