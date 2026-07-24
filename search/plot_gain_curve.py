#!/usr/bin/env python3
"""
plot_gain_curve.py
------------------
Plots the corrected six-width matched-filter result: standard BLISS threshold
vs the honest (false-alarm-paid) matched-bank threshold, and the gain between
them. Pure matplotlib on already-measured numbers -- no BLISS, runs in seconds.

Sources:
  standard SNR50  -- Stage-1 detailed sweep (Part A authoritative)
  bank SNR50      -- matched sweep (w1/50/200) + intermediate sweep (w10/30/100),
                     both judged against the measured ~18.7 bank false-alarm floor

Outputs:
  results/gain_curve_thresholds.png   (two threshold curves)
  results/gain_curve_factor.png       (gain factor vs width)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RES_DIR = os.path.expanduser("~/Documents/bliss-project/results")
os.makedirs(RES_DIR, exist_ok=True)

# ---- measured numbers (edit here if reps/values are refined) ----
width    = np.array([1,    10,   30,   50,   100,  200])
standard = np.array([9,    55,   110,  165,  198,  320])   # Stage-1 standard SNR50
bank     = np.array([9,    50,   62.5, 45,   87.5, 135])   # honest bank SNR50 (vs 18.7 floor)
# width-1 bank == standard (~9): narrowband, no wings, no gain (control)

gain = standard / bank

# =============== PLOT 1: threshold curves ===============
fig, ax = plt.subplots(figsize=(8.5, 6), dpi=140)
ax.plot(width, standard, 'o-', color="#7a1f2b", lw=2.4, ms=9, label="standard BLISS")
ax.plot(width, bank, 's-', color="#1f6f8b", lw=2.4, ms=9,
        label="matched bank (false-alarm-paid)")
ax.fill_between(width, bank, standard, color="#2e8b57", alpha=0.12,
                label="sensitivity recovered")
for x, s, b in zip(width, standard, bank):
    ax.annotate(f"{s:.0f}", (x, s), textcoords="offset points", xytext=(0, 9),
                ha='center', fontsize=8, color="#7a1f2b")
    ax.annotate(f"{b:.0f}", (x, b), textcoords="offset points", xytext=(0, -14),
                ha='center', fontsize=8, color="#1f6f8b")
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel("signal width (channels)", fontsize=11)
ax.set_ylabel("detection threshold  SNR$_{50}$", fontsize=11)
ax.set_title("Matched-filter bank vs standard BLISS\n"
             "(lower = easier to detect; shaded = sensitivity recovered)", fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(frameon=False, fontsize=9, loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(RES_DIR, "gain_curve_thresholds.png"), bbox_inches='tight')
plt.close(fig)

# =============== PLOT 2: gain factor ===============
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=140)
ax.plot(width, gain, 'D-', color="#2e8b57", lw=2.4, ms=9)
for x, g in zip(width, gain):
    ax.annotate(f"{g:.1f}x", (x, g), textcoords="offset points", xytext=(0, 10),
                ha='center', fontsize=9, color="#2e8b57")
ax.axhline(1.0, color='grey', ls=':', lw=1)
ax.set_xscale('log')
ax.set_xlabel("signal width (channels)", fontsize=11)
ax.set_ylabel("gain (standard / bank threshold)", fontsize=11)
ax.set_title("Sensitivity gain from the matched-filter bank\n"
             "(1x at narrowband, rising then flattening across width)", fontsize=12)
ax.set_ylim(0, max(gain)*1.25)
ax.grid(True, which='both', alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(RES_DIR, "gain_curve_factor.png"), bbox_inches='tight')
plt.close(fig)

print("six-width honest gain curve:")
print(f"  {'width':>6} {'standard':>9} {'bank':>7} {'gain':>6}")
for x, s, b, g in zip(width, standard, bank, gain):
    print(f"  {x:>6} {s:>9.0f} {b:>7.1f} {g:>5.1f}x")
print(f"\nSaved:\n  {RES_DIR}/gain_curve_thresholds.png\n  {RES_DIR}/gain_curve_factor.png")
