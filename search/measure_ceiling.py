#!/usr/bin/env python3
"""
measure_ceiling.py
------------------
Matched-filter CEILING for the broadening penalty -- NO BLISS NEEDED.

WHY: BLISS today detects on (roughly) the single brightest pixel along a drift
track, so a broadened signal at equal total power -- whose peak is lower -- is
harder to find. A matched filter instead integrates the wing power BLISS throws
away. But there is a hard floor: at equal TOTAL power, a spread-out signal
genuinely carries less "detectable energy" (sum of squares / L2) than a
narrowband one, and NO linear method can beat the L2 limit. So Goal 6 cannot
flatten the penalty to zero; it can only pull BLISS down toward the L2 ceiling.

This script measures, for each width, on the EXACT injected profile (same
setigen call, same 262144-ch grid, same clean band as run_detailed_sweep.py):

  peak  -> governs the current peak-based BLISS search
  L2    -> governs the best ANY matched filter can do (white-noise optimal)
  L1    -> the experiment's invariant (held equal by construction here)

Then predicts three detection-threshold curves vs width, anchored at the
measured narrowband threshold SNR50(width=1) ~= 9:

  peak model     : 9 * peak_1 / peak_w     (pure peak; log-log slope ~1)
  measured BLISS : the Part A sweep result  (log-log slope ~0.67)
  matched ceiling: 9 *  L2_1  /  L2_w       (optimal; log-log slope ~0.5)

The GAP between 'measured BLISS' and 'matched ceiling' is the HEADROOM Goal 6
can recover. Small gap -> rethink scope. Large gap -> build the filter.

Runs in seconds. Needs only setigen + numpy + matplotlib (no BLISS, no HDF5).

Outputs:
  results/ceiling_table.csv
  results/ceiling_prediction.png
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RES_DIR = os.path.expanduser("~/Documents/bliss-project/results")
os.makedirs(RES_DIR, exist_ok=True)

# --- match run_detailed_sweep.py EXACTLY ---
FCHANS, TCHANS = 262144, 16
DF   = 2.7939677 * u.Hz
DT   = 18.253611 * u.s
FCH1 = 1500 * u.MHz
CENTER = FCHANS // 2
ROLLOFF = 0.20
FLAG = round(FCHANS * ROLLOFF)
CLEAN_LO, CLEAN_HI = FLAG, FCHANS - FLAG   # the band BLISS actually searches

# Part A widths and the authoritative measured thresholds (SNR50)
WIDTHS   = [1, 10, 30, 50, 100, 200]
MEASURED = [9, 55, 110, 165, 198, 320]


def render_profile(width):
    """1D time-averaged signal-only spectrum for this width, rendered exactly
    as run_detailed_sweep.py injects it (same profile, grid, smearing)."""
    frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
    frame.add_noise(x_mean=0.0, noise_type='chi2')   # ~0 pedestal, as in profile_area
    width_hz = width * DF.value
    f0 = frame.get_frequency(index=CENTER)
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=0 * u.Hz / u.s),
                     stg.constant_t_profile(level=1.0),
                     stg.lorentzian_f_profile(width=width_hz * u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    data = np.asarray(frame.get_data(), dtype=np.float64)   # (T, F)
    prof = data.mean(axis=0)                                # time-average -> (F,)
    prof = prof - np.median(prof)                           # strip ~0 pedestal
    prof[prof < 0] = 0.0
    return prof


print("=" * 70)
print("CEILING MEASUREMENT  (rendering exact injected profiles, no BLISS)")
print("=" * 70)

rows = []
for w in WIDTHS:
    prof = render_profile(w)
    band = prof[CLEAN_LO:CLEAN_HI]          # only power the search can use
    raw_area = band.sum()                   # area at fixed peak (== profile_area)
    p = band / raw_area                      # normalise to unit total power (equal-power shape)
    peak = float(p.max())
    L2 = float(np.sqrt((p ** 2).sum()))
    eff_width = 1.0 / (p ** 2).sum()         # participation ratio: ~#channels carrying power
    rows.append(dict(width=w, raw_area=raw_area, peak=peak, L2=L2, eff_width=eff_width))
    print(f"  width {w:>3}:  raw_area={raw_area:11.2f}   peak(p)={peak:.4e}   "
          f"L2(p)={L2:.4e}   eff_width~{eff_width:7.1f} ch")

df = pd.DataFrame(rows)

# --- normalise peak and L2 to the width-1 baseline ---
peak1 = df.loc[df.width == 1, 'peak'].iloc[0]
L21   = df.loc[df.width == 1, 'L2'].iloc[0]
df['rpeak'] = df['peak'] / peak1            # <=1, decreasing
df['rL2']   = df['L2']   / L21              # <=1, decreasing, but >= rpeak
df['area_ratio'] = df['raw_area'] / df.loc[df.width == 1, 'raw_area'].iloc[0]

# --- predicted thresholds, anchored at measured SNR50(width=1) ---
anchor = MEASURED[0]                         # ~9
df['peak_model']      = anchor / df['rpeak']         # pure-peak (worst)
df['matched_ceiling'] = anchor / df['rL2']           # L2-optimal (best possible)
df['measured']        = MEASURED
df['headroom']        = df['measured'] / df['matched_ceiling']   # factor Goal 6 can recover
df['penalty_meas']    = df['measured'] / anchor
df['penalty_ceil']    = df['matched_ceiling'] / anchor


def loglog_slope(widths, y):
    widths = np.asarray(widths, float); y = np.asarray(y, float)
    m = np.isfinite(y) & (widths > 0) & (y > 0)
    return np.polyfit(np.log(widths[m]), np.log(y[m]), 1)[0]


s_peak = loglog_slope(df.width, df.peak_model)
s_meas = loglog_slope(df.width, df.measured)
s_ceil = loglog_slope(df.width, df.matched_ceiling)

# --- table ---
print("\n" + "=" * 70)
print("PREDICTED THRESHOLDS  (SNR50 vs width; lower = easier to detect)")
print("=" * 70)
print(f"  {'width':>5} {'area x':>7} {'peak model':>11} {'MEASURED':>9} "
      f"{'ceiling':>8} {'headroom':>9}")
for _, r in df.iterrows():
    print(f"  {int(r.width):>5} {r.area_ratio:>6.1f}x {r.peak_model:>11.0f} "
          f"{int(r.measured):>9} {r.matched_ceiling:>8.0f} {r.headroom:>8.2f}x")

print("\n  log-log slopes (penalty exponent):")
print(f"    peak model      : {s_peak:.3f}   (expect ~1.0, pure peak)")
print(f"    MEASURED BLISS  : {s_meas:.3f}   (expect ~0.67)")
print(f"    matched ceiling : {s_ceil:.3f}   (expect ~0.5, optimal)")

wmax = df.iloc[-1]
print("\n" + "-" * 70)
print(f"  HEADLINE: at width {int(wmax.width)}, BLISS now needs SNR ~{int(wmax.measured)}.")
print(f"  A perfect matched filter could reach SNR ~{wmax.matched_ceiling:.0f} "
      f"-> a {wmax.headroom:.1f}x improvement.")
print(f"  But the floor stays {wmax.penalty_ceil:.0f}x worse than narrowband: "
      f"broadening still costs, it just costs less.")
print("-" * 70)

df.to_csv(os.path.join(RES_DIR, "ceiling_table.csv"), index=False)

# ===== PLOT: three curves + headroom band =====
fig, ax = plt.subplots(figsize=(8.5, 6), dpi=140)
W = df.width.values

ax.fill_between(W, df.matched_ceiling, df.measured, color="#2e8b57", alpha=0.12,
                label="recoverable headroom (Goal 6)")
ax.plot(W, df.peak_model, 's--', color="#888888", lw=1.6, ms=6,
        label=f"peak-only model  (slope {s_peak:.2f})")
ax.plot(W, df.measured, 'o-', color="#7a1f2b", lw=2.2, ms=9,
        label=f"measured BLISS  (slope {s_meas:.2f})")
ax.plot(W, df.matched_ceiling, 'D--', color="#2e8b57", lw=1.8, ms=7,
        label=f"matched-filter ceiling  (slope {s_ceil:.2f})")

for x, ym, yc in zip(W, df.measured, df.matched_ceiling):
    ax.annotate(f"{ym:.0f}", (x, ym), textcoords="offset points",
                xytext=(0, 9), ha='center', fontsize=8, color="#7a1f2b")
    ax.annotate(f"{yc:.0f}", (x, yc), textcoords="offset points",
                xytext=(0, -14), ha='center', fontsize=8, color="#2e8b57")

ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel("signal width (channels)", fontsize=11)
ax.set_ylabel("detection threshold  SNR$_{50}$", fontsize=11)
ax.set_title("Broadening penalty: where BLISS is vs the matched-filter ceiling\n"
             "(equal total power; shaded = headroom Goal 6 can recover)", fontsize=12)
ax.grid(True, which='both', alpha=0.25)
ax.legend(fontsize=9, frameon=False, loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(RES_DIR, "ceiling_prediction.png"), bbox_inches='tight')
plt.close(fig)

print(f"\nSaved:\n  {RES_DIR}/ceiling_table.csv\n  {RES_DIR}/ceiling_prediction.png\n")
print("Read the 'headroom' column: ~1.5x or less -> matched filter barely helps,")
print("rethink Goal 6 scope. Several-x -> the wing power is worth reclaiming, build it.")
