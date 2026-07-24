#!/usr/bin/env python3
"""
check_lorentzian_wings.py
-------------------------
Prove the injected signals really have heavy LORENTZIAN wings (1/f^2), not
Gaussian wings (exp). Wings are invisible on a linear scale and sink under the
noise when faint -- so this uses a BRIGHT signal on a LOG scale, and overlays
the two ideal curves so you can see which one the data follows.

Makes a fresh bright width-50 Lorentzian on its own clean frame (no other
signals, high SNR, zero drift, no smearing) so the shape is uncontaminated.
Then plots, on a log-y axis:
    - the measured signal (points)
    - an ideal Lorentzian of the same width (line)
    - an ideal Gaussian of the same width (line)
The data should hug the Lorentzian's slow tail and peel away ABOVE the
Gaussian's fast drop in the wings -- that gap IS the heavy wing.

venv + HDF5_PLUGIN_PATH.  Output: data/wing_check/lorentzian_wings.png
"""
from astropy import units as u
import setigen as stg
import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/wing_check")
os.makedirs(OUT_DIR, exist_ok=True)

DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
FCHANS, TCHANS = 16384, 16
NOISE_MEAN = 10.0
WIDTH_BINS = 50
SNR = 2000            # very bright, so wings ride well above noise
HALF = 600            # channels each side to show the wings

# build a clean single-signal frame
frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
ch = FCHANS // 2
f0 = frame.get_frequency(index=ch)
width_hz = WIDTH_BINS * DF.value
frame.add_signal(stg.constant_path(f_start=f0, drift_rate=0 * u.Hz / u.s),
                 stg.constant_t_profile(level=frame.get_intensity(snr=SNR)),
                 stg.lorentzian_f_profile(width=width_hz * u.Hz),
                 stg.constant_bp_profile(level=1),
                 doppler_smearing=False)

data = np.asarray(frame.get_data(), dtype=np.float64)
spec = data.mean(axis=0)
base = np.median(spec)
sig = spec - base                          # signal above noise floor

lo, hi = ch - HALF, ch + HALF
x_ch = np.arange(lo, hi) - ch              # channel offset from centre
x_hz = x_ch * DF.value
y = sig[lo:hi]
peak = y.max()

# ideal curves, matched to the same peak and width (in CHANNELS)
g = WIDTH_BINS                              # nominal width in channels
lorentz = peak / (1 + (x_ch / (g / 2))**2)               # 1/f^2 wings
gauss   = peak * np.exp(-0.5 * (x_ch / (g / 2.355))**2)   # exp wings (FWHM match)

# noise level for reference (std of far-from-centre channels)
noise_sigma = np.std(sig[(np.abs(np.arange(len(sig)) - ch) > HALF)]) if FCHANS > 2*HALF else 0.0

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5), dpi=140)

# linear (to show why you DON'T see wings)
axL.plot(x_hz, y, color="#7a1f2b", lw=1.0, label="injected signal")
axL.set_title("Linear scale\n(wings invisible -- this is what you saw)")
axL.set_xlabel("frequency offset (Hz)"); axL.set_ylabel("power above noise")
axL.set_xlim(x_hz[0], x_hz[-1]); axL.legend(fontsize=8, frameon=False)

# log (to reveal the wings + compare shapes)
m = y > 0
axR.semilogy(x_hz[m], y[m], ".", color="#7a1f2b", ms=2.5, label="injected signal")
axR.semilogy(x_hz, np.clip(lorentz, 1e-6, None), "-", color="#1f6f7a", lw=1.6,
             label="ideal Lorentzian (1/f\u00b2 wings)")
axR.semilogy(x_hz, np.clip(gauss, 1e-6, None), "--", color="#999999", lw=1.4,
             label="ideal Gaussian (exp wings)")
if noise_sigma > 0:
    axR.axhline(noise_sigma, color="#cccccc", lw=0.8, ls=":")
    axR.text(x_hz[0], noise_sigma*1.2, "noise level", fontsize=7, color="#999999")
axR.set_ylim(max(1e-3, peak*1e-4), peak*2)
axR.set_title("Log scale\n(data follows Lorentzian, lifts ABOVE Gaussian = the wings)")
axR.set_xlabel("frequency offset (Hz)"); axR.set_ylabel("power above noise (log)")
axR.set_xlim(x_hz[0], x_hz[-1]); axR.legend(fontsize=8, frameon=False)

fig.suptitle(f"Lorentzian wing check  (width {WIDTH_BINS}, bright, zero drift)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(OUT_DIR, "lorentzian_wings.png")
fig.savefig(out, bbox_inches="tight")
print(f"Saved: {out}")
print("""
READ the right (log) panel:
  - In the wings (far from centre), the data points should sit ON the blue
    Lorentzian line and ABOVE the grey dashed Gaussian. That gap is the heavy
    wing -- power a Gaussian wouldn't have. That proves it's a real Lorentzian.
  - The left (linear) panel shows why you saw no wings: on a linear axis the
    wings are flat against the baseline even though they're really there.
""")
