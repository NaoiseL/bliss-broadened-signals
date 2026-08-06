"""
make_isolated_signals.py
------------------------
Generates clean, isolated single-signal frames — one signal per file —
so the spectral profile shapes (delta, Gaussian, Lorentzian) can be seen
clearly without neighbouring signals or drift smearing interfering.

These are for illustration / validation, NOT for recovery testing.

Usage:
    python make_isolated_signals.py

Output (in ~/Documents/bliss-project/data/isolated/):
    isolated_delta.fil
    isolated_gaussian.fil
    isolated_lorentzian.fil
    isolated_profiles.png   (the comparison figure)
"""

from astropy import units as u
import setigen as stg
import numpy as np
import matplotlib.pyplot as plt
import os

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/isolated")
RESULTS_DIR = os.path.expanduser("~/Documents/bliss-project/results")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Frame parameters ────────────────────────────────────────────────────────
FCHANS = 256            # small frame, one signal in the centre
TCHANS = 16
DF     = 2.7939677 * u.Hz
DT     = 18.253611 * u.s
FCH1   = 1500 * u.MHz
NOISE_MEAN = 10.0

# ── Single signal parameters ────────────────────────────────────────────────
SNR        = 100        # high SNR so the shape is crisp
DRIFT_RATE = 0          # zero drift so the profile doesn't smear across bins
WIDTH_BINS = 20         # wide enough to clearly show Lorentzian wings
CENTER_CH  = FCHANS // 2

width_hz = WIDTH_BINS * DF.value


def make_isolated(profile_type):
    """Create a frame with exactly one signal of the given profile type."""
    frame = stg.Frame(
        fchans=FCHANS,
        tchans=TCHANS,
        df=DF,
        dt=DT,
        fch1=FCH1,
    )
    frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')

    f_start = frame.get_frequency(index=CENTER_CH)

    if profile_type == 'delta':
        f_profile = stg.sinc2_f_profile(width=DF)
    elif profile_type == 'gaussian':
        f_profile = stg.gaussian_f_profile(width=width_hz * u.Hz)
    elif profile_type == 'lorentzian':
        f_profile = stg.lorentzian_f_profile(width=width_hz * u.Hz)
    else:
        raise ValueError(profile_type)

    frame.add_signal(
        stg.constant_path(f_start=f_start, drift_rate=DRIFT_RATE * u.Hz / u.s),
        stg.constant_t_profile(level=frame.get_intensity(snr=SNR)),
        f_profile,
        stg.constant_bp_profile(level=1),
    )

    frame.save_fil(f"{OUT_DIR}/isolated_{profile_type}.fil")
    return frame


# ── Generate and plot all three ─────────────────────────────────────────────
print("Generating isolated single-signal frames...")

profiles = ['delta', 'gaussian', 'lorentzian']
colors   = {'delta': 'steelblue', 'gaussian': 'darkorange', 'lorentzian': 'crimson'}

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle(f'Isolated Signal Profiles  (SNR={SNR}, width={WIDTH_BINS} bins, '
             f'zero drift)', fontsize=14)

frames = {}
for col, profile in enumerate(profiles):
    frame = make_isolated(profile)
    frames[profile] = frame
    data = np.squeeze(frame.get_data())

    # Top row: spectrum at the central time row (no drift, so this is clean)
    spectrum = data[TCHANS // 2, :]
    axes[0, col].plot(spectrum, color=colors[profile], lw=1.8)
    axes[0, col].axvline(CENTER_CH, color='gray', linestyle='--', alpha=0.5,
                         label='signal centre')
    axes[0, col].set_title(f'{profile.capitalize()} profile')
    axes[0, col].set_xlabel('Frequency channel')
    axes[0, col].set_ylabel('Power')
    axes[0, col].legend()
    axes[0, col].grid(alpha=0.3)

    # Bottom row: waterfall
    im = axes[1, col].imshow(data, aspect='auto', origin='lower', cmap='viridis')
    axes[1, col].set_xlabel('Frequency channel')
    axes[1, col].set_ylabel('Time sample')
    axes[1, col].set_title(f'{profile.capitalize()} waterfall')
    plt.colorbar(im, ax=axes[1, col], label='Power')

plt.tight_layout()
out_path = f"{RESULTS_DIR}/isolated_profiles.png"
plt.savefig(out_path, dpi=150, bbox_inches='tight')
plt.close()

print(f"Saved frames to {OUT_DIR}/")
print(f"Saved figure to {out_path}")

# ── Overlay comparison: all three profiles on one axis ─────────────────────
fig2, ax = plt.subplots(figsize=(10, 6))
for profile in profiles:
    data = np.squeeze(frames[profile].get_data())
    spectrum = data[TCHANS // 2, :]
    # Subtract noise floor for a cleaner overlay
    spectrum = spectrum - np.median(spectrum)
    ax.plot(spectrum, color=colors[profile], lw=2, label=profile.capitalize())

ax.axvline(CENTER_CH, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Frequency channel')
ax.set_ylabel('Power (noise-subtracted)')
ax.set_title(f'Spectral Profile Comparison  (width={WIDTH_BINS} bins)')
ax.legend()
ax.grid(alpha=0.3)
# Zoom in around the signal to see the wings
ax.set_xlim(CENTER_CH - 60, CENTER_CH + 60)

overlay_path = f"{RESULTS_DIR}/profile_overlay.png"
plt.savefig(overlay_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved overlay to {overlay_path}")

print("\nThe overlay plot is the clearest: Lorentzian should show the widest")
print("wings (slowest tail-off), Gaussian a clean bell, delta a sharp spike.")
