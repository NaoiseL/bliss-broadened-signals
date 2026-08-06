#!/usr/bin/env python3
"""
matched_filter_prototype.py
---------------------------
First prototype of the Goal-6 broadened-signal search.

IDEA (see ceiling analysis): BLISS detects on (roughly) the brightest pixel of
the dedrifted plane, so it throws away the wing power of a broadened signal. We
reclaim it by convolving each drift row of the dedrifted plane along FREQUENCY
with a unit-L2-norm Lorentzian kernel, then taking the plane max. With a unit
kernel (sum k^2 = 1) the per-pixel noise std is UNCHANGED, so the gain is in the
numerator (wing power piled back into one column), and the matched SNR lands on
the SAME scale as BLISS's own hit SNR.

This script, per test signal (one signal per frame, equal total power, zero
drift -- exactly the clean Part-A regime), reports four numbers:

  inj SNR         : what we injected
  standard BLISS  : hit SNR from the real hit_search (the thing we beat)
  plane-peak      : max of (plane-mu)/sigma with NO kernel  -- must ~match BLISS
                    (cross-check that our plane/noise extraction is faithful)
  matched         : max of (plane-mu)*k / sigma  with the matched kernel
  ratio           : matched / standard   (expect ~ the ceiling headroom)

If 'plane-peak' ~= 'standard BLISS', our extraction is trustworthy. If 'matched'
sits ~2x above 'standard' for wide signals (and ~1x for width 1), the mechanism
works and we're climbing toward the green ceiling line.

Access path (confirmed from bindings):
  cc = cadence...read_coarse_channel(0)              # runs flag/noise/integrate/hits
  plane = cc.integrated_drift_plane().integrated_drifts   # bland ndarray -> numpy via dlpack
  info  = cc.integrated_drift_plane().drift_rate_info()   # .desmeared_bins per drift row
  mu, npow = cc.noise_estimate.noise_floor, cc.noise_estimate.noise_power
  sigma_row = npow / sqrt(L * desmeared_bins)        # == BLISS protohit_search noise

Needs venv + HDF5_PLUGIN_PATH (it runs BLISS).  ~6 min per signal.

Outputs:
  results/matched_prototype.csv
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import h5py, os

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/matched_proto")
RES_DIR = os.path.expanduser("~/Documents/bliss-project/results")
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

# --- match run_detailed_sweep.py EXACTLY ---
FCHANS, TCHANS = 262144, 16
DF   = 2.7939677 * u.Hz
DT   = 18.253611 * u.s
FCH1 = 1500 * u.MHz
NOISE_MEAN = 10.0
SNR_THRESHOLD = 8.0
FREQ_TOL = 0.009
CENTER = FCHANS // 2
ROLLOFF = 0.20
FLAG = round(FCHANS * ROLLOFF)
CLEAN_LO, CLEAN_HI = FLAG, FCHANS - FLAG
BASE_SEED = 70000

# (width, injected SNR).  SNRs ~ each width's standard threshold (Part A), so
# standard detects near threshold and the matched gain is visible as a ratio.
# width 1 is the control: matched kernel ~ delta, ratio should be ~1.
TESTS = [(1, 9), (50, 165), (100, 198), (200, 320)]

# ceiling-table headroom (measured/ceiling) for reference
EXPECTED_HEADROOM = {1: 1.00, 50: 2.40, 100: 2.04, 200: 2.33}

# ---------- generation (copied from run_detailed_sweep.py) ----------
_AREA = {}
def profile_area(width_hz):
    k = round(width_hz, 6)
    if k in _AREA: return _AREA[k]
    tf = stg.Frame(fchans=8192, tchans=1, df=DF, dt=DT, fch1=FCH1)
    tf.add_noise(x_mean=0.0, noise_type='chi2')
    f0 = tf.get_frequency(index=4096)
    tf.add_signal(stg.constant_path(f_start=f0, drift_rate=0*u.Hz/u.s),
                  stg.constant_t_profile(level=1.0),
                  stg.lorentzian_f_profile(width=width_hz*u.Hz),
                  stg.constant_bp_profile(level=1), doppler_smearing=False)
    a = np.asarray(tf.get_data(), dtype=np.float64)[0].sum()
    _AREA[k] = a; return a

def save_h5(frame, path):
    data = np.asarray(frame.get_data(), dtype=np.float32)[:, np.newaxis, :]
    mask = np.zeros_like(data, dtype=np.uint8)
    with h5py.File(path, 'w') as h5:
        h5.attrs['CLASS']='FILTERBANK'; h5.attrs['VERSION']='1.0'
        d=h5.create_dataset('data', data=data); h5.create_dataset('mask', data=mask)
        d.attrs['DIMENSION_LABELS']=np.array(['time','feed_id','frequency'], dtype=object)
        for k,v in [('az_start',0.0),('za_start',0.0),('fch1',float(frame.fch1/1e6)),
                    ('foff',float(frame.df/1e6)),('src_dej',0.0),('src_raj',0.0),
                    ('tsamp',float(frame.dt)),('tstart',58832.0)]:
            d.attrs[k]=np.float64(v)
        for k,v in [('data_type',1),('machine_id',20),('nbits',32),
                    ('nchans',frame.fchans),('nifs',1),('telescope_id',6)]:
            d.attrs[k]=np.int64(v)
        d.attrs['source_name']='SYNTHETIC'

def make_frame(width, snr, seed, path):
    np.random.seed(seed)
    frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
    frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
    width_hz = width * DF.value
    level = frame.get_intensity(snr=snr) * (profile_area(1*DF.value) / profile_area(width_hz))
    f0 = frame.get_frequency(index=CENTER)
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=level),
                     stg.lorentzian_f_profile(width=width_hz*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    save_h5(frame, path)
    return float(f0/1e6), level

# ---------- unit-L2 Lorentzian kernel ----------
def render_kernel(width):
    """Unit-L2-norm Lorentzian kernel for this width, cropped to ~8x its
    effective width (L2 of a Lorentzian converges fast: tails fall as 1/f^4)."""
    frame = stg.Frame(fchans=FCHANS, tchans=1, df=DF, dt=DT, fch1=FCH1)
    frame.add_noise(x_mean=0.0, noise_type='chi2')
    width_hz = width * DF.value
    f0 = frame.get_frequency(index=CENTER)
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=1.0),
                     stg.lorentzian_f_profile(width=width_hz*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=False)
    prof = np.asarray(frame.get_data(), dtype=np.float64)[0]
    prof = prof - np.median(prof); prof[prof < 0] = 0.0
    eff_width = 1.0 / ((prof/prof.sum())**2).sum()
    half = int(min(16384, max(32, round(8 * eff_width))))
    k = prof[CENTER-half: CENTER+half+1].copy()
    k /= np.sqrt((k**2).sum())          # unit L2 norm  ->  preserves noise std
    return k, eff_width

# ---------- BLISS pipeline + plane extraction ----------
def to_numpy(bland_arr):
    try:
        return np.array(np.from_dlpack(bland_arr), copy=True)
    except Exception:
        return np.array(bland_arr, copy=True)   # nanobind buffer-protocol fallback

def run_pipeline(h5_file):
    import blissdedrift as bliss
    c = bliss.cadence([[h5_file]]); c.set_device("cpu")
    c = bliss.flaggers.flag_filter_rolloff(c, 0.2)
    no = bliss.estimators.noise_power_estimate_options()
    no.masked_estimate = True
    no.estimator_method = bliss.estimators.noise_power_estimator.stddev
    c = bliss.estimators.estimate_noise_power(c, no)
    io = bliss.integrate_drifts_options()
    io.desmear = True; io.low_rate_Hz_per_sec = -2.5; io.high_rate_Hz_per_sec = 2.5
    c = bliss.drift_search.integrate_drifts(c, io)
    ho = bliss.drift_search.hit_search_options(); ho.snr_threshold = SNR_THRESHOLD
    c = bliss.drift_search.hit_search(c, ho)

    cc = c.observations[0].scans[0].read_coarse_channel(0)

    hits = []
    try:
        for h in cc.hits:
            hits.append((h.start_freq_MHz, getattr(h, 'snr', np.nan)))
    except Exception as e:
        print("  warn hits:", e)

    fdp   = cc.integrated_drift_plane()
    plane = to_numpy(fdp.integrated_drifts)            # [n_drift, n_chan]
    info  = fdp.drift_rate_info()
    desmear = np.array([r.desmeared_bins for r in info], dtype=np.float64)
    mu   = float(cc.noise_estimate.noise_floor)
    npow = float(cc.noise_estimate.noise_power)
    L    = int(to_numpy(cc.data).shape[0])
    return hits, plane, mu, npow, desmear, L

def fftconvolve_rows(sub, k):
    nrows, w = sub.shape; K = k.size
    n = 1
    while n < w + K - 1: n *= 2
    F  = np.fft.rfft(sub, n=n, axis=1)
    Fk = np.fft.rfft(k, n=n)
    full = np.fft.irfft(F * Fk[None, :], n=n, axis=1)
    start = (K - 1) // 2
    return full[:, start:start + w]

# ---------- run ----------
print("="*72)
print("MATCHED-FILTER PROTOTYPE  (standard BLISS vs matched, same plane)")
print("="*72)

rows = []
for i, (w, snr) in enumerate(TESTS, 1):
    h5 = os.path.join(OUT_DIR, f"mf_w{w}_snr{snr}.h5")
    print(f"\n[{i}/{len(TESTS)}] width {w}, inj SNR {snr}: gen + BLISS + matched ...")
    f0_MHz, level = make_frame(w, snr, BASE_SEED + i, h5)
    hits, plane, mu, npow, desmear, L = run_pipeline(h5)

    sigma = npow / np.sqrt(L * desmear)                 # per drift row

    # --- standard BLISS detection (match injected by reflected frequency) ---
    refl = 2*float(FCH1/u.MHz) - f0_MHz
    std_det, std_snr = False, np.nan
    if hits:
        hf = np.array([h[0] for h in hits])
        j = int(np.argmin(np.abs(hf - refl)))
        if abs(hf[j] - refl) <= FREQ_TOL:
            std_det, std_snr = True, hits[j][1]

    # --- plane-peak (no kernel) SNR over clean band: cross-check vs BLISS ---
    cb = plane[:, CLEAN_LO:CLEAN_HI].astype(np.float64) - mu
    snr_nok = cb / sigma[:, None]
    flat = int(np.argmax(snr_nok))
    r0, c0_cb = np.unravel_index(flat, snr_nok.shape)
    plane_peak_snr = float(snr_nok[r0, c0_cb])
    c0 = c0_cb + CLEAN_LO                                # signal channel in full plane
    del cb, snr_nok

    # --- matched filter around the located signal ---
    k, eff = render_kernel(w)
    HW = (k.size // 2) + 2048
    lo, hi = max(0, c0-HW), min(plane.shape[1], c0+HW)
    sub = plane[:, lo:hi].astype(np.float64) - mu
    conv = fftconvolve_rows(sub, k)
    snr_mf = conv / sigma[:, None]
    matched_snr = float(snr_mf.max())
    del sub, conv, snr_mf

    ratio = matched_snr / std_snr if (std_det and std_snr > 0) else np.nan
    print(f"    standard={'DET %.1f'%std_snr if std_det else 'MISS'}   "
          f"plane-peak={plane_peak_snr:.1f} (xcheck)   matched={matched_snr:.1f}   "
          f"ratio={ratio if np.isnan(ratio) else round(ratio,2)}  (exp ~{EXPECTED_HEADROOM.get(w,'?')})")

    rows.append(dict(width=w, inj_snr=snr, inj_level=level, n_hits=len(hits),
                     standard_det=std_det, standard_snr=std_snr,
                     plane_peak_snr=plane_peak_snr, matched_snr=matched_snr,
                     ratio=ratio, expected_headroom=EXPECTED_HEADROOM.get(w, np.nan),
                     kernel_len=k.size, eff_width=eff))
    try: os.remove(h5)
    except OSError: pass

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES_DIR, "matched_prototype.csv"), index=False)

print("\n" + "="*72)
print(f"  {'width':>5} {'inj':>5} {'standard':>10} {'plane-pk':>9} {'matched':>8} {'ratio':>6} {'exp':>5}")
for _, r in df.iterrows():
    sd = ('%.1f'%r.standard_snr) if r.standard_det else 'MISS'
    rt = ('%.2f'%r.ratio) if np.isfinite(r.ratio) else '  -'
    print(f"  {int(r.width):>5} {int(r.inj_snr):>5} {sd:>10} {r.plane_peak_snr:>9.1f} "
          f"{r.matched_snr:>8.1f} {rt:>6} {r.expected_headroom:>5.2f}")
print("="*72)
print("""
Reading it:
  plane-peak ~= standard  -> plane/noise extraction is faithful (sanity passed).
  matched/standard ~ expected headroom (and ~1 for width 1) -> mechanism works.
  matched > standard at fixed inj SNR means a wide signal that BLISS needs SNR N
  to find can be found by the matched filter at SNR ~ N/ratio.

Saved: results/matched_prototype.csv
Next: sweep injected SNR down per width to measure the matched SNR50 curve and
overlay it on the ceiling plot; then pure-noise frames for the false-positive cost.
""")
