#!/usr/bin/env python3
"""
make_consistency_test.py
------------------------
Tests whether WIDER signals are more CONSISTENTLY detected -- in ONE BLISS run.

Trick for speed: independent trials = independent FREQUENCY LOCATIONS in a
single frame. Each signal sits at its own frequency with its own local noise,
so N copies of a width at N different frequencies give N independent detection
trials -- all analysed in one ~6-minute BLISS run.

Design (grounded in the BLISS source):
  - BLISS scores each drift-plane cell as (value - noise_floor)/noise, where
    noise is reduced by sqrt(time*drift) integration only -- NOT by frequency
    width. The hit SNR is the MAX pixel of a connected blob. So we just inject
    many equal-total-power signals and ask: per width, what fraction clear the
    threshold?
  - 6 widths x 6 repetitions = 36 signals, equal TOTAL power, SNR 30.
  - Well separated (~19 kHz apart) so neighbours can't be mismatched.

Output: data/cleanband/cleanband.h5 + cleanband.csv
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import h5py, os

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/cleanband")
os.makedirs(OUT_DIR, exist_ok=True)

FCHANS, TCHANS = 262144, 16
DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
NOISE_MEAN = 10.0

SNR = 30
WIDTHS = [1, 50, 100, 130, 160, 200]   # anchor + the transition region
N_REP = 4                               # trials per width -> detection fraction
DRIFTS = [0.0, 0.5, -0.5, 1.0]          # cycle a few drifts across reps

# --- CLEAN-BAND PLACEMENT (critical fix) ---
# BLISS flag_filter_rolloff(0.2) masks the outer 20% of channels on EACH side.
# Signals MUST be injected inside the searched band or they behave anomalously.
ROLLOFF = 0.20
FLAG = round(FCHANS * ROLLOFF)                 # 52429 for 2**18
MAX_WIDTH = 200
MAX_DRIFT_CHANS = round(2 * TCHANS * DT.value / DF.value)  # widest drift sweep
MARGIN = MAX_WIDTH // 2 + MAX_DRIFT_CHANS + 500
SAFE_LO = FLAG + MARGIN
SAFE_HI = FCHANS - FLAG - MARGIN

H5_PATH = os.path.join(OUT_DIR, "cleanband.h5")
CSV_PATH = os.path.join(OUT_DIR, "cleanband.csv")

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
        d.attrs['DIMENSION_LABELS']=np.array(['time','feed_id','frequency'],dtype=object)
        for k,v in [('az_start',0.0),('za_start',0.0),('fch1',float(frame.fch1/1e6)),
                    ('foff',float(frame.df/1e6)),('src_dej',0.0),('src_raj',0.0),
                    ('tsamp',float(frame.dt)),('tstart',58832.0)]:
            d.attrs[k]=np.float64(v)
        for k,v in [('data_type',1),('machine_id',20),('nbits',32),
                    ('nchans',frame.fchans),('nifs',1),('telescope_id',6)]:
            d.attrs[k]=np.int64(v)
        d.attrs['source_name']='SYNTHETIC'

# one frame, all signals
frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')

area_w1 = profile_area(1 * DF.value)
base_level = frame.get_intensity(snr=SNR)

# build the (width, rep) list, then spread across the band
cells = [(w, r) for w in WIDTHS for r in range(N_REP)]
positions = np.linspace(SAFE_LO, SAFE_HI, len(cells)).astype(int)
spacing_khz = (positions[1]-positions[0]) * DF.value / 1e3
print("="*60)
print(f"Clean-band consistency test: {len(WIDTHS)} widths x {N_REP} reps = {len(cells)} signals")
print(f"SNR {SNR}, equal total power, spacing ~{spacing_khz:.1f} kHz")
print("="*60)

# GUARD: refuse to inject anything into the flagged rolloff zone
for ch in positions:
    assert FLAG < ch < FCHANS - FLAG, f"channel {ch} is in the flagged rolloff zone!"
print(f"All {len(positions)} signals in clean band [{FLAG}, {FCHANS-FLAG}].")

records = []
for (w, r), ch in zip(cells, positions):
    width_hz = w * DF.value
    level = base_level * (area_w1 / profile_area(width_hz))
    drift = DRIFTS[r % len(DRIFTS)]
    f0 = frame.get_frequency(index=int(ch))
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=drift*u.Hz/u.s),
                     stg.constant_t_profile(level=level),
                     stg.lorentzian_f_profile(width=width_hz*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    records.append({'width_bins': w, 'rep': r, 'channel': int(ch),
                    'frequency': f0/1e6, 'snr': SNR, 'drift_rate': drift,
                    'level': level})

save_h5(frame, H5_PATH)
pd.DataFrame(records).to_csv(CSV_PATH, index=False)
print(f"Saved: {H5_PATH}")
print(f"Saved: {CSV_PATH}")
print("\nNow ONE BLISS run: python analyze_cleanband.py")
