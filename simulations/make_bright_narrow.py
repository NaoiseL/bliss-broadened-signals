#!/usr/bin/env python3
"""
make_bright_narrow.py
---------------------
Sanity check: does BLISS detect a NARROWBAND (width-1) signal when it is BRIGHT?

The equal-total-power narrow signals were missed because they were FAINT per
channel (near the noise floor). Voyager is detected because it is a bright real
carrier. This injects several width-1 signals at a RANGE of absolute peak
levels (faint -> very bright), all in clean band, single frame, so we can see
the level at which a narrowband signal becomes detectable.

If the bright width-1 signals are detected and the faint ones are not, that
confirms: BLISS is NOT blind to narrowband -- the earlier misses were just
because equal-power normalisation made the narrow signals faint.

Output: data/bright_narrow/bright_narrow.h5 + bright_narrow.csv
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import h5py, os

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/bright_narrow")
os.makedirs(OUT_DIR, exist_ok=True)

FCHANS, TCHANS = 262144, 16
DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
NOISE_MEAN = 10.0

# width-1 signals at a ladder of ABSOLUTE peak levels above the noise mean.
# noise mean ~10, per-channel noise sigma is small; these span faint->very bright.
PEAK_LEVELS = [1.0, 2.0, 4.0, 8.0, 16.0, 40.0]   # absolute injected level
N_REP = 4
DRIFTS = [0.0, 0.5, -0.5, 1.0]

# --- clean-band placement (same fix as cleanband) ---
ROLLOFF = 0.20
FLAG = round(FCHANS * ROLLOFF)
MAX_DRIFT_CHANS = round(2 * TCHANS * DT.value / DF.value)
MARGIN = 1 + MAX_DRIFT_CHANS + 500          # width-1, so tiny width margin
SAFE_LO = FLAG + MARGIN
SAFE_HI = FCHANS - FLAG - MARGIN

H5_PATH = os.path.join(OUT_DIR, "bright_narrow.h5")
CSV_PATH = os.path.join(OUT_DIR, "bright_narrow.csv")

def save_h5(frame, path):
    data = np.asarray(frame.get_data(), dtype=np.float32)[:, np.newaxis, :]
    mask = np.zeros_like(data, dtype=np.uint8)
    with h5py.File(path,'w') as h5:
        h5.attrs['CLASS']='FILTERBANK'; h5.attrs['VERSION']='1.0'
        d=h5.create_dataset('data',data=data); h5.create_dataset('mask',data=mask)
        d.attrs['DIMENSION_LABELS']=np.array(['time','feed_id','frequency'],dtype=object)
        for k,v in [('az_start',0.0),('za_start',0.0),('fch1',float(frame.fch1/1e6)),
                    ('foff',float(frame.df/1e6)),('src_dej',0.0),('src_raj',0.0),
                    ('tsamp',float(frame.dt)),('tstart',58832.0)]:
            d.attrs[k]=np.float64(v)
        for k,v in [('data_type',1),('machine_id',20),('nbits',32),
                    ('nchans',frame.fchans),('nifs',1),('telescope_id',6)]:
            d.attrs[k]=np.int64(v)
        d.attrs['source_name']='SYNTHETIC'

frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')

cells = [(lvl, r) for lvl in PEAK_LEVELS for r in range(N_REP)]
positions = np.linspace(SAFE_LO, SAFE_HI, len(cells)).astype(int)
for ch in positions:
    assert FLAG < ch < FCHANS - FLAG, f"channel {ch} in flagged zone!"
spacing_khz = (positions[1]-positions[0]) * DF.value / 1e3

print("="*60)
print(f"Bright-narrow check: {len(PEAK_LEVELS)} levels x {N_REP} reps = {len(cells)} width-1 signals")
print(f"absolute peak levels {PEAK_LEVELS}, spacing ~{spacing_khz:.1f} kHz, clean band")
print("="*60)

records = []
for (lvl, r), ch in zip(cells, positions):
    drift = DRIFTS[r % len(DRIFTS)]
    f0 = frame.get_frequency(index=int(ch))
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=drift*u.Hz/u.s),
                     stg.constant_t_profile(level=lvl),
                     stg.lorentzian_f_profile(width=1*DF.value*u.Hz),   # width 1 = narrowband
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    records.append({'peak_level': lvl, 'rep': r, 'channel': int(ch),
                    'frequency': f0/1e6, 'drift_rate': drift})

save_h5(frame, H5_PATH)
pd.DataFrame(records).to_csv(CSV_PATH, index=False)
print(f"All {len(positions)} signals in clean band [{FLAG}, {FCHANS-FLAG}].")
print(f"Saved: {H5_PATH}\nSaved: {CSV_PATH}")
print("\nNow ONE BLISS run: python analyze_bright_narrow.py")
