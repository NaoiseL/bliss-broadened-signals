#!/usr/bin/env python3
"""
make_pure_noise.py
------------------
The control test. A frame with ONLY noise -- no injected signals at all.
If BLISS reports a high-SNR (especially WIDE) hit here, then the width-200
"SNR 29" detection is partly an artifact of integrating noise, not real signal.
If BLISS reports nothing (or only scattered low-SNR junk), the width-200
detection was genuine signal.

Same frame parameters and same noise statistics as the signal frames, so it's
an apples-to-apples control.

venv + HDF5_PLUGIN_PATH.  Output: data/pure_noise/pure_noise.h5
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import h5py, os

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/pure_noise")
os.makedirs(OUT_DIR, exist_ok=True)

FCHANS, TCHANS = 262144, 16
DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
NOISE_MEAN = 10.0

H5_PATH = os.path.join(OUT_DIR, "pure_noise.h5")
CSV_PATH = os.path.join(OUT_DIR, "pure_noise.csv")


def save_h5(frame, path):
    data = np.asarray(frame.get_data(), dtype=np.float32)[:, np.newaxis, :]
    mask = np.zeros_like(data, dtype=np.uint8)
    with h5py.File(path, 'w') as h5:
        h5.attrs['CLASS'] = 'FILTERBANK'; h5.attrs['VERSION'] = '1.0'
        d = h5.create_dataset('data', data=data)
        h5.create_dataset('mask', data=mask)
        d.attrs['DIMENSION_LABELS'] = np.array(['time', 'feed_id', 'frequency'], dtype=object)
        for k, v in [('az_start', 0.0), ('za_start', 0.0), ('fch1', float(frame.fch1 / 1e6)),
                     ('foff', float(frame.df / 1e6)), ('src_dej', 0.0), ('src_raj', 0.0),
                     ('tsamp', float(frame.dt)), ('tstart', 58832.0)]:
            d.attrs[k] = np.float64(v)
        for k, v in [('data_type', 1), ('machine_id', 20), ('nbits', 32),
                     ('nchans', frame.fchans), ('nifs', 1), ('telescope_id', 6)]:
            d.attrs[k] = np.int64(v)
        d.attrs['source_name'] = 'SYNTHETIC'


print("=" * 60)
print("PURE NOISE control frame -- NO signals injected")
print("=" * 60)
frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
save_h5(frame, H5_PATH)
# empty truth file (no signals) -- analyzer just lists whatever BLISS finds
pd.DataFrame(columns=['width_bins', 'channel', 'frequency', 'snr',
                      'drift_rate', 'level', 'width_hz']).to_csv(CSV_PATH, index=False)
print(f"Saved: {H5_PATH}")
print("No signals. Now run analyze_pure_noise.py -- ANY hit here is noise.")
