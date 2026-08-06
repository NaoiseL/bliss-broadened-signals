#!/usr/bin/env python3
"""
make_contamination_test.py
--------------------------
Prove that BLISS's GLOBAL noise estimate causes cross-contamination: the same
signal can be detected when alone and missed when the frame is crowded with
other wide signals.

Builds TWO frames:
  A (isolated): one width-200 signal, SNR 30, equal-total-power, empty band.
  B (crowded) : the IDENTICAL width-200 signal (same level, same channel)
                PLUS many other wide signals filling the band.

The test signal is injected with the exact same level and channel in both, so
any difference in detection is due ONLY to what else is in the frame.

Output: data/contamination/isolated.h5, crowded.h5, + truth CSVs.
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import h5py, os

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/contamination")
os.makedirs(OUT_DIR, exist_ok=True)

FCHANS, TCHANS = 262144, 16
DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
NOISE_MEAN = 10.0
SNR = 30

TEST_WIDTH = 200
TEST_CHANNEL = 131072          # dead centre, identical in both frames

# contaminators for the crowded frame: many wide signals across the band
CROWD_WIDTHS = [160, 170, 180, 190, 200, 210]
CROWD_REPS = 6                 # 36 contaminators, like the crossover frame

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
    _AREA[k]=a; return a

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

# --- shared reference so the test signal level is identical in both frames ---
ref_frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
ref_frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
area_w1 = profile_area(1 * DF.value)
base_level = ref_frame.get_intensity(snr=SNR)
test_width_hz = TEST_WIDTH * DF.value
TEST_LEVEL = base_level * (area_w1 / profile_area(test_width_hz))
print(f"Test signal: width {TEST_WIDTH}, SNR {SNR}, level = {TEST_LEVEL:.5f}, "
      f"channel {TEST_CHANNEL} (identical in both frames)")

def inject_test_signal(frame):
    f0 = frame.get_frequency(index=TEST_CHANNEL)
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=TEST_LEVEL),
                     stg.lorentzian_f_profile(width=test_width_hz*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    return f0

# ---------- Frame A: isolated ----------
fa = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
fa.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
f0 = inject_test_signal(fa)
save_h5(fa, os.path.join(OUT_DIR, "isolated.h5"))
pd.DataFrame([{'role':'test','width_bins':TEST_WIDTH,'channel':TEST_CHANNEL,
               'frequency':f0/1e6,'snr':SNR,'level':TEST_LEVEL}]
             ).to_csv(os.path.join(OUT_DIR,"isolated.csv"), index=False)
print("Frame A (isolated): 1 signal. saved isolated.h5")

# ---------- Frame B: crowded ----------
fb = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
fb.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
f0b = inject_test_signal(fb)               # SAME test signal first
rows = [{'role':'test','width_bins':TEST_WIDTH,'channel':TEST_CHANNEL,
         'frequency':f0b/1e6,'snr':SNR,'level':TEST_LEVEL}]
# add contaminators everywhere EXCEPT near the test channel
cells = [(w,r) for w in CROWD_WIDTHS for r in range(CROWD_REPS)]
positions = np.linspace(8000, FCHANS-8000, len(cells)).astype(int)
for (w,r),ch in zip(cells, positions):
    if abs(ch - TEST_CHANNEL) < 8000:      # don't sit on top of the test signal
        continue
    whz = w*DF.value
    lvl = base_level * (area_w1/profile_area(whz))
    f0c = fb.get_frequency(index=int(ch))
    fb.add_signal(stg.constant_path(f_start=f0c, drift_rate=0*u.Hz/u.s),
                  stg.constant_t_profile(level=lvl),
                  stg.lorentzian_f_profile(width=whz*u.Hz),
                  stg.constant_bp_profile(level=1), doppler_smearing=True)
    rows.append({'role':'crowd','width_bins':w,'channel':int(ch),
                 'frequency':f0c/1e6,'snr':SNR,'level':lvl})
save_h5(fb, os.path.join(OUT_DIR, "crowded.h5"))
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR,"crowded.csv"), index=False)
print(f"Frame B (crowded): test signal + {len(rows)-1} contaminators. saved crowded.h5")
print("\nNow run: python analyze_contamination.py  (two BLISS runs, ~12 min)")
