#!/usr/bin/env python3
"""
run_detailed_sweep.py
---------------------
Detailed broadening-penalty measurement with REPEATS, one signal per frame
(no noise-estimate cross-contamination -- the BLISS noise floor/power are the
mean/stddev of the whole frame, so only one signal per frame is clean).

Builds on the first sweep: 6 widths, width-aware SNR ladders centred on each
width's known threshold, 3 repeats per cell (independent noise draws) so each
(width, SNR) cell yields a DETECTION FRACTION rather than a single hit/miss.

~54 runs x ~6 min = ~5.4 h. RESUMABLE: completed cells are skipped and results
are written after every run. At the end it generates three plots.

Usage (venv + HDF5_PLUGIN_PATH):
    python run_detailed_sweep.py
Outputs:
    results/detailed_sweep.csv
    results/penalty_curve.png          (threshold SNR vs width -- the headline)
    results/detection_grid.png         (detection-fraction heatmap)
    results/detection_scurves.png      (detection fraction vs SNR, per width)
"""
from astropy import units as u
import setigen as stg
import numpy as np
import pandas as pd
import h5py, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.expanduser("~/Documents/bliss-project/data/detailed_sweep")
RES_DIR = os.path.expanduser("~/Documents/bliss-project/results")
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)
RES_CSV = os.path.join(RES_DIR, "detailed_sweep.csv")

FCHANS, TCHANS = 262144, 16
DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
NOISE_MEAN = 10.0
SNR_THRESHOLD = 8.0
FREQ_TOL = 0.009

# width -> {SNR ladder, repeats}.  Ladders bracket each width's threshold
# (from the first clean sweep: w1~12, w10~40, w50~140, w100~250, w200~350).
PLAN = {
    1:   {'snrs': [8, 12, 18],     'reps': 3},
    10:  {'snrs': [25, 40, 60],    'reps': 3},
    30:  {'snrs': [50, 80, 120],   'reps': 3},
    50:  {'snrs': [100, 140, 190], 'reps': 3},
    100: {'snrs': [180, 250, 330], 'reps': 3},
    200: {'snrs': [280, 360, 450], 'reps': 3},
}

ROLLOFF = 0.20
FLAG = round(FCHANS * ROLLOFF)
CENTER = FCHANS // 2
BASE_SEED = 90000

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

def make_frame(width, snr, seed, path):
    np.random.seed(seed)
    frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1)
    frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
    width_hz = width * DF.value
    area_w1 = profile_area(1 * DF.value)
    level = frame.get_intensity(snr=snr) * (area_w1 / profile_area(width_hz))
    f0 = frame.get_frequency(index=CENTER)
    frame.add_signal(stg.constant_path(f_start=f0, drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=level),
                     stg.lorentzian_f_profile(width=width_hz*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    save_h5(frame, path)
    return f0/1e6, level

def run_bliss(h5_file):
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
    ch = bliss.drift_search.hit_search(c, ho)
    hits = []
    for obs in ch.observations:
        for scan in obs.scans:
            try:
                for h in scan.hits():
                    hits.append((h.start_freq_MHz, getattr(h, 'snr', np.nan)))
            except Exception as e:
                print("  warn:", e)
    return hits

# ---- resume ----
done = set()
rows = []
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    rows = prev.to_dict('records')
    for r in rows:
        done.add((int(r['width']), int(r['snr']), int(r['rep'])))
    print(f"Resuming: {len(done)} runs already done.")

cells = [(w, s, r) for w, v in PLAN.items() for s in v['snrs'] for r in range(v['reps'])]
print("="*64)
print(f"DETAILED SWEEP -- {len(cells)} runs, one signal per frame, 3 reps/cell")
print(f"~6 min each -> ~{round(len(cells)*6/60,1)} h ({len(done)} done)")
print("="*64)

for i, (w, s, rep) in enumerate(cells, 1):
    if (w, s, rep) in done:
        continue
    h5 = os.path.join(OUT_DIR, f"w{w}_snr{s}_r{rep}.h5")
    print(f"\n[{i}/{len(cells)}] width {w}, SNR {s}, rep {rep}: gen + BLISS...")
    freq, level = make_frame(w, s, BASE_SEED + i, h5)
    hits = run_bliss(h5)
    refl = 2 * float(FCH1/u.MHz) - freq
    det, snr = False, np.nan
    if hits:
        hf = np.array([h[0] for h in hits])
        j = int(np.argmin(np.abs(hf - refl)))
        if abs(hf[j] - refl) <= FREQ_TOL:
            det, snr = True, hits[j][1]
    print(f"    {len(hits)} hit(s); {'DET SNR %.1f' % snr if det else 'miss'}")
    rows.append({'width': w, 'snr': s, 'rep': rep, 'inj_level': level,
                 'n_hits': len(hits), 'detected': bool(det), 'bliss_snr': snr})
    try:
        os.remove(h5)   # frames are large; delete after analysis to save disk
    except OSError:
        pass
    pd.DataFrame(rows).to_csv(RES_CSV, index=False)

df = pd.DataFrame(rows)
print("\nAll runs complete. Building plots...")

# ---- aggregate to detection fraction per (width, snr) ----
agg = (df.groupby(['width', 'snr'])
         .agg(frac=('detected', 'mean'), n=('detected', 'size'),
              med_snr=('bliss_snr', 'median'))
         .reset_index())
agg.to_csv(os.path.join(RES_DIR, "detailed_sweep_agg.csv"), index=False)

widths = sorted(PLAN.keys())

# ---- estimate threshold SNR50 per width (linear interp on detection fraction) ----
def threshold(width):
    sub = agg[agg.width == width].sort_values('snr')
    xs, ys = sub.snr.values, sub.frac.values
    if (ys >= 0.5).all(): return xs[0]      # detected even at lowest tested
    if (ys < 0.5).all():  return np.nan     # never reaches 50%
    for k in range(1, len(xs)):
        if ys[k-1] < 0.5 <= ys[k]:
            t = (0.5 - ys[k-1]) / (ys[k] - ys[k-1])
            return xs[k-1] + t * (xs[k] - xs[k-1])
    return np.nan

thr = {w: threshold(w) for w in widths}

# ===== PLOT 1: penalty curve (threshold SNR vs width) -- the headline =====
fig, ax = plt.subplots(figsize=(8, 5.5), dpi=140)
wv = [w for w in widths if np.isfinite(thr[w])]
tv = [thr[w] for w in wv]
ax.plot(wv, tv, 'o-', color="#7a1f2b", lw=2, ms=8)
for w, t in zip(wv, tv):
    ax.annotate(f"{t:.0f}", (w, t), textcoords="offset points",
                xytext=(0, 10), ha='center', fontsize=9, color="#7a1f2b")
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel("signal width (channels)", fontsize=11)
ax.set_ylabel("detection threshold  SNR$_{50}$", fontsize=11)
ax.set_title("Broadening penalty: detection threshold vs width\n"
             "(equal total power; higher = harder to detect)", fontsize=12)
ax.grid(True, which='both', alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(RES_DIR, "penalty_curve.png"), bbox_inches='tight')
plt.close(fig)

# ===== PLOT 2: detection-fraction heatmap =====
all_snrs = sorted({s for v in PLAN.values() for s in v['snrs']})
grid = np.full((len(widths), len(all_snrs)), np.nan)
for iw, w in enumerate(widths):
    for js, s in enumerate(all_snrs):
        cell = agg[(agg.width == w) & (agg.snr == s)]
        if len(cell): grid[iw, js] = cell.iloc[0].frac
fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
im = ax.imshow(grid, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1, origin='lower')
ax.set_xticks(range(len(all_snrs))); ax.set_xticklabels(all_snrs, fontsize=8, rotation=45)
ax.set_yticks(range(len(widths))); ax.set_yticklabels(widths)
ax.set_xlabel("injected SNR"); ax.set_ylabel("width (channels)")
ax.set_title("Detection fraction (green=detected, red=missed)")
for iw in range(len(widths)):
    for js in range(len(all_snrs)):
        if np.isfinite(grid[iw, js]):
            ax.text(js, iw, f"{grid[iw,js]:.0%}", ha='center', va='center', fontsize=7)
fig.colorbar(im, ax=ax, label="detection fraction")
fig.tight_layout()
fig.savefig(os.path.join(RES_DIR, "detection_grid.png"), bbox_inches='tight')
plt.close(fig)

# ===== PLOT 3: detection-fraction S-curves per width =====
fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=140)
cmap = plt.cm.viridis(np.linspace(0, 0.9, len(widths)))
for c, w in zip(cmap, widths):
    sub = agg[agg.width == w].sort_values('snr')
    ax.plot(sub.snr, sub.frac, 'o-', color=c, label=f"width {w}", lw=1.8)
ax.axhline(0.5, color='grey', ls=':', lw=1)
ax.set_xscale('log')
ax.set_xlabel("injected SNR"); ax.set_ylabel("detection fraction")
ax.set_title("Detection vs SNR for each width\n(curve shifts right = broadening penalty)")
ax.legend(fontsize=8, frameon=False); ax.grid(True, alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(RES_DIR, "detection_scurves.png"), bbox_inches='tight')
plt.close(fig)

# ---- text summary ----
print("\n" + "="*64)
print("THRESHOLD SNR50 PER WIDTH (the broadening penalty)")
print("="*64)
print(f"  {'width':>6} {'SNR50':>8}")
for w in widths:
    t = thr[w]
    print(f"  {w:>6} {('%.0f' % t) if np.isfinite(t) else '>max':>8}")
print(f"""
Saved:
  {RES_CSV}
  {RES_DIR}/penalty_curve.png      (threshold vs width -- headline)
  {RES_DIR}/detection_grid.png     (fraction heatmap)
  {RES_DIR}/detection_scurves.png  (fraction vs SNR per width)

Threshold rising with width = the broadening penalty, now with 3 reps/cell.
If a width shows '>max', its threshold is above the tested range -- extend it.
""")
