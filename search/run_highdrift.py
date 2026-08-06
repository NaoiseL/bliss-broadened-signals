#!/usr/bin/env python3
# VERSION_TAG: bank-efficiency-v15-matchedfa
"""
run_highdrift.py — extend the drift study to 4-10 Hz/s (the regime real surveys use).

WHY THIS RUN EXISTS
  Everything measured so far injected signals at 0-2 Hz/s. BL surveys typically
  search to ~4 Hz/s and a commonly quoted "broadly typical" drift is nearer 10 Hz/s,
  so the interesting regime is largely unmeasured. This run injects at 0, 4, 6, 8
  and 10 Hz/s and measures BOTH detectors' thresholds across width.

THREE DESIGN POINTS THAT MAKE IT VALID (each fixes a real trap)

  1. SEARCH RANGE MUST BRACKET THE INJECTED DRIFT.
     run_drift_detectability_fixed.py hardcodes +/-2.5 Hz/s. Injecting at 10 Hz/s
     under a +/-2.5 search finds nothing. Here the range is set from the grid
     (DRIFT_SEARCH = max injected + margin) and is reported in every output.

  2. THIS RUN MEASURES ITS OWN FALSE-ALARM FLOOR.
     A wider range means more candidate drift rows (~490 at +/-2.5, ~1961 at +/-10),
     and more rows give noise more chances to fluke high, so the bank floor rises
     (measured previously: 18.55 -> 24.05 -> 30.25). Stage 0 measures the floor for
     THIS range from pure-noise frames. Inheriting an older floor would silently
     bias every bank threshold derived from it.

  3. DRIFT 0 IS MEASURED INSIDE THIS RUN, NOT INHERITED.
     Because each run carries its own floor, thresholds are NOT comparable across
     runs. So the zero-drift anchor is re-measured here, under this run's floor,
     making every "drift helps/hurts by X%" statement an internal comparison.
     (This is the same discipline that made the smear-to-width test clean.)

WHAT IT RECORDS
  Per frame: standard SNR, bank SNR, and best_width (which template won). The last
  one is new and worth having: desmear at high drift broadens EVERY signal (~70
  channels of smear at 10 Hz/s), so template selection is expected to shift toward
  wider templates even for narrow signals. That is a prediction this run can check.

NOTE ON THE BANK
  BANK_WIDTHS is deliberately UNCHANGED from every previous run. Desmear at 10 Hz/s
  averages ~65 channels, so every signal is broadened by roughly that much: a
  width-1 signal presents as ~65 channels wide (template selection should jump from
  1 to the 50/120 region), while a width-300 signal is only mildly affected. The
  bank may therefore be MIS-matched at the narrow/high-drift corner rather than the
  wide one. Changing the bank would change the floor and break comparability, so
  the right move is to MEASURE the effect here (best_width is recorded per frame)
  and treat "re-space the bank for high drift" as a separate deliberate study.

COST
  9 widths x 5 drifts x 13 SNR x REPS. The plane is ~4x the +/-2.5 size (1961 rows
  x 262144 ch ~ 2 GB), so use FEWER workers than usual on the 11 GB card.
  REPS=20 -> ~11,700 frames -> plan on an overnight run. Fully resumable.

LAUNCH (single pasteable lines; detach Ctrl-b then d)
    tmux new -s hdrift bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    BLISS_WORKERS=2 python run_highdrift.py 2>&1 | tee -a ~/bliss-project/results/highdrift_log.txt

Check:
    wc -l ~/bliss-project/results/highdrift.csv

Smoke test first (few minutes, separate outputs, confirms the range/floor plumbing):
    BLISS_WORKERS=2 python run_highdrift.py --smoke

Re-plot only, once data exists:
    python run_highdrift.py --plot-only
"""
import argparse, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from astropy import units as u
import setigen as stg
import h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cupy as cp; HAVE_CUPY = True
except Exception:
    cp = None; HAVE_CUPY = False

N_WORKERS = int(os.environ.get("BLISS_WORKERS", "2"))   # fewer: the plane is ~4x bigger
DEVICE = "cuda:0"
ROOT = os.path.expanduser("~/bliss-project")
OUT_DIR = os.path.join(ROOT, "data", "highdrift"); RES_DIR = os.path.join(ROOT, "results")

FCHANS, TCHANS = 262144, 16
DF = 2.7939677*u.Hz; DT = 18.253611*u.s; FCH1 = 1500*u.MHz
NOISE_MEAN = 10.0; SNR_THRESHOLD = 8.0
CENTER = FCHANS//2; ROLLOFF = 0.20; FLAG = round(FCHANS*ROLLOFF)
SIG_CENTER = CENTER          # location-locked (freq reflection maps centre->centre)
BANK_PAD = 2048
# If set, the BANK also searches the full SEARCH_HW window instead of a kernel-sized
# window around the known injection site, so bank and standard pay the SAME blind-search
# cost. Required for an honest ABSOLUTE gain; irrelevant for bank-vs-bank ranking.
BANK_BLIND = os.environ.get("BLISS_BANK_BLIND", "") not in ("", "0")
CLEAN_LO, CLEAN_HI = FLAG, FCHANS-FLAG

# PROOF-OF-CONCEPT SCOPE ------------------------------------------------------
# The signal location is KNOWN in this study (location-locked at SIG_CENTER), so
# there is no reason to scan the whole 157k-channel clean band: that is a blind-
# search cost, and this is a characterisation run. Both detectors are restricted
# to a window around the known location. This is self-consistent because stage 0
# measures the false-alarm floor with the IDENTICAL window, so every advantage is
# still priced into the bar the signal must beat.
# CAVEAT ON THE BIAS DIRECTION: the standard search uses +/-SEARCH_HW (24576 ch)
# while the bank's widest template window is +/-(k.size//2 + BANK_PAD) ~ 19088 ch.
# Standard therefore searches ~29% MORE channels, gets more noise chances, and
# carries a higher floor -- which inflates the apparent gain rather than
# understating it. The two searches are each self-consistent against their own
# measured floor, but they are NOT matched in search volume; equalising the
# windows is the clean fix if the absolute gain matters.
# SEARCH_HW is env-configurable so spawned workers inherit it (see --search-hw).
# 12288 = the original location-locked characterisation window (15.6% of the clean band).
# >=78643 clamps to the FULL clean band, i.e. a genuine blind search for `standard`,
# matching run_gain_refined_fixed.py (the refined_gain_fit.csv / 5.13x study). Use the
# full band whenever the ABSOLUTE gain matters; the small window is fine for
# bank-vs-bank ranking only.
SEARCH_HW = int(os.environ.get("BLISS_SEARCH_HW", "12288"))

# If set, `standard` is judged against this FIXED bar instead of its measured
# false-alarm floor. run_gain_refined_fixed.py (the 5.13x study) used a fixed 8.0
# for standard while judging the bank against its measured floor; set this to 8.0
# to reproduce that convention exactly.
_sft = os.environ.get("BLISS_STD_FIXED_THRESHOLD", "")
STD_FIXED_THRESHOLD = float(_sft) if _sft else None
ROW_CHUNK = 256          # convolve/reduce in drift-row blocks (memory ceiling)
BANK_WIDTHS = [int(x) for x in
               os.environ.get("BLISS_BANK_WIDTHS", "1,3,8,20,50,120,300").split(",")]
# ^ the template bank. Default is the standard seven-template bank (UNCHANGED from every
# previous run — see header note). Overridable via --bank-widths for the bank-efficiency
# test (report item ii): read from ENV so spawned workers (mp spawn re-imports) inherit it.

# full grid (use --full; overnight)
WIDTHS = [1, 3, 8, 20, 45, 90, 150, 220, 300]
DRIFTS = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]       # 0.0 = in-run anchor (design point 3)
# To LOCATE THE BANK TURNOVER (report item iii): the bank keeps improving through
# 10 Hz/s because a smeared narrow signal still fits some template. The turnover
# comes when the smear exceeds the WIDEST template (w300 ~ 838 Hz), i.e. drift ~
# 838/6.53 ~ 128 Hz/s. Sweep well past that with --turnover to see the gain bend
# and cross 1. Coarse drift resolution keeps the row count GPU-safe over the wide
# range (see DRIFT_RESOLUTION below) -- fine steps aren't needed to see a turnover.
TURNOVER_DRIFTS = [0.0, 10.0, 20.0, 40.0, 60.0, 90.0, 120.0, 150.0]
# Extended ladder for chasing the WIDE-signal turnover, which the ±150 run showed
# lies beyond 150 Hz/s. Selected with --turnover-far.
TURNOVER_DRIFTS_FAR = [0.0, 20.0, 60.0, 90.0, 120.0, 150.0, 180.0, 220.0, 250.0]
NPTS = int(os.environ.get("BLISS_NPTS", "15")); REPS = 20
NOISE_FRAMES = 100                             # 100 frames -> a stable 95th pct
# proof-of-concept grid (default): enough to see the effect and prove the plumbing
POC_WIDTHS = [1, 8, 90, 300]
POC_DRIFTS = [0.0, 4.0, 10.0]                  # anchor + mid + top of the range
POC_REPS = 8
POC_NOISE = 20
# Percentile of the pure-noise response used as each detector's false-alarm floor.
# Applied to BOTH detectors, so omitting --std-threshold gives a MATCHED false-alarm-rate
# comparison (95 -> 5% FA, 99 -> 1% FA). Matched FA is the defensible basis for comparing
# two detectors; --std-threshold 8.0 instead holds `standard` to the conventional SETI
# survey bar, which is ~30% stricter than its own 95th pct and inflates the measured gain.
FLOOR_PCT = float(os.environ.get("BLISS_FLOOR_PCT", "95"))

# search range must bracket the largest injected drift, with margin
DRIFT_MARGIN = 0.5
# DRIFT_SEARCH / DRIFT_RESOLUTION are read from the environment so that spawned
# worker processes (mp spawn re-imports this module fresh) inherit the same values
# main() chose. main() sets these env vars before creating the process pool.
DRIFT_SEARCH = float(os.environ.get("BLISS_DRIFT_SEARCH",
                                    max(DRIFTS) + DRIFT_MARGIN))   # default +/-10.5
# Drift-search step in units of BLISS's unit resolution (foff/total_time). The
# original +/-10.5 run used 2058 rows at resolution 1 (GPU-proven). A wide turnover
# sweep (+/-150) at resolution 1 would need ~29k rows and OOM; resolution 14-16
# keeps it near 1800-2000 rows, matching the proven-safe cost.
DRIFT_RESOLUTION = int(os.environ.get("BLISS_DRIFT_RESOLUTION", "1"))

# ladder centres (zero-drift models from the refined run); drift lowers wide thresholds,
# so the ladder is deliberately opened DOWNWARD to keep high-drift cells bracketed
_WR = np.array([10, 30, 50, 100, 200]); _SR = np.array([56.0, 126.67, 165.71, 217.89, 346.13])
_A = np.polyfit(np.log10(_WR), np.log10(_SR), 1)
def thr0(w):      return float(10**np.polyval(_A, np.log10(w)))
def bank_thr0(w): return 25.2*w**0.18
def smear_bins(drift):
    """Channels a signal is smeared across within one time sample at this drift."""
    return max(1.0, abs(drift)*float(DT.value)/float(DF.value))   # ~6.53 ch per Hz/s

def ladder(w, drift=0.0):
    """SNR ladder for (width, drift). MUST bracket the threshold or the logistic
    fit returns nothing for that cell.

    Drift smears a signal over `smear` channels. If smear <= width the signal
    already fills that span and little changes. If smear >> width (a NARROW signal
    at high drift) the signal's power is spread over `smear` channels and desmear
    sums them back with only sqrt(smear) noise reduction -> a net ~sqrt(smear/w)
    SNR LOSS, so the threshold RISES steeply. At 10 Hz/s smear ~65 ch, so a
    width-1 threshold climbs ~8x and a fixed ladder capped near SNR 25 would run
    clean off the top and yield no measurement at all.

    So the top of the ladder is scaled by sqrt(smear/width) when smear exceeds
    the width; the bottom stays low because WIDE signals get easier with drift."""
    cs, cb = thr0(w), bank_thr0(w)
    mult = float(np.sqrt(max(1.0, smear_bins(drift)/max(1.0, w))))
    lo = min(cb*0.25, cs*0.35)
    hi = cs*1.60*mult
    return sorted(set(int(round(x)) for x in np.geomspace(max(3, lo), hi, NPTS)))

# ---------------- generation (identical to the validated path) ----------------
_AREA = {}
def profile_area(width_hz):
    k = round(width_hz, 6)
    if k in _AREA: return _AREA[k]
    tf = stg.Frame(fchans=8192, tchans=1, df=DF, dt=DT, fch1=FCH1)
    tf.add_noise(x_mean=0.0, noise_type='chi2')
    tf.add_signal(stg.constant_path(f_start=tf.get_frequency(index=4096), drift_rate=0*u.Hz/u.s),
                  stg.constant_t_profile(level=1.0),
                  stg.lorentzian_f_profile(width=width_hz*u.Hz),
                  stg.constant_bp_profile(level=1), doppler_smearing=False)
    a = np.asarray(tf.get_data(), dtype=np.float64)[0].sum(); _AREA[k] = a; return a

def save_h5(frame, path):
    data = np.asarray(frame.get_data(), dtype=np.float32)[:, np.newaxis, :]
    with h5py.File(path, 'w') as h5:
        h5.attrs['CLASS'] = 'FILTERBANK'; h5.attrs['VERSION'] = '1.0'
        d = h5.create_dataset('data', data=data)
        h5.create_dataset('mask', data=np.zeros_like(data, dtype=np.uint8))
        d.attrs['DIMENSION_LABELS'] = np.array(['time', 'feed_id', 'frequency'], dtype=object)
        for k, v in [('az_start', 0.0), ('za_start', 0.0), ('fch1', float(frame.fch1/1e6)),
                     ('foff', float(frame.df/1e6)), ('src_dej', 0.0), ('src_raj', 0.0),
                     ('tsamp', float(frame.dt)), ('tstart', 58832.0)]: d.attrs[k] = np.float64(v)
        for k, v in [('data_type', 1), ('machine_id', 20), ('nbits', 32),
                     ('nchans', frame.fchans), ('nifs', 1), ('telescope_id', 6)]: d.attrs[k] = np.int64(v)
        d.attrs['source_name'] = 'SYNTHETIC'

def make_frame(width, snr, drift, seed, path):
    # setigen draws noise from Frame.rng = np.random.default_rng(seed), i.e. the NEW
    # Generator API. np.random.seed() seeds only the LEGACY global RNG and has NO effect
    # here, so the seed MUST be passed to stg.Frame(seed=...) or frames are not
    # reproducible. (Verified: without it the same seed yields different frames.)
    np.random.seed(seed)                      # kept for any legacy-RNG consumers
    frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1, seed=seed)
    frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
    wh = width*DF.value
    level = frame.get_intensity(snr=snr)*(profile_area(1*DF.value)/profile_area(wh))
    frame.add_signal(stg.constant_path(f_start=frame.get_frequency(index=CENTER),
                                       drift_rate=drift*u.Hz/u.s),
                     stg.constant_t_profile(level=level),
                     stg.lorentzian_f_profile(width=wh*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=True)
    save_h5(frame, path)

def make_noise_frame(seed, path):
    # setigen draws noise from Frame.rng = np.random.default_rng(seed), i.e. the NEW
    # Generator API. np.random.seed() seeds only the LEGACY global RNG and has NO effect
    # here, so the seed MUST be passed to stg.Frame(seed=...) or frames are not
    # reproducible. (Verified: without it the same seed yields different frames.)
    np.random.seed(seed)                      # kept for any legacy-RNG consumers
    frame = stg.Frame(fchans=FCHANS, tchans=TCHANS, df=DF, dt=DT, fch1=FCH1, seed=seed)
    frame.add_noise(x_mean=NOISE_MEAN, noise_type='chi2')
    save_h5(frame, path)

def render_kernel(width):
    frame = stg.Frame(fchans=FCHANS, tchans=1, df=DF, dt=DT, fch1=FCH1)
    frame.add_noise(x_mean=0.0, noise_type='chi2')
    frame.add_signal(stg.constant_path(f_start=frame.get_frequency(index=CENTER), drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=1.0),
                     stg.lorentzian_f_profile(width=width*DF.value*u.Hz),
                     stg.constant_bp_profile(level=1), doppler_smearing=False)
    prof = np.asarray(frame.get_data(), dtype=np.float64)[0]
    prof = prof-np.median(prof); prof[prof < 0] = 0
    eff = 1.0/((prof/prof.sum())**2).sum()
    half = int(min(16384, max(32, round(8*eff))))
    k = prof[CENTER-half:CENTER+half+1].copy(); k /= np.sqrt((k**2).sum())
    return k

def to_numpy(b):
    try: b = b.to("cpu")
    except Exception: pass
    try: return np.array(np.from_dlpack(b), copy=True)
    except Exception: return np.array(b, copy=True)

def fftconv_rows(sub, k, xp):
    _, w = sub.shape; K = k.size; n = 1
    while n < w+K-1: n *= 2
    F = xp.fft.rfft(sub, n=n, axis=1); Fk = xp.fft.rfft(k, n=n)
    full = xp.fft.irfft(F*Fk[None, :], n=n, axis=1); s = (K-1)//2
    return full[:, s:s+w]

_BH = None; _BG = None
def bank_host():
    global _BH
    if _BH is None: _BH = {w: render_kernel(w) for w in BANK_WIDTHS}
    return _BH
def bank_gpu():
    global _BG
    if _BG is None: _BG = {w: cp.asarray(render_kernel(w), dtype=cp.float32) for w in BANK_WIDTHS}
    return _BG

def _pipeline(h5_file):
    import blissdedrift as bliss
    c = bliss.cadence([[h5_file]]); c.set_device(DEVICE)
    c = bliss.flaggers.flag_filter_rolloff(c, 0.2)
    no = bliss.estimators.noise_power_estimate_options()
    no.masked_estimate = True
    no.estimator_method = bliss.estimators.noise_power_estimator.stddev
    c = bliss.estimators.estimate_noise_power(c, no)
    io = bliss.integrate_drifts_options()
    io.desmear = True
    io.low_rate_Hz_per_sec = -DRIFT_SEARCH      # <-- brackets the injected drift
    io.high_rate_Hz_per_sec = DRIFT_SEARCH
    io.resolution = DRIFT_RESOLUTION            # coarsen the search over wide ranges
    c = bliss.drift_search.integrate_drifts(c, io)
    cc = c.observations[0].scans[0].read_coarse_channel(0)
    fdp = cc.integrated_drift_plane()
    desmear = np.array([r.desmeared_bins for r in fdp.drift_rate_info()], dtype=np.float64)
    mu = float(cc.noise_estimate.noise_floor); npow = float(cc.noise_estimate.noise_power)
    try: L = int(cc.data.shape[0])
    except Exception: L = int(to_numpy(cc.data).shape[0])
    return c, cc, fdp, mu, npow, desmear, L

def analyze(h5_file, blind=False):
    """Memory-lean: never materialises a full clean-band copy.

    The +/-10.5 plane is ~2060 rows x 262144 ch (~2.16 GB on the card). The old
    formulation built TWO further full-band arrays (1.29 GB each) to get the
    standard SNR, which OOMs an 11 GB card. Instead:
      - standard: row-wise max REDUCTION (max over a row, then /sigma) -- exact,
        since sigma is constant within a row, so max((x-mu)/s) == (max(x)-mu)/s;
      - bank: convolve in DRIFT-ROW CHUNKS and reduce each chunk, since the max
        over rows is associative. Identical results, a fraction of the memory.
    """
    c, cc, fdp, mu, npow, desmear, L = _pipeline(h5_file)
    xp = cp if HAVE_CUPY else np
    sigma_h = npow/np.sqrt(L*desmear)
    if HAVE_CUPY:
        sigma = cp.asarray(sigma_h, dtype=cp.float32)
        try: plane = cp.from_dlpack(fdp.integrated_drifts)
        except Exception: plane = cp.from_dlpack(fdp.integrated_drifts.__dlpack__())
    else:
        sigma = sigma_h
        plane = to_numpy(fdp.integrated_drifts)
    nrows = plane.shape[0]

    def free():
        if HAVE_CUPY: cp.get_default_memory_pool().free_all_blocks()

    # ---- standard: chunked row-max reduction over the SEARCH WINDOW ----
    slo = max(CLEAN_LO, SIG_CENTER-SEARCH_HW); shi = min(CLEAN_HI, SIG_CENTER+SEARCH_HW)
    standard = -np.inf; std_row = -1; std_col = -1
    for r0 in range(0, nrows, ROW_CHUNK):
        r1 = min(r0+ROW_CHUNK, nrows)
        blk = plane[r0:r1, slo:shi]
        rowmax = blk.max(axis=1).astype(xp.float32)
        vals = (rowmax-mu)/sigma[r0:r1]
        i = int(vals.argmax()); v = float(vals[i])
        if v > standard:                      # also record WHERE the peak sits
            standard = v; std_row = r0 + i; std_col = slo + int(blk[i].argmax())
        del blk, rowmax, vals; free()

    # ---- bank: chunked convolution in the location-locked window ----
    best = -np.inf; best_w = 0; bank_row = -1; bank_col = -1
    bank = bank_gpu() if HAVE_CUPY else bank_host()
    if HAVE_CUPY: cp.cuda.Stream.null.synchronize()
    _t_bank0 = time.perf_counter()
    for w, k in bank.items():
        # Bank search window. By default this is kernel-sized around the KNOWN injection
        # site (a characterisation shortcut). That is ASYMMETRIC against `standard`, which
        # with --full-band scans the whole clean band: the bank avoids the blind-search
        # trials cost it would pay in deployment, which INFLATES the absolute gain.
        # BLISS_BANK_BLIND=1 widens the bank window to SEARCH_HW so both detectors pay the
        # same cost. Bank-vs-bank comparisons are unaffected either way (all banks share
        # whatever window is in force); only the absolute gain moves.
        HW = SEARCH_HW if BANK_BLIND else (k.size//2)+BANK_PAD
        lo, hi = max(CLEAN_LO, SIG_CENTER-HW), min(CLEAN_HI, SIG_CENTER+HW)
        m = -np.inf; m_row = -1; m_col = -1
        for r0 in range(0, nrows, ROW_CHUNK):
            r1 = min(r0+ROW_CHUNK, nrows)
            sub = plane[r0:r1, lo:hi].astype(xp.float32)-mu
            conv = fftconv_rows(sub, k, xp)
            rm = conv.max(axis=1)/sigma[r0:r1]
            i = int(rm.argmax()); v = float(rm[i])
            if v > m:                          # also record WHERE this template peaked
                m = v; m_row = r0 + i; m_col = lo + int(conv[i].argmax())
            del sub, conv, rm; free()
        if m > best:
            best, best_w = m, w
            bank_row, bank_col = m_row, m_col
    if HAVE_CUPY: cp.cuda.Stream.null.synchronize()
    bank_secs = time.perf_counter() - _t_bank0   # true bank-convolution wall time
    del plane; free()

    # ---- recovered (as opposed to injected) parameters, for the ML interface ----
    # Lets the downstream stage compare an oracle-metadata evaluation against one
    # using detector-recovered parameters on exactly the same injections.
    drates = np.array([r.drift_rate_Hz_per_sec for r in fdp.drift_rate_info()],
                      dtype=np.float64)
    fch1 = float(cc.fch1); foff = float(cc.foff)
    def _dr(rw):  return float(drates[rw]) if 0 <= rw < len(drates) else float("nan")
    def _fq(cl):  return (fch1 + cl*foff) if cl >= 0 else float("nan")
    rec = dict(std_rec_drift=_dr(std_row),   std_rec_freq_MHz=_fq(std_col),
               bank_rec_drift=_dr(bank_row), bank_rec_freq_MHz=_fq(bank_col),
               std_rec_chan=std_col, bank_rec_chan=bank_col,
               chan_bw_Hz=abs(foff)*1e6)
    return standard, best, best_w, bank_secs, rec

def work(a):
    w, drift, s, rep, seed = a
    fname = f"d{drift}_w{w}_s{s}_r{rep}.h5"
    h5 = os.path.join(OUT_DIR, fname)
    make_frame(w, s, drift, seed, h5)
    try: st, bk, bw, bsec, rec = analyze(h5)
    finally:
        try: os.remove(h5)
        except OSError: pass
    # injection_id uniquely names this injection (width, drift, snr, rep) so the
    # downstream stage can join oracle metadata to detector-recovered parameters.
    row = dict(injection_id=f"w{w}_d{drift}_s{s}_r{rep}", seed=seed, frame=fname,
               width=w, drift=drift, snr=s, rep=rep,        # injected (oracle) values
               standard=st, bank=bk, best_width=bw,         # recovered detector values
               bank_secs=bsec)
    row.update(rec)                                          # recovered freq/drift
    return row

def work_noise(a):
    rep, seed = a
    h5 = os.path.join(OUT_DIR, f"noise_r{rep}.h5")
    make_noise_frame(seed, h5)
    try: st, bk, bw, bsec, _rec = analyze(h5, blind=True)
    finally:
        try: os.remove(h5)
        except OSError: pass
    return dict(rep=rep, standard=st, bank=bk, best_width=bw, bank_secs=bsec)

# ---------------- logistic fit + bootstrap CI ----------------
def _nll(p, x, hit):
    a, b = p; z = a*(x-b)
    return -np.sum(hit*(-np.logaddexp(0, -z))+(1-hit)*(-np.logaddexp(0, z)))

def fit_snr50(snrs, hits):
    from scipy.optimize import minimize
    x = np.log10(np.asarray(snrs, float)); y = np.asarray(hits, float)
    if y.min() == y.max(): return np.nan, np.nan
    r = minimize(_nll, [6.0, np.median(x)], args=(x, y), method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
    a, b = r.x
    return (10**b, a) if a > 0 else (np.nan, np.nan)

def boot_ci(snrs, hits, nboot=500, seed=0):
    rng = np.random.default_rng(seed)
    s = np.asarray(snrs, float); h = np.asarray(hits, float); n = len(s)
    vals = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        v, _a = fit_snr50(s[i], h[i])
        if np.isfinite(v): vals.append(v)
    if len(vals) < 20: return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

# ---------------- driver ----------------
def run_stage(work_list, csv, fn, row_key, item_key):
    """Resumable stage. row_key: CSV row -> id. item_key: work tuple -> id."""
    done = set(); rows = []
    if os.path.exists(csv):
        prev = pd.read_csv(csv); rows = prev.to_dict('records')
        for r in rows: done.add(row_key(r))
    todo = [a for a in work_list if item_key(a) not in done]
    print(f"\n{'='*62}\n{len(todo)} frames to run ({len(done)} done)\n{'='*62}", flush=True)
    if not todo: return pd.DataFrame(rows)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        futs = {ex.submit(fn, a): a for a in todo}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result()); pd.DataFrame(rows).to_csv(csv, index=False)
            if i % 25 == 0 or i == len(todo): print(f"  [{i}/{len(todo)}]", flush=True)
    return pd.DataFrame(rows)

def measure_floor(csv, n_frames):
    wl = [(rep, 900000+rep) for rep in range(n_frames)]
    df = run_stage(wl, csv, work_noise,
                   lambda r: int(r['rep']), lambda a: int(a[0]))
    std_floor = float(np.percentile(df.standard.values, FLOOR_PCT))
    bank_floor = float(np.percentile(df.bank.values, FLOOR_PCT))
    return std_floor, bank_floor, df

# ---------------- plots ----------------
def threshold_table(df, bank_floor, std_floor):
    """Fit SNR50 per (width, drift) for BOTH detectors, with bootstrap CIs."""
    rows = []
    for d in sorted(df.drift.unique()):
        for w in sorted(df.width.unique()):
            sub = df[(df.width == w) & (df.drift == d)]
            if len(sub) == 0: continue
            snrs = np.array(sorted(sub.snr.unique()), float)
            _sf = STD_FIXED_THRESHOLD if STD_FIXED_THRESHOLD is not None else std_floor
            for det, floor in (('standard', _sf), ('bank', bank_floor)):
                hit = (sub[det].values >= floor).astype(float)
                s50, a = fit_snr50(sub.snr.values, hit)
                if not np.isfinite(s50) or s50 < snrs.min()*0.9 or s50 > snrs.max()*1.1:
                    continue
                lo, hi = boot_ci(sub.snr.values, hit, seed=int(w*100+d))
                rows.append(dict(drift=d, width=int(w), detector=det,
                                 snr50=s50, ci_lo=lo, ci_hi=hi, slope=a))
    return pd.DataFrame(rows)

def make_plots(df, thr, res_dir, bank_floor, std_floor):
    MAROON = "#7B1E2B"
    drifts = sorted(thr.drift.unique())
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(drifts)))

    for det, fname, label in (
            ('bank', 'highdrift_bank_threshold.png', 'matched-bank'),
            ('standard', 'highdrift_standard_threshold.png', 'standard BLISS')):
        fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=170)
        for d, col in zip(drifts, cmap):
            s = thr[(thr.drift == d) & (thr.detector == det)].sort_values('width')
            if len(s) < 2: continue
            yerr = np.vstack([s.snr50-s.ci_lo, s.ci_hi-s.snr50])
            yerr = np.where(np.isfinite(yerr), yerr, 0)
            ax.errorbar(s.width, s.snr50, yerr=yerr, fmt='o-', color=col, lw=2.2,
                        ms=5, mfc='white', mew=1.3, capsize=2.5,
                        label=f"drift {d:.0f} Hz/s")
        ax.set_xlabel("signal width (channels)", fontsize=12)
        ax.set_ylabel(f"{label} detection threshold  SNR$_{{50}}$   (lower = better)",
                      fontsize=11.5)
        floor = bank_floor if det == 'bank' else std_floor
        ax.set_title(f"{label.capitalize()} threshold vs width, by drift rate\n"
                     f"search range ±{DRIFT_SEARCH:.1f} Hz/s, in-run {FLOOR_PCT}th-pct "
                     f"floor = {floor:.2f}", fontsize=12, color=MAROON)
        ax.grid(True, alpha=0.2)
        ax.legend(frameon=True, framealpha=0.92, fontsize=9.5, title="drift rate")
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(res_dir, fname), bbox_inches='tight')
        plt.close(fig)

    # gain vs width, by drift (internal comparison: same run, same floor)
    fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=170)
    for d, col in zip(drifts, cmap):
        b = thr[(thr.drift == d) & (thr.detector == 'bank')].set_index('width').snr50
        s = thr[(thr.drift == d) & (thr.detector == 'standard')].set_index('width').snr50
        common = sorted(set(b.index) & set(s.index))
        if len(common) < 2: continue
        ax.plot(common, [s[w]/b[w] for w in common], 'o-', color=col, lw=2.2,
                ms=5, mfc='white', mew=1.3, label=f"drift {d:.0f} Hz/s")
    ax.axhline(1.0, color='grey', ls=':', lw=1)
    ax.set_xlabel("signal width (channels)", fontsize=12)
    ax.set_ylabel("gain  (standard SNR$_{50}$ / bank SNR$_{50}$)", fontsize=12)
    ax.set_title("Matched-filter gain vs width at high drift\n"
                 "(all curves from one run, one floor — internally comparable)",
                 fontsize=12, color=MAROON)
    ax.grid(True, alpha=0.2); ax.legend(frameon=True, fontsize=9.5, title="drift rate")
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "highdrift_gain.png"), bbox_inches='tight')
    plt.close(fig)

    # which template wins, vs drift (tests the desmear-broadening prediction)
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=170)
    piv = df.groupby(['drift', 'width']).best_width.median().reset_index()
    for w in sorted(piv.width.unique()):
        s = piv[piv.width == w].sort_values('drift')
        ax.plot(s.drift, s.best_width, 'o-', lw=1.8, ms=4, label=f"w{w}")
    ax.set_xlabel("injected drift rate (Hz/s)", fontsize=12)
    ax.set_ylabel("median winning template width", fontsize=12)
    ax.set_yscale('log')
    # NB: this median is over ALL frames, including non-detections. At low
    # detection fraction the "winning" template is a noise fluke, and wide
    # templates fluke highest -- so the zero-drift column is NOT physical.
    # Restrict to bank >= floor before drawing conclusions.
    ax.set_title("Median winning template vs drift (ALL frames -- see caveat)",
                 fontsize=12, color=MAROON)
    ax.grid(True, alpha=0.2); ax.legend(frameon=False, fontsize=8, ncol=3)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "highdrift_template.png"), bbox_inches='tight')
    plt.close(fig)
    print("plots written: highdrift_bank_threshold / _standard_threshold / _gain / _template")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--npts", type=int, default=None,
                    help="number of SNR-ladder points (default 15; drop to ~7 for a "
                         "faster turnover trend where precise thresholds aren't needed)")
    ap.add_argument("--floor-pct", type=float, default=None,
                    help="percentile of pure noise used as the false-alarm floor for BOTH "
                         "detectors (95 = 5%% FA, 99 = 1%% FA). Omit --std-threshold to get "
                         "a matched false-alarm-rate comparison.")
    ap.add_argument("--bank-blind", action="store_true",
                    help="make the BANK search the same window as `standard` (SEARCH_HW) "
                         "instead of a kernel-sized window around the known injection site. "
                         "Use with --full-band for a symmetric, deployment-realistic gain.")
    ap.add_argument("--std-threshold", type=float, default=None,
                    help="judge `standard` against this FIXED bar (e.g. 8.0) instead of its "
                         "measured floor, reproducing the run_gain_refined_fixed.py convention")
    ap.add_argument("--search-hw", type=int, default=None,
                    help="half-window (channels) for the STANDARD search. Default 12288 "
                         "(location-locked, ranking only). Use --full-band for absolute gains.")
    ap.add_argument("--full-band", action="store_true",
                    help="standard searches the FULL clean band (blind search), matching the "
                         "refined_gain_fit.csv / 5.13x study. Required for absolute gain numbers.")
    ap.add_argument("--snr-list", type=str, default=None,
                    help="comma-separated explicit SNR values, bypassing the auto ladder entirely")
    ap.add_argument("--drifts", type=str, default=None,
                    help="comma-separated drift rates to run, e.g. '0' for zero-drift only")
    ap.add_argument("--widths", type=str, default=None,
                    help="comma-separated widths to run instead of the full set, e.g. "
                         "'8,20,45,90,150,220,300' to fill only the wide widths. "
                         "Results append to the same CSV, so already-done widths are "
                         "skipped and the file ends up complete.")
    ap.add_argument("--noise-frames", type=int, default=NOISE_FRAMES)
    ap.add_argument("--poc", action="store_true",
                    help="quick proof-of-concept grid instead of the detailed run")
    ap.add_argument("--smoke", action="store_true", help="tiny grid, separate outputs")
    ap.add_argument("--turnover", action="store_true",
                    help="wide drift sweep (0-150 Hz/s) to locate the bank turnover; "
                         "uses coarse drift resolution to stay GPU-safe")
    ap.add_argument("--turnover-far", action="store_true",
                    help="extended drift sweep (0-250 Hz/s) to chase the WIDE-signal "
                         "turnover, which lies beyond 150 Hz/s; separate CSV")
    ap.add_argument("--drift-resolution", type=int, default=None,
                    help="coarsen the drift search by this factor (default 1, or 16 "
                         "in --turnover mode); keeps wide sweeps within GPU memory")
    ap.add_argument("--bank-widths", type=str, default=None,
                    help="comma-separated template bank to use, e.g. '1,10,100'. Default "
                         "is the standard seven-template bank. For the bank-efficiency "
                         "test (report item ii): run several banks and compare detection "
                         "gain, width-tag accuracy, and the recorded bank_secs timing.")
    ap.add_argument("--bank-tag", type=str, default=None,
                    help="suffix for output CSVs when testing a bank, e.g. 'sparse' -> "
                         "highdrift_bank_sparse.csv, so bank runs don't overwrite each other")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

    # Standard's detection bar: fixed value (old-study convention) or measured floor.
    global STD_FIXED_THRESHOLD
    if args.std_threshold is not None:
        STD_FIXED_THRESHOLD = float(args.std_threshold)
        os.environ["BLISS_STD_FIXED_THRESHOLD"] = str(STD_FIXED_THRESHOLD)
        print(f"# standard judged against FIXED bar {STD_FIXED_THRESHOLD} "
              f"(old-study convention), bank against its measured floor")

    global FLOOR_PCT
    if args.floor_pct is not None:
        FLOOR_PCT = float(args.floor_pct)
        os.environ["BLISS_FLOOR_PCT"] = str(FLOOR_PCT)
    print(f"# false-alarm floor: {FLOOR_PCT}th pct of pure noise, applied to "
          + ("BOTH detectors (MATCHED false-alarm rate)" if args.std_threshold is None
             else f"the bank; standard held to a FIXED bar of {args.std_threshold} (UNMATCHED)"))

    global BANK_BLIND
    if args.bank_blind:
        BANK_BLIND = True
        os.environ["BLISS_BANK_BLIND"] = "1"
        print("# BANK is searching the SAME window as standard (symmetric blind search)")

    # Standard-search window: set via ENV so spawned workers inherit it.
    global SEARCH_HW
    if args.full_band or args.search_hw is not None:
        SEARCH_HW = (CENTER - CLEAN_LO) if args.full_band else int(args.search_hw)
        os.environ["BLISS_SEARCH_HW"] = str(SEARCH_HW)
    _cov = min(CLEAN_HI, SIG_CENTER+SEARCH_HW) - max(CLEAN_LO, SIG_CENTER-SEARCH_HW)
    _pct = 100.0*_cov/(CLEAN_HI-CLEAN_LO)
    print(f"# standard search window: ±{SEARCH_HW} ch  ->  {_cov} of {CLEAN_HI-CLEAN_LO} "
          f"clean channels ({_pct:.1f}%)"
          + ("  [FULL BAND: absolute gains comparable to the 5.13x study]" if _pct > 99.5
             else "  [WINDOWED: bank-vs-bank ranking only, NOT absolute gain]"))

    # Bank widths: set via ENV so spawned workers inherit the same bank.
    global BANK_WIDTHS
    if args.bank_widths:
        BANK_WIDTHS = [int(x) for x in args.bank_widths.split(",") if x.strip()]
        os.environ["BLISS_BANK_WIDTHS"] = ",".join(str(w) for w in BANK_WIDTHS)
        print(f"# bank-efficiency test: using bank {BANK_WIDTHS}")

    # Choose drift resolution: explicit flag wins; else 16 for turnover, 1 otherwise.
    # Set via ENV so spawned worker processes (which re-import this module) inherit it.
    global DRIFT_RESOLUTION, DRIFT_SEARCH
    if args.drift_resolution is not None:
        DRIFT_RESOLUTION = args.drift_resolution
    elif args.turnover or args.turnover_far:
        DRIFT_RESOLUTION = 16
    os.environ["BLISS_DRIFT_RESOLUTION"] = str(DRIFT_RESOLUTION)
    if args.npts is not None:
        os.environ["BLISS_NPTS"] = str(args.npts)
        globals()["NPTS"] = args.npts

    tag = ("highdrift_turnover_far" if args.turnover_far else
           "highdrift_turnover" if args.turnover else
           "highdrift_smoke" if args.smoke else
           "highdrift_poc" if args.poc else "highdrift")
    if args.bank_tag:
        tag = f"{tag}_bank_{args.bank_tag}"
    csv = os.path.join(RES_DIR, f"{tag}.csv")
    ncsv = os.path.join(RES_DIR, f"{tag}_noise.csv")
    tcsv = os.path.join(RES_DIR, f"{tag}_thresholds.csv")

    if args.turnover_far:
        widths, drifts, reps, nframes = WIDTHS, TURNOVER_DRIFTS_FAR, args.reps, args.noise_frames
        DRIFT_SEARCH = max(TURNOVER_DRIFTS_FAR) + DRIFT_MARGIN   # -> +/-250.5 Hz/s
        os.environ["BLISS_DRIFT_SEARCH"] = str(DRIFT_SEARCH)
    elif args.turnover:
        widths, drifts, reps, nframes = WIDTHS, TURNOVER_DRIFTS, args.reps, args.noise_frames
        # the search must bracket the largest injected drift
        DRIFT_SEARCH = max(TURNOVER_DRIFTS) + DRIFT_MARGIN     # -> +/-150.5 Hz/s
        os.environ["BLISS_DRIFT_SEARCH"] = str(DRIFT_SEARCH)   # propagate to workers
    elif args.smoke:
        widths, drifts, reps, nframes = [8, 300], [0.0, 10.0], 2, 4
    elif args.poc:
        widths, drifts, reps, nframes = POC_WIDTHS, POC_DRIFTS, 8, 20
    else:                                   # DETAILED (default)
        widths, drifts, reps, nframes = WIDTHS, DRIFTS, args.reps, args.noise_frames

    # optional widths override (e.g. to fill only the wide widths a prior run missed)
    if args.widths:
        widths = [int(x) for x in args.widths.split(",") if x.strip()]
        print(f"# widths override: running only {widths}")

    if args.drifts:
        drifts = [float(x) for x in args.drifts.split(",") if x.strip()]
        print(f"# drifts override: running only {drifts}")

    if args.plot_only:
        if not (os.path.exists(csv) and os.path.exists(ncsv)):
            sys.exit(f"need {csv} and {ncsv}")
        nd = pd.read_csv(ncsv)
        sf = float(np.percentile(nd.standard.values, FLOOR_PCT))
        bf = float(np.percentile(nd.bank.values, FLOOR_PCT))
        d = pd.read_csv(csv); t = threshold_table(d, bf, sf)
        t.to_csv(tcsv, index=False); make_plots(d, t, RES_DIR, bf, sf); return

    print("="*62)
    print(f"HIGH-DRIFT RUN   GPU: {'CuPy ON' if HAVE_CUPY else 'CPU fallback'}  workers={N_WORKERS}")
    print(f"injected drifts : {drifts} Hz/s")
    print(f"search range    : ±{DRIFT_SEARCH:.1f} Hz/s  (must bracket max injected)")
    print(f"widths          : {widths}")
    _covb = min(CLEAN_HI, SIG_CENTER+SEARCH_HW) - max(CLEAN_LO, SIG_CENTER-SEARCH_HW)
    print(f"search window   : ±{SEARCH_HW} ch  ({100.0*_covb/(CLEAN_HI-CLEAN_LO):.1f}% of the "
          f"clean band)" + ("  [FULL BAND — blind search, absolute-gain comparable]"
                            if _covb >= (CLEAN_HI-CLEAN_LO) else
                            "  [windowed characterisation run — ranking only]"))
    print(f"standard bar    : " + (f"FIXED {STD_FIXED_THRESHOLD}" if STD_FIXED_THRESHOLD is not None
                                   else "measured false-alarm floor"))
    print(f"row chunk       : {ROW_CHUNK}")
    print(f"scope           : {'SMOKE' if args.smoke else ('POC' if args.poc else 'DETAILED')}")
    print(f"reps            : {reps}   noise frames: {nframes}")
    print("="*62, flush=True)

    # ---- stage 0: this run's own false-alarm floor ----
    print("\nSTAGE 0 — measuring the false-alarm floor for THIS search range", flush=True)
    std_floor, bank_floor, ndf = measure_floor(ncsv, nframes)
    print(f"  standard {FLOOR_PCT}th pct = {std_floor:.2f}")
    print(f"  bank     {FLOOR_PCT}th pct = {bank_floor:.2f}   (max {ndf.bank.max():.2f})")
    print(f"  -> quote the percentile, not the max (max grows with frame count)", flush=True)

    SNR_OVERRIDE = None
    if args.snr_list:
        SNR_OVERRIDE = [int(x) for x in args.snr_list.split(",") if x.strip()]
        print(f"# SNR override: using explicit list {SNR_OVERRIDE} for every (width, drift) cell")

    # ---- stage 1: the width x drift x SNR grid ----
    print("\nSTAGE 1 — width x drift x SNR grid", flush=True)
    wl = []; idx = 0
    for w in widths:
        for d in drifts:
            for s in (SNR_OVERRIDE if SNR_OVERRIDE is not None else ladder(w, d)):
                for rep in range(reps):
                    idx += 1; wl.append((w, d, s, rep, 700000+idx))
    print(f"  cells: {len(wl)//reps}   frames: {len(wl)}", flush=True)
    df = run_stage(wl, csv, work,
                   lambda r: (int(r['width']), float(r['drift']), int(r['snr']), int(r['rep'])),
                   lambda a: (int(a[0]), float(a[1]), int(a[2]), int(a[3])))

    thr = threshold_table(df, bank_floor, std_floor)
    thr.to_csv(tcsv, index=False)
    make_plots(df, thr, RES_DIR, bank_floor, std_floor)

    print("\n" + "="*62)
    print("HIGH-DRIFT RUN COMPLETE")
    print(f"  floor (this range, {FLOOR_PCT}th pct): standard {std_floor:.2f}, bank {bank_floor:.2f}")
    print(f"  {tcsv}")
    print("  NOTE: thresholds here share THIS run's floor. They are internally")
    print("  comparable (incl. against the in-run drift-0 anchor) but NOT directly")
    print("  comparable with the ±2.5 or ±5 studies, which carry different floors.")
    print("="*62)

if __name__ == "__main__":
    main()
