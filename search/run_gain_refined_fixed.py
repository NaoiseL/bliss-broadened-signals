#!/usr/bin/env python3
"""
run_gain_refined_fixed.py  (corrected search location)
-------------------------------------------------------
FIX vs run_gain_refined.py: the bank was searched in a window around c0 =
STANDARD's brightest pixel. For a faint wide signal that pixel is a noise spike
elsewhere in the band, so the bank searched the wrong place -- the windowing bug
behind the spurious ~2.4x plateau. Here the bank is searched in a window around
the KNOWN injected centre (location-locked), still judged against the global
false-alarm floor. This is fairer than a full-band global max, which is
location-blind and lets noise flukes count as detections. Logistic fit, joint
bootstrap, tight ladders: all unchanged.
Tighten the matched-filter gain measurement so the per-width numbers are
defensible and carry real error bars.

WHY THIS EXISTS
  The overnight gain table interpolated SNR50 linearly between rungs of a very
  coarse SNR ladder (5 points per width, rungs 35-75% wide). Two problems:
    1. Precision is limited by the LADDER SPACING, not the repeat count -- adding
       reps sharpens points that are in the wrong places.
    2. Linear interpolation of a sigmoid is biased, not merely imprecise.
  Consequence: the width-200 gain point estimate (2.91) is consistent with
  anything from ~1.7x to ~4.8x on ladder granularity alone, and the apparent
  non-monotonic wobble (2.28 -> 2.63 -> 2.36 -> 2.91) is almost certainly
  ladder noise, not physics.

WHAT THIS DOES DIFFERENTLY
  1. TIGHT, PER-DETECTOR LADDERS. Seeded from the completed run's thresholds,
     each detector gets 9 log-spaced SNRs spanning +-35% around its OWN known
     SNR50. Standard and bank thresholds differ by ~3x, so a shared ladder wastes
     most points on the wrong region for one of them. Both detectors are scored on
     the SAME frame, so the union ladder costs nothing extra.
     Rung width collapses from ~40-75% to ~9%.
  2. LOGISTIC (PSYCHOMETRIC) FIT, not interpolation. Detection fraction vs
     log10(SNR) is fitted by maximum likelihood on the binomial per-frame
     outcomes, using ALL points rather than the two straddling 0.5.
  3. BOOTSTRAP CONFIDENCE INTERVALS. Resample per-frame hit/miss outcomes,
     refit, take 16th/84th percentiles of SNR50 (i.e. ~1 sigma). Propagate to the
     gain ratio by resampling both detectors jointly (they share frames, so this
     preserves their correlation and does NOT overstate the gain's uncertainty).
  4. FEWER REPS, BETTER ANSWER. 30 reps x 89 cells ~ 2670 frames -- comparable
     to the previous run, far more informative.

THE SCIENTIFIC PRIZE
  With error bars you can finally distinguish two DIFFERENT claims that the
  current data cannot separate:
      (a) the gain RISES with width, versus
      (b) the gain is FLAT at ~2.5x beyond width 30.
  That is the result worth having -- not tighter decimals.

METHOD IS OTHERWISE UNCHANGED (so results stay comparable):
  one signal per frame, equal total power, chi^2 noise, clean band, zero drift,
  same bank [1,3,8,20,50,120,300], same BLISS pipeline, same false-alarm floor
  convention (bank judged vs 95th pct of pure-noise bank max; standard vs 8.0).

IMPORTANT -- THE FLOOR
  The bank's detection bar MUST come from pure-noise frames. This script reuses
  the floor already measured in results/overnight_noise.csv (95th percentile of
  bank_noise_max). It will refuse to run if that file is missing rather than
  silently invent a bar. Point --noise-csv elsewhere if needed.

LAUNCH (inside tmux; detach with Ctrl-b d, NEVER `exit`):
    tmux new -s refined bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python run_gain_refined.py 2>&1 | tee -a ~/bliss-project/results/refined_log.txt

Outputs (results/):
    refined_gain.csv          per-frame standard & bank SNR (resumable)
    refined_gain_fit.csv      per-width SNR50 + CI + gain + CI, both detectors
    refined_gain_curve.png    gain vs width WITH ERROR BARS (the deliverable)
    refined_scurves.png       fitted psychometric curves, both detectors
"""
import argparse, os, sys
import numpy as np, pandas as pd
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from astropy import units as u
import setigen as stg
import h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cupy as cp
    HAVE_CUPY = True
except Exception:
    cp = None; HAVE_CUPY = False

# ---------------- config ----------------
N_WORKERS = int(os.environ.get("BLISS_WORKERS", "3"))
DEVICE    = "cuda:0"
ROOT      = os.path.expanduser("~/bliss-project")
OUT_DIR   = os.path.join(ROOT, "data", "refined")
RES_DIR   = os.path.join(ROOT, "results")

FCHANS, TCHANS = 262144, 16
DF = 2.7939677*u.Hz; DT = 18.253611*u.s; FCH1 = 1500*u.MHz
NOISE_MEAN = 10.0; SNR_THRESHOLD = 8.0
CENTER = FCHANS//2; ROLLOFF = 0.20; FLAG = round(FCHANS*ROLLOFF)
CLEAN_LO, CLEAN_HI = FLAG, FCHANS-FLAG
SIG_CENTER = CENTER   # injected at centre; freq reflection maps centre->centre
BANK_PAD   = 2048     # window half-pad beyond kernel reach, around the TRUE signal
BANK_WIDTHS = [1,3,8,20,50,120,300]

# thresholds measured by the completed GPU run -> seeds for the tight ladders
KNOWN_SNR50 = {  # width: (standard@8 seed, bank seed) -- from gainfix (global-max) run
    10:(62.8, 38.8), 20:(98.6, 43.1), 30:(117.7, 48.4), 50:(156.2, 43.8),
    100:(216.7, 53.1), 200:(322.9, 61.2), 300:(415.5, 73.0),
}
STD_SPAN = 0.35            # standard ladder: +-35% around its seed
BANK_LO, BANK_HI = 0.6, 1.7   # bank ladder wider: location-lock pushes bank SNR50 up
NPTS   = 9
REPS   = 30
N_BOOT = 2000

def _rung(centre, lo, hi, n=NPTS):
    return set(int(round(x)) for x in np.geomspace(centre*lo, centre*hi, n))

def cells_for(width):
    s, b = KNOWN_SNR50[width]
    return sorted(_rung(s, 1-STD_SPAN, 1+STD_SPAN) | _rung(b, BANK_LO, BANK_HI))

# ============ generation / kernel / pipeline (verbatim from validated code) ============
_AREA = {}
def profile_area(width_hz):
    k = round(width_hz,6)
    if k in _AREA: return _AREA[k]
    tf = stg.Frame(fchans=8192,tchans=1,df=DF,dt=DT,fch1=FCH1)
    tf.add_noise(x_mean=0.0,noise_type='chi2')
    f0 = tf.get_frequency(index=4096)
    tf.add_signal(stg.constant_path(f_start=f0,drift_rate=0*u.Hz/u.s),
                  stg.constant_t_profile(level=1.0),
                  stg.lorentzian_f_profile(width=width_hz*u.Hz),
                  stg.constant_bp_profile(level=1),doppler_smearing=False)
    a = np.asarray(tf.get_data(),dtype=np.float64)[0].sum(); _AREA[k]=a; return a

def save_h5(frame,path):
    data = np.asarray(frame.get_data(),dtype=np.float32)[:,np.newaxis,:]
    with h5py.File(path,'w') as h5:
        h5.attrs['CLASS']='FILTERBANK'; h5.attrs['VERSION']='1.0'
        d=h5.create_dataset('data',data=data)
        h5.create_dataset('mask',data=np.zeros_like(data,dtype=np.uint8))
        d.attrs['DIMENSION_LABELS']=np.array(['time','feed_id','frequency'],dtype=object)
        for k,v in [('az_start',0.0),('za_start',0.0),('fch1',float(frame.fch1/1e6)),
                    ('foff',float(frame.df/1e6)),('src_dej',0.0),('src_raj',0.0),
                    ('tsamp',float(frame.dt)),('tstart',58832.0)]: d.attrs[k]=np.float64(v)
        for k,v in [('data_type',1),('machine_id',20),('nbits',32),
                    ('nchans',frame.fchans),('nifs',1),('telescope_id',6)]: d.attrs[k]=np.int64(v)
        d.attrs['source_name']='SYNTHETIC'

def make_frame(width,snr,seed,path):
    np.random.seed(seed)
    frame = stg.Frame(fchans=FCHANS,tchans=TCHANS,df=DF,dt=DT,fch1=FCH1)
    frame.add_noise(x_mean=NOISE_MEAN,noise_type='chi2')
    f0 = frame.get_frequency(index=CENTER)
    wh = width*DF.value
    level = frame.get_intensity(snr=snr)*(profile_area(1*DF.value)/profile_area(wh))
    frame.add_signal(stg.constant_path(f_start=f0,drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=level),
                     stg.lorentzian_f_profile(width=wh*u.Hz),
                     stg.constant_bp_profile(level=1),doppler_smearing=True)
    save_h5(frame,path)

def render_kernel(width):
    frame = stg.Frame(fchans=FCHANS,tchans=1,df=DF,dt=DT,fch1=FCH1)
    frame.add_noise(x_mean=0.0,noise_type='chi2')
    f0 = frame.get_frequency(index=CENTER)
    frame.add_signal(stg.constant_path(f_start=f0,drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=1.0),
                     stg.lorentzian_f_profile(width=width*DF.value*u.Hz),
                     stg.constant_bp_profile(level=1),doppler_smearing=False)
    prof = np.asarray(frame.get_data(),dtype=np.float64)[0]
    prof = prof-np.median(prof); prof[prof<0]=0
    eff = 1.0/((prof/prof.sum())**2).sum()
    half = int(min(16384,max(32,round(8*eff))))
    k = prof[CENTER-half:CENTER+half+1].copy(); k/=np.sqrt((k**2).sum()); return k

def to_numpy(b):
    try: b = b.to("cpu")
    except Exception: pass
    try: return np.array(np.from_dlpack(b),copy=True)
    except Exception: return np.array(b,copy=True)

def fftconv_rows(sub,k):
    _,w=sub.shape; K=k.size; n=1
    while n<w+K-1: n*=2
    F=np.fft.rfft(sub,n=n,axis=1); Fk=np.fft.rfft(k,n=n)
    full=np.fft.irfft(F*Fk[None,:],n=n,axis=1); s=(K-1)//2
    return full[:,s:s+w]

def gpu_fftconv_rows(sub,k):
    _,w=sub.shape; K=k.size; n=1
    while n<w+K-1: n*=2
    F=cp.fft.rfft(sub,n=n,axis=1); Fk=cp.fft.rfft(k,n=n)
    full=cp.fft.irfft(F*Fk[None,:],n=n,axis=1); s=(K-1)//2
    return full[:,s:s+w]

_BANK_H=None; _BANK_G=None
def bank_host():
    global _BANK_H
    if _BANK_H is None: _BANK_H={w:render_kernel(w) for w in BANK_WIDTHS}
    return _BANK_H
def bank_gpu():
    global _BANK_G
    if _BANK_G is None: _BANK_G={w:cp.asarray(render_kernel(w),dtype=cp.float32) for w in BANK_WIDTHS}
    return _BANK_G

def _pipeline(h5_file):
    import blissdedrift as bliss
    c = bliss.cadence([[h5_file]]); c.set_device(DEVICE)
    c = bliss.flaggers.flag_filter_rolloff(c,0.2)
    no = bliss.estimators.noise_power_estimate_options()
    no.masked_estimate=True; no.estimator_method=bliss.estimators.noise_power_estimator.stddev
    c = bliss.estimators.estimate_noise_power(c,no)
    io = bliss.integrate_drifts_options()
    io.desmear=True; io.low_rate_Hz_per_sec=-2.5; io.high_rate_Hz_per_sec=2.5
    c = bliss.drift_search.integrate_drifts(c,io)
    cc = c.observations[0].scans[0].read_coarse_channel(0)
    fdp = cc.integrated_drift_plane()
    desmear = np.array([r.desmeared_bins for r in fdp.drift_rate_info()],dtype=np.float64)
    mu=float(cc.noise_estimate.noise_floor); npow=float(cc.noise_estimate.noise_power)
    try: L=int(cc.data.shape[0])
    except Exception: L=int(to_numpy(cc.data).shape[0])
    return c, cc, fdp, mu, npow, desmear, L

def analyze(h5_file):
    """Score BOTH detectors on the same frame -> preserves their correlation,
    which the joint bootstrap later relies on."""
    c, cc, fdp, mu, npow, desmear, L = _pipeline(h5_file)
    if HAVE_CUPY:
        sigma = cp.asarray(npow/np.sqrt(L*desmear), dtype=cp.float32)
        try:   plane = cp.from_dlpack(fdp.integrated_drifts)
        except Exception: plane = cp.from_dlpack(fdp.integrated_drifts.__dlpack__())
        cb = plane[:, CLEAN_LO:CLEAN_HI].astype(cp.float32) - mu
        snr = cb/sigma[:,None]
        idx = int(cp.argmax(snr)); ncols = cb.shape[1]
        r0, c0cb = idx//ncols, idx%ncols
        standard = float(snr[r0,c0cb])
        del cb, snr
        best=-np.inf
        for k in bank_gpu().values():
            HW=(k.size//2)+BANK_PAD
            lo,hi=max(CLEAN_LO,SIG_CENTER-HW),min(CLEAN_HI,SIG_CENTER+HW)
            sub=plane[:,lo:hi].astype(cp.float32)-mu
            m=float((gpu_fftconv_rows(sub,k)/sigma[:,None]).max())
            if m>best: best=m
        del plane; cp.get_default_memory_pool().free_all_blocks()
        bank=best
    else:
        plane = to_numpy(fdp.integrated_drifts)
        sigma = npow/np.sqrt(L*desmear)
        cb = plane[:,CLEAN_LO:CLEAN_HI].astype(np.float64)-mu
        snr = cb/sigma[:,None]; flat=int(np.argmax(snr))
        r0,c0cb = np.unravel_index(flat,snr.shape)
        standard=float(snr[r0,c0cb]); del cb,snr
        best=-np.inf
        for k in bank_host().values():
            HW=(k.size//2)+BANK_PAD
            lo,hi=max(CLEAN_LO,SIG_CENTER-HW),min(CLEAN_HI,SIG_CENTER+HW)
            sub=plane[:,lo:hi].astype(np.float64)-mu
            best=max(best,float((fftconv_rows(sub,k)/sigma[:,None]).max()))
        bank=best
    return standard, bank

def work(args):
    w,s,rep,seed = args
    h5=os.path.join(OUT_DIR,f"r_w{w}_s{s}_r{rep}.h5")
    make_frame(w,s,seed,h5)
    standard, bank = analyze(h5)
    try: os.remove(h5)
    except OSError: pass
    return dict(width=w,snr=s,rep=rep,standard=standard,bank=bank)

# ================= psychometric fit + bootstrap =================
def _nll(params, x, hit):
    """Negative log-likelihood of a logistic in log10(SNR).
    Guess rate fixed at 0 (a detector cannot fire below any signal by design;
    the false-alarm rate is handled separately by the floor)."""
    a, b = params                       # p = sigmoid(a*(x-b)); b = log10(SNR50)
    z = a*(x-b)
    # stable log-sigmoid
    logp  = -np.logaddexp(0, -z)
    log1p = -np.logaddexp(0,  z)
    return -np.sum(hit*logp + (1-hit)*log1p)

def fit_snr50(snrs, hits):
    """MLE logistic fit. snrs: per-frame SNR level; hits: 0/1 outcomes."""
    from scipy.optimize import minimize
    x = np.log10(np.asarray(snrs,dtype=float))
    y = np.asarray(hits,dtype=float)
    if y.min()==y.max():                    # degenerate: all hit or all miss
        return np.nan, np.nan
    b0 = np.median(x)                       # SNR50 guess
    a0 = 6.0                                # slope guess (per decade)
    r = minimize(_nll, [a0,b0], args=(x,y), method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
    a,b = r.x
    if a <= 0: return np.nan, np.nan         # non-monotonic fit -> reject
    return 10**b, a

def bootstrap_gain(sub, floor, n_boot=N_BOOT, seed=0):
    """Joint bootstrap: resample FRAMES (rows), so standard & bank are resampled
    together. This preserves their correlation -- they share the same noise draw --
    and avoids inflating the uncertainty on their RATIO."""
    rng = np.random.default_rng(seed)
    snrs = sub.snr.values
    std_hit  = (sub.standard.values >= SNR_THRESHOLD).astype(float)
    bank_hit = (sub.bank.values     >= floor       ).astype(float)
    n = len(sub)
    s50s, b50s, gains = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        s50,_ = fit_snr50(snrs[i], std_hit[i])
        b50,_ = fit_snr50(snrs[i], bank_hit[i])
        if np.isfinite(s50) and np.isfinite(b50) and b50>0:
            s50s.append(s50); b50s.append(b50); gains.append(s50/b50)
    q = lambda v: (np.nanpercentile(v,16), np.nanpercentile(v,84)) if len(v) else (np.nan,np.nan)
    return q(s50s), q(b50s), q(gains), len(gains)

# ================= stage driver =================
def run_stage(work_list, csv_path):
    done=set(); rows=[]
    if os.path.exists(csv_path):
        prev=pd.read_csv(csv_path); rows=prev.to_dict('records')
        for r in rows: done.add((int(r['width']),int(r['snr']),int(r['rep'])))
    todo=[a for a in work_list if (a[0],a[1],a[2]) not in done]
    print(f"\n{'='*62}\nREFINED GAIN -- {len(todo)} frames to run ({len(done)} done)\n{'='*62}",flush=True)
    if not todo:
        print("  already complete, skipping to fit.",flush=True)
        return pd.DataFrame(rows)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        futs={ex.submit(work,a):a for a in todo}
        for i,fut in enumerate(as_completed(futs),1):
            rows.append(fut.result())
            pd.DataFrame(rows).to_csv(csv_path,index=False)
            if i%25==0 or i==len(todo):
                print(f"  [{i}/{len(todo)}]",flush=True)
    return pd.DataFrame(rows)

# ================= main =================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise-csv", default=os.path.join(RES_DIR,"overnight_noise.csv"),
                    help="pure-noise frames from the overnight run (for the bank floor)")
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

    # --- the bank floor MUST come from measured pure noise; never invent it ---
    if not os.path.exists(args.noise_csv):
        sys.exit(f"Missing {args.noise_csv}.\nThe bank's detection bar must come from "
                 "pure-noise frames. Re-run the overnight noise stage, or pass --noise-csv.")
    ndf = pd.read_csv(args.noise_csv)
    def _floor(kind):
        for col in (f"{kind}_noise_max", f"{kind}_noise"):
            if col in ndf.columns: return float(np.percentile(ndf[col].values, 95))
        sys.exit(f"no {kind} noise column in {args.noise_csv} (cols: {list(ndf.columns)})")
    BANK_FLOOR = _floor("bank"); STD_FLOOR = _floor("standard")

    print("="*62)
    print(f"GPU convolution: {'CuPy (ON)' if HAVE_CUPY else 'CPU fallback'}   workers={N_WORKERS}")
    print(f"bank floor (95th pct) = {BANK_FLOOR:.2f}   standard floor = {STD_FLOOR:.2f}")
    print(f"standard detection bar = {SNR_THRESHOLD}   bank detection bar = {BANK_FLOOR:.2f}")
    print("="*62, flush=True)

    # --- build the tight, per-detector-union ladders ---
    work_list=[]; idx=0
    for w in sorted(KNOWN_SNR50):
        for s in cells_for(w):
            for rep in range(args.reps):
                idx+=1; work_list.append((w,s,rep,500000+idx))
    print(f"cells: {len(work_list)//args.reps}   reps: {args.reps}   frames: {len(work_list)}",flush=True)

    df = run_stage(work_list, os.path.join(RES_DIR,"refined_gain.csv"))

    # --- fit + bootstrap per width ---
    rows=[]
    for w in sorted(KNOWN_SNR50):
        sub = df[df.width==w]
        std_hit  = (sub.standard.values >= SNR_THRESHOLD).astype(float)
        bank_hit = (sub.bank.values     >= BANK_FLOOR   ).astype(float)
        s50,_ = fit_snr50(sub.snr.values, std_hit)
        b50,_ = fit_snr50(sub.snr.values, bank_hit)
        (s_lo,s_hi),(b_lo,b_hi),(g_lo,g_hi),nb = bootstrap_gain(sub, BANK_FLOOR, seed=w)
        gain = s50/b50 if (np.isfinite(s50) and np.isfinite(b50) and b50>0) else np.nan
        rows.append(dict(width=w, std_snr50=s50, std_lo=s_lo, std_hi=s_hi,
                         bank_snr50=b50, bank_lo=b_lo, bank_hi=b_hi,
                         gain=gain, gain_lo=g_lo, gain_hi=g_hi, n_boot_ok=nb))
        print(f"  w={w:>3}  std={s50:7.1f} [{s_lo:.1f},{s_hi:.1f}]   "
              f"bank={b50:6.1f} [{b_lo:.1f},{b_hi:.1f}]   "
              f"gain={gain:.2f} [{g_lo:.2f},{g_hi:.2f}]",flush=True)

    fit = pd.DataFrame(rows)
    fit.to_csv(os.path.join(RES_DIR,"refined_gain_fit.csv"), index=False)

    # --- deliverable: gain vs width WITH ERROR BARS (linear axes) ---
    MAROON="#7B1E2B"; GOLD="#C9A24B"; MUTE="#6B5D5D"
    ok = fit[np.isfinite(fit.gain)]
    fig,ax=plt.subplots(figsize=(7.2,4.6),dpi=160)
    yerr=np.vstack([ok.gain-ok.gain_lo, ok.gain_hi-ok.gain])
    ax.errorbar(ok.width, ok.gain, yerr=yerr, fmt='o-', color=MAROON, lw=2, ms=7,
                capsize=4, ecolor=MAROON, elinewidth=1.4, label="matched-bank gain")
    ax.axhline(1.0, color=MUTE, ls=':', lw=1.2)
    ax.text(ok.width.max()*0.98, 1.03, "no gain", ha='right', fontsize=9, color=MUTE)
    # flat-vs-rising test: weighted mean of gain for width>=30
    hi = ok[ok.width>=30]
    if len(hi)>1:
        wmean = hi.gain.mean()
        ax.axhline(wmean, color=GOLD, ls='--', lw=1.6, label=f"mean (w$\\geq$30) = {wmean:.2f}$\\times$")
    ax.set_xlabel("signal width (channels)", fontsize=11)
    ax.set_ylabel("gain  =  standard SNR$_{50}$ / bank SNR$_{50}$", fontsize=11)
    ax.set_title("Matched-filter gain with bootstrap 1$\\sigma$ error bars", fontsize=12, color=MAROON)
    ax.set_ylim(0, max(4.0, float(ok.gain_hi.max())*1.1))
    ax.grid(True, alpha=0.2); ax.legend(frameon=False, fontsize=9.5)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR,"refined_gain_curve.png"),bbox_inches='tight')
    plt.close(fig)

    # --- fitted psychometric curves, both detectors ---
    fig,axes=plt.subplots(1,len(KNOWN_SNR50),figsize=(3.0*len(KNOWN_SNR50),3.2),dpi=150,sharey=True)
    for ax,w in zip(np.atleast_1d(axes), sorted(KNOWN_SNR50)):
        sub=df[df.width==w]
        g=sub.groupby('snr').agg(std=('standard',lambda v:(v>=SNR_THRESHOLD).mean()),
                                 bnk=('bank',    lambda v:(v>=BANK_FLOOR   ).mean())).reset_index()
        ax.plot(g.snr,g['std'],'o',color=MAROON,ms=4,label='standard')
        ax.plot(g.snr,g['bnk'],'s',color=GOLD,ms=4,label='bank')
        xs=np.geomspace(g.snr.min(),g.snr.max(),200)
        for col,c in (('std',MAROON),('bnk',GOLD)):
            hit = (sub.standard.values>=SNR_THRESHOLD) if col=='std' else (sub.bank.values>=BANK_FLOOR)
            s50,a = fit_snr50(sub.snr.values, hit.astype(float))
            if np.isfinite(s50):
                ax.plot(xs, 1/(1+np.exp(-a*(np.log10(xs)-np.log10(s50)))), '-', color=c, lw=1.5)
        ax.axhline(0.5,color=MUTE,ls=':',lw=1); ax.set_xscale('log')
        ax.set_title(f"width {w}",fontsize=10); ax.set_xlabel("injected SNR",fontsize=9)
        ax.grid(True,alpha=0.2)
    np.atleast_1d(axes)[0].set_ylabel("detection fraction",fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=8,frameon=False)
    fig.suptitle("Fitted psychometric curves (points = measured, lines = logistic MLE)",fontsize=11,color=MAROON)
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR,"refined_scurves.png"),bbox_inches='tight')
    plt.close(fig)

    print("\n"+"="*62)
    print("REFINED GAIN COMPLETE")
    print(fit[['width','std_snr50','bank_snr50','gain','gain_lo','gain_hi']].to_string(index=False))
    hi = fit[(fit.width>=30) & np.isfinite(fit.gain)]
    if len(hi)>1:
        overlap = hi.gain_lo.max() <= hi.gain_hi.min()
        print(f"\n  mean gain (w>=30) = {hi.gain.mean():.2f}x")
        print("  CIs for w>=30 all overlap -> data consistent with a FLAT gain."
              if overlap else
              "  CIs for w>=30 do NOT all overlap -> evidence the gain VARIES with width.")
        print("  (That is the claim the error bars now let you make either way.)")
    print("="*62)
    print("Saved: refined_gain.csv, refined_gain_fit.csv,")
    print("       refined_gain_curve.png, refined_scurves.png")

if __name__ == "__main__":
    main()
