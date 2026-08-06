#!/usr/bin/env python3
"""
run_drift_gain.py
-----------------
Does the matched-filter gain survive non-zero drift?

Everything measured so far is zero-drift. Real signals drift, and drift interacts with
broadening: within-sample Doppler smear widens the signal in the plane, growing with
drift rate (~6.5 channels per Hz/s per sample). So the effective width the bank sees is
not the injected width once the signal is drifting -- and whether the ~2.4x plateau
holds is an empirical question, not something to reason out.

WHAT THIS MEASURES
  A focused 2D slice: gain vs (width, drift). For each width and each drift rate it fits
  SNR50 for both detectors and bootstraps the gain's error bar -- the SAME method as
  run_gain_refined.py (tight per-detector ladders, logistic MLE, joint bootstrap).
  drift = 0 is included as a CONTROL: it must reproduce the zero-drift refined result
  (1.42 / 2.39 / 2.45 at widths 10/50/200). If it does, the drift plumbing is trustworthy.

WHY THE DETECTION CODE NEEDS NO CHANGE
  The standard search already takes the plane peak over ALL drift rows -- that IS the
  drift search. The bank already convolves every drift row in the frequency window and
  takes the max, so it follows the signal to its drifted row automatically. And the
  bank's false-alarm floor was measured over the whole plane (all drift rows) on pure
  noise, so it is drift-agnostic. Only signal GENERATION changes (inject with a drift
  rate). RUN drift_validation.py FIRST to confirm BLISS localises drift correctly.

GRID (economical first slice; extend later)
  widths  [10, 50, 200]   narrow / plateau-start / plateau-end
  drifts  [0.0, 1.0, 2.0] Hz/s   control / moderate / high (BLISS searches to +-2.5)
  Ladders seeded from the zero-drift thresholds, widened to +-45% because drift may
  shift the threshold. 3 x 3 x ~11 x 30 reps ~ 3000 frames -- a few GPU hours.

THE FLOOR
  Reuses results/overnight_noise.csv (95th pct of bank_noise_max) -- the SAME floor as
  every other result, so gains are directly comparable. Refuses to run if it is missing.

LAUNCH (tmux; detach Ctrl-b d, never exit):
    tmux new -s drift bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python run_drift_gain.py 2>&1 | tee -a ~/bliss-project/results/drift_log.txt

Outputs (results/):
    drift_gain.csv          per-frame standard & bank SNR (resumable)
    drift_gain_fit.csv      per (width,drift) SNR50 + CI + gain + CI
    drift_gain_curve.png    gain vs drift, one line per width, with error bars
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
    import cupy as cp; HAVE_CUPY=True
except Exception:
    cp=None; HAVE_CUPY=False

N_WORKERS=int(os.environ.get("BLISS_WORKERS","3"))
DEVICE="cuda:0"
ROOT=os.path.expanduser("~/bliss-project")
OUT_DIR=os.path.join(ROOT,"data","drift"); RES_DIR=os.path.join(ROOT,"results")

FCHANS,TCHANS=262144,16
DF=2.7939677*u.Hz; DT=18.253611*u.s; FCH1=1500*u.MHz
NOISE_MEAN=10.0; SNR_THRESHOLD=8.0
CENTER=FCHANS//2; ROLLOFF=0.20; FLAG=round(FCHANS*ROLLOFF)
SIG_CENTER=CENTER   # signal centre; freq reflection maps centre->centre even when drifting
BANK_PAD=2048       # window half-pad around the TRUE signal location
CLEAN_LO,CLEAN_HI=FLAG,FCHANS-FLAG
BANK_WIDTHS=[1,3,8,20,50,120,300]

# zero-drift thresholds (from run_gain_refined) -> ladder seeds
KNOWN_SNR50={10:(58.2,42.6),50:(152.1,46.6),200:(313.4,68.9)}  # location-locked (refined_fixed)
WIDTHS=[10,50,200]
DRIFTS=[0.0,1.0,2.0]           # Hz/s
SPAN=0.45; NPTS=11; REPS=30; N_BOOT=2000

def _rung(c,lo,hi,n=NPTS): return set(int(round(x)) for x in np.geomspace(c*lo,c*hi,n))
def cells_for(width):
    s,b=KNOWN_SNR50[width]
    # std arm +-SPAN; bank arm reaches lower (drift lowers the bank threshold further)
    return sorted(_rung(s,1-SPAN,1+SPAN) | _rung(b,0.45,1.25))

# ---------- generation (drift-aware) / kernel / pipeline ----------
_AREA={}
def profile_area(width_hz):
    k=round(width_hz,6)
    if k in _AREA: return _AREA[k]
    tf=stg.Frame(fchans=8192,tchans=1,df=DF,dt=DT,fch1=FCH1)
    tf.add_noise(x_mean=0.0,noise_type='chi2')
    f0=tf.get_frequency(index=4096)
    tf.add_signal(stg.constant_path(f_start=f0,drift_rate=0*u.Hz/u.s),
                  stg.constant_t_profile(level=1.0),
                  stg.lorentzian_f_profile(width=width_hz*u.Hz),
                  stg.constant_bp_profile(level=1),doppler_smearing=False)
    a=np.asarray(tf.get_data(),dtype=np.float64)[0].sum(); _AREA[k]=a; return a

def save_h5(frame,path):
    data=np.asarray(frame.get_data(),dtype=np.float32)[:,np.newaxis,:]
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

def make_frame(width,snr,drift,seed,path):
    np.random.seed(seed)
    frame=stg.Frame(fchans=FCHANS,tchans=TCHANS,df=DF,dt=DT,fch1=FCH1)
    frame.add_noise(x_mean=NOISE_MEAN,noise_type='chi2')
    f0=frame.get_frequency(index=CENTER)
    wh=width*DF.value
    level=frame.get_intensity(snr=snr)*(profile_area(1*DF.value)/profile_area(wh))
    frame.add_signal(stg.constant_path(f_start=f0,drift_rate=drift*u.Hz/u.s),
                     stg.constant_t_profile(level=level),
                     stg.lorentzian_f_profile(width=wh*u.Hz),
                     stg.constant_bp_profile(level=1),doppler_smearing=True)
    save_h5(frame,path)

def render_kernel(width):
    frame=stg.Frame(fchans=FCHANS,tchans=1,df=DF,dt=DT,fch1=FCH1)
    frame.add_noise(x_mean=0.0,noise_type='chi2')
    f0=frame.get_frequency(index=CENTER)
    frame.add_signal(stg.constant_path(f_start=f0,drift_rate=0*u.Hz/u.s),
                     stg.constant_t_profile(level=1.0),
                     stg.lorentzian_f_profile(width=width*DF.value*u.Hz),
                     stg.constant_bp_profile(level=1),doppler_smearing=False)
    prof=np.asarray(frame.get_data(),dtype=np.float64)[0]
    prof=prof-np.median(prof); prof[prof<0]=0
    eff=1.0/((prof/prof.sum())**2).sum()
    half=int(min(16384,max(32,round(8*eff))))
    k=prof[CENTER-half:CENTER+half+1].copy(); k/=np.sqrt((k**2).sum()); return k

def to_numpy(b):
    try: b=b.to("cpu")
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
_BH=None; _BG=None
def bank_host():
    global _BH
    if _BH is None: _BH={w:render_kernel(w) for w in BANK_WIDTHS}
    return _BH
def bank_gpu():
    global _BG
    if _BG is None: _BG={w:cp.asarray(render_kernel(w),dtype=cp.float32) for w in BANK_WIDTHS}
    return _BG

def _pipeline(h5_file):
    import blissdedrift as bliss
    c=bliss.cadence([[h5_file]]); c.set_device(DEVICE)
    c=bliss.flaggers.flag_filter_rolloff(c,0.2)
    no=bliss.estimators.noise_power_estimate_options()
    no.masked_estimate=True; no.estimator_method=bliss.estimators.noise_power_estimator.stddev
    c=bliss.estimators.estimate_noise_power(c,no)
    io=bliss.integrate_drifts_options()
    io.desmear=True; io.low_rate_Hz_per_sec=-2.5; io.high_rate_Hz_per_sec=2.5
    c=bliss.drift_search.integrate_drifts(c,io)
    cc=c.observations[0].scans[0].read_coarse_channel(0)
    fdp=cc.integrated_drift_plane()
    desmear=np.array([r.desmeared_bins for r in fdp.drift_rate_info()],dtype=np.float64)
    mu=float(cc.noise_estimate.noise_floor); npow=float(cc.noise_estimate.noise_power)
    try: L=int(cc.data.shape[0])
    except Exception: L=int(to_numpy(cc.data).shape[0])
    return c,cc,fdp,mu,npow,desmear,L

def analyze(h5_file):
    c,cc,fdp,mu,npow,desmear,L=_pipeline(h5_file)
    if HAVE_CUPY:
        sigma=cp.asarray(npow/np.sqrt(L*desmear),dtype=cp.float32)
        try: plane=cp.from_dlpack(fdp.integrated_drifts)
        except Exception: plane=cp.from_dlpack(fdp.integrated_drifts.__dlpack__())
        cb=plane[:,CLEAN_LO:CLEAN_HI].astype(cp.float32)-mu
        snr=cb/sigma[:,None]; idx=int(cp.argmax(snr)); nc=cb.shape[1]
        r0,c0cb=idx//nc,idx%nc; standard=float(snr[r0,c0cb]); c0=int(c0cb+CLEAN_LO); del cb,snr
        best=-np.inf
        for k in bank_gpu().values():
            HW=(k.size//2)+BANK_PAD; lo,hi=max(CLEAN_LO,SIG_CENTER-HW),min(CLEAN_HI,SIG_CENTER+HW)
            sub=plane[:,lo:hi].astype(cp.float32)-mu
            m=float((gpu_fftconv_rows(sub,k)/sigma[:,None]).max())
            if m>best: best=m
        del plane; cp.get_default_memory_pool().free_all_blocks()
        return standard,best
    else:
        plane=to_numpy(fdp.integrated_drifts); sigma=npow/np.sqrt(L*desmear)
        cb=plane[:,CLEAN_LO:CLEAN_HI].astype(np.float64)-mu
        snr=cb/sigma[:,None]; flat=int(np.argmax(snr)); r0,c0cb=np.unravel_index(flat,snr.shape)
        standard=float(snr[r0,c0cb]); c0=int(c0cb+CLEAN_LO); del cb,snr
        best=-np.inf
        for k in bank_host().values():
            HW=(k.size//2)+BANK_PAD; lo,hi=max(CLEAN_LO,SIG_CENTER-HW),min(CLEAN_HI,SIG_CENTER+HW)
            sub=plane[:,lo:hi].astype(np.float64)-mu
            best=max(best,float((fftconv_rows(sub,k)/sigma[:,None]).max()))
        return standard,best

def work(a):
    w,drift,s,rep,seed=a
    h5=os.path.join(OUT_DIR,f"d{drift:.1f}_w{w}_s{s}_r{rep}.h5")
    make_frame(w,s,drift,seed,h5)
    standard,bank=analyze(h5)
    try: os.remove(h5)
    except OSError: pass
    return dict(width=w,drift=drift,snr=s,rep=rep,standard=standard,bank=bank)

# ---------- fit + bootstrap (identical method to run_gain_refined) ----------
def _nll(p,x,hit):
    a,b=p; z=a*(x-b)
    return -np.sum(hit*(-np.logaddexp(0,-z))+(1-hit)*(-np.logaddexp(0,z)))
def fit_snr50(snrs,hits):
    from scipy.optimize import minimize
    x=np.log10(np.asarray(snrs,float)); y=np.asarray(hits,float)
    if y.min()==y.max(): return np.nan
    r=minimize(_nll,[6.0,np.median(x)],args=(x,y),method="Nelder-Mead",
               options=dict(xatol=1e-4,fatol=1e-6,maxiter=4000))
    a,b=r.x
    return 10**b if a>0 else np.nan
def bootstrap(sub,floor,n_boot=N_BOOT,seed=0):
    rng=np.random.default_rng(seed)
    snr=sub.snr.values
    sh=(sub.standard.values>=SNR_THRESHOLD).astype(float)
    bh=(sub.bank.values>=floor).astype(float)
    n=len(sub); S,B,G=[],[],[]
    for _ in range(n_boot):
        i=rng.integers(0,n,n)
        s=fit_snr50(snr[i],sh[i]); b=fit_snr50(snr[i],bh[i])
        if np.isfinite(s) and np.isfinite(b) and b>0: S.append(s);B.append(b);G.append(s/b)
    q=lambda v:(np.nanpercentile(v,16),np.nanpercentile(v,84)) if v else (np.nan,np.nan)
    return q(S),q(B),q(G),len(G)

def run_stage(work_list,csv):
    done=set(); rows=[]
    if os.path.exists(csv):
        prev=pd.read_csv(csv); rows=prev.to_dict('records')
        for r in rows: done.add((int(r['width']),float(r['drift']),int(r['snr']),int(r['rep'])))
    todo=[a for a in work_list if (a[0],a[1],a[2],a[3]) not in done]
    print(f"\n{'='*62}\nDRIFT GAIN -- {len(todo)} frames ({len(done)} done)\n{'='*62}",flush=True)
    if not todo: return pd.DataFrame(rows)
    ctx=mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS,mp_context=ctx) as ex:
        futs={ex.submit(work,a):a for a in todo}
        for i,f in enumerate(as_completed(futs),1):
            rows.append(f.result()); pd.DataFrame(rows).to_csv(csv,index=False)
            if i%25==0 or i==len(todo): print(f"  [{i}/{len(todo)}]",flush=True)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--noise-csv",default=os.path.join(RES_DIR,"overnight_noise.csv"))
    ap.add_argument("--reps",type=int,default=REPS)
    args=ap.parse_args()
    os.makedirs(OUT_DIR,exist_ok=True); os.makedirs(RES_DIR,exist_ok=True)
    if not os.path.exists(args.noise_csv):
        sys.exit(f"Missing {args.noise_csv}. The bank floor must come from pure-noise frames.")
    ndf=pd.read_csv(args.noise_csv); FLOOR=float(np.percentile(ndf.bank_noise_max.values,95))
    print("="*62)
    print(f"GPU convolution: {'CuPy ON' if HAVE_CUPY else 'CPU fallback'}  workers={N_WORKERS}")
    print(f"bank floor = {FLOOR:.2f}   widths={WIDTHS}   drifts={DRIFTS} Hz/s")
    print("="*62,flush=True)

    wl=[]; idx=0
    for w in WIDTHS:
        for d in DRIFTS:
            for s in cells_for(w):
                for rep in range(args.reps):
                    idx+=1; wl.append((w,d,s,rep,600000+idx))
    print(f"cells: {len(wl)//args.reps}  reps: {args.reps}  frames: {len(wl)}",flush=True)
    df=run_stage(wl,os.path.join(RES_DIR,"drift_gain.csv"))

    rows=[]
    for w in WIDTHS:
        for d in DRIFTS:
            sub=df[(df.width==w)&(df.drift==d)]
            if len(sub)==0: continue
            sh=(sub.standard.values>=SNR_THRESHOLD).astype(float)
            bh=(sub.bank.values>=FLOOR).astype(float)
            s50=fit_snr50(sub.snr.values,sh); b50=fit_snr50(sub.snr.values,bh)
            (sl,shi),(bl,bhi),(gl,ghi),nb=bootstrap(sub,FLOOR,seed=int(w*10+d))
            gain=s50/b50 if (np.isfinite(s50) and np.isfinite(b50) and b50>0) else np.nan
            rows.append(dict(width=w,drift=d,std_snr50=s50,bank_snr50=b50,
                             gain=gain,gain_lo=gl,gain_hi=ghi,n_boot_ok=nb))
            print(f"  w={w:>3} drift={d:>3} : std={s50:7.1f} bank={b50:6.1f} "
                  f"gain={gain:.2f} [{gl:.2f},{ghi:.2f}]",flush=True)
    fit=pd.DataFrame(rows); fit.to_csv(os.path.join(RES_DIR,"drift_gain_fit.csv"),index=False)

    # ---- deliverable: gain vs drift, one line per width, error bars ----
    MAROON="#7B1E2B"; GOLD="#C9A24B"; MUTE="#6B5D5D"
    colors={10:GOLD,50:"#B5892F",200:MAROON}
    fig,ax=plt.subplots(figsize=(7.4,4.8),dpi=160)
    for w in WIDTHS:
        s=fit[(fit.width==w)&np.isfinite(fit.gain)].sort_values('drift')
        if len(s)==0: continue
        ax.errorbar(s.drift,s.gain,yerr=[s.gain-s.gain_lo,s.gain_hi-s.gain],
                    fmt='o-',color=colors.get(w,MUTE),lw=2,ms=6,capsize=4,label=f"width {w}")
    ax.axhline(1.0,color=MUTE,ls=':',lw=1.2); ax.text(max(DRIFTS)*0.98,1.03,"no gain",ha='right',fontsize=9,color=MUTE)
    ax.set_xlabel("drift rate (Hz/s)",fontsize=11)
    ax.set_ylabel("gain  =  standard SNR$_{50}$ / bank SNR$_{50}$",fontsize=11)
    ax.set_title("Does the matched-filter gain survive drift?",fontsize=12,color=MAROON)
    ax.set_ylim(0,max(3.5,float(fit.gain_hi.max())*1.1) if np.isfinite(fit.gain_hi.max()) else 3.5)
    ax.grid(True,alpha=0.2); ax.legend(frameon=False,fontsize=10,title="signal width")
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(RES_DIR,"drift_gain_curve.png"),bbox_inches='tight')

    print("\n"+"="*62); print("DRIFT GAIN COMPLETE")
    print(fit.to_string(index=False))
    # control check
    ctrl=fit[fit.drift==0.0]
    if len(ctrl):
        exp={10:1.42,50:2.39,200:2.45}
        print("\ncontrol (drift 0) vs zero-drift refined result:")
        for _,r in ctrl.iterrows():
            e=exp.get(int(r.width),np.nan)
            print(f"  w={int(r.width):>3}: drift-run {r.gain:.2f}  refined {e:.2f}  "
                  f"{'OK' if abs(r.gain-e)<0.15 else 'MISMATCH -- investigate'}")
    print("="*62)

if __name__=="__main__":
    main()
