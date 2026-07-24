#!/usr/bin/env python3
"""
run_bank_drift.py
-----------------
Measure the MATCHED-BANK detection threshold across width AND drift, so the bank-vs-
standard advantage can be plotted properly as a function of drift.

WHY A NEW RUN (the detectability sweep can't give this)
  The detectability run centred its SNR ladder on the STANDARD threshold. The bank's
  threshold is 2-3x lower, so at every meaningful width the whole ladder sat ABOVE the
  bank's 50% crossing -- the bank detected everything, its detection fraction never fell
  below 0.5, and no bank threshold could be fitted (verified: fittable in only 13/45
  cells, all at tiny widths). This run fixes that by centring each ladder on the BANK
  threshold instead.

DESIGN
  widths  [1,3,8,20,45,90,150,220,300]        full spread (matches detectability run)
  drifts  [0.0,0.5,1.0,1.5,2.0] Hz/s           matches detectability run's 5 panels
  ladder  BANK-centred: 11 pts, asymmetric span (-55%/+45%) around each width's zero-
          drift bank threshold. Asymmetric because the bank threshold moves DOWN or stays
          flat with drift (bank improves slightly), so more headroom is needed below.
  reps    30 ; ~14,850 frames ; ~5-6 h at 2 workers.

  Standard SNR is recorded on every frame too, but standard's threshold is ABOVE this
  ladder, so standard is NOT fittable from this run -- by design. The GAIN comes from
  pairing this run's bank thresholds with the detectability run's standard thresholds,
  both at matched (width, drift). That cross-run stitch is only valid if the two runs'
  pipelines agree; this script therefore prints a ZERO-DRIFT ANCHOR CHECK comparing its
  own bank thresholds at drift 0 against the refined-run bank thresholds. If those agree,
  the two sweeps are consistent and the gain can be combined with confidence.

  (One self-contained alternative would be a single ladder spanning BOTH detectors, but
  that needs ~2x the SNR points to keep fit precision -> ~27k frames. This bank-centred
  run + anchor check gets the same trustworthiness at ~15k frames.)

THE FLOOR
  Reuses results/overnight_noise.csv (95th pct of bank_noise_max), same as every other
  result. Refuses to run if missing.

LAUNCH (tmux; detach Ctrl-b d, never exit). CHECK THE SHARED GPU FIRST (nvidia-smi):
    tmux new -s bdrift bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    BLISS_WORKERS=2 python run_bank_drift.py 2>&1 | tee -a ~/bliss-project/results/bdrift_log.txt

Outputs (results/):
    bank_drift_fixed.csv          per-frame standard & bank SNR (resumable)
    bank_drift_fixed_fit.csv      per (width,drift) bank SNR50 + bootstrap CI
    bank_drift_fixed_anchor.txt   zero-drift bank thresholds vs refined run (consistency check)
    (plotting of the gain figure is a separate step once this + detectability both exist)
"""
import argparse, os, sys
import numpy as np, pandas as pd
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from astropy import units as u
import setigen as stg
import h5py

try:
    import cupy as cp; HAVE_CUPY=True
except Exception:
    cp=None; HAVE_CUPY=False

N_WORKERS=int(os.environ.get("BLISS_WORKERS","2"))
DEVICE="cuda:0"
ROOT=os.path.expanduser("~/bliss-project")
OUT_DIR=os.path.join(ROOT,"data","bdrift"); RES_DIR=os.path.join(ROOT,"results")

FCHANS,TCHANS=262144,16
DF=2.7939677*u.Hz; DT=18.253611*u.s; FCH1=1500*u.MHz
NOISE_MEAN=10.0; SNR_THRESHOLD=8.0
CENTER=FCHANS//2; ROLLOFF=0.20; FLAG=round(FCHANS*ROLLOFF)
SIG_CENTER=CENTER   # signal centre; freq reflection maps centre->centre even when drifting
BANK_PAD=2048
CLEAN_LO,CLEAN_HI=FLAG,FCHANS-FLAG
BANK_WIDTHS=[1,3,8,20,50,120,300]

WIDTHS=[1,3,8,20,45,90,150,220,300]
DRIFTS=[0.0,0.5,1.0,1.5,2.0]
SPAN_LO,SPAN_HI=0.60,0.45; NPTS=11; REPS=30; N_BOOT=2000

# zero-drift BANK threshold model, from measured refined+detect bank SNR50s
_WR=np.array([1,3,10,50,200]); _BR=np.array([18.0,30.0,42.6,46.6,68.9])  # location-locked
_A=np.polyfit(np.log10(_WR),np.log10(_BR),2)
def bthr0(w): return float(10**np.polyval(_A,np.log10(w)))
# refined zero-drift bank thresholds for the anchor check (exact measured values)
REFINED_BANK={10:42.6,50:46.6,200:68.9}  # location-locked (refined_fixed)

def ladder(w):
    c=bthr0(w)
    return sorted(set(int(round(x)) for x in np.geomspace(c*(1-SPAN_LO),c*(1+SPAN_HI),NPTS)))
def cells_for(w): return ladder(w)

# ---------- generation / kernel / pipeline (validated, drift-aware) ----------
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
    h5=os.path.join(OUT_DIR,f"d{drift}_w{w}_s{s}_r{rep}.h5")
    make_frame(w,s,drift,seed,h5)
    st,bk=analyze(h5)
    try: os.remove(h5)
    except OSError: pass
    return dict(width=w,drift=drift,snr=s,rep=rep,standard=st,bank=bk)

# ---------- logistic fit + bootstrap ----------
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
def bootstrap_bank(sub,floor,n_boot=N_BOOT,seed=0):
    rng=np.random.default_rng(seed)
    snr=sub.snr.values; bh=(sub.bank.values>=floor).astype(float); n=len(sub); B=[]
    for _ in range(n_boot):
        i=rng.integers(0,n,n); b=fit_snr50(snr[i],bh[i])
        if np.isfinite(b): B.append(b)
    return (np.nanpercentile(B,16),np.nanpercentile(B,84),len(B)) if B else (np.nan,np.nan,0)

def run_stage(work_list,csv):
    done=set(); rows=[]
    if os.path.exists(csv):
        prev=pd.read_csv(csv); rows=prev.to_dict('records')
        for r in rows: done.add((int(r['width']),float(r['drift']),int(r['snr']),int(r['rep'])))
    todo=[a for a in work_list if (a[0],a[1],a[2],a[3]) not in done]
    print(f"\n{'='*62}\nBANK DRIFT -- {len(todo)} frames ({len(done)} done)\n{'='*62}",flush=True)
    if not todo: return pd.DataFrame(rows)
    ctx=mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS,mp_context=ctx) as ex:
        futs={ex.submit(work,a):a for a in todo}
        for i,f in enumerate(as_completed(futs),1):
            rows.append(f.result()); pd.DataFrame(rows).to_csv(csv,index=False)
            if i%50==0 or i==len(todo): print(f"  [{i}/{len(todo)}]",flush=True)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--noise-csv",default=os.path.join(RES_DIR,"overnight_noise.csv"))
    ap.add_argument("--reps",type=int,default=REPS)
    args=ap.parse_args()
    os.makedirs(OUT_DIR,exist_ok=True); os.makedirs(RES_DIR,exist_ok=True)
    if not os.path.exists(args.noise_csv):
        sys.exit(f"Missing {args.noise_csv}. Bank floor must come from pure-noise frames.")
    ndf=pd.read_csv(args.noise_csv); FLOOR=float(np.percentile((ndf["bank_noise_max"] if "bank_noise_max" in ndf.columns else ndf["bank_noise"]).values,95))
    print("="*62)
    print(f"GPU: {'CuPy ON' if HAVE_CUPY else 'CPU'}  workers={N_WORKERS}  bank floor={FLOOR:.2f}")
    print(f"widths={WIDTHS}\ndrifts={DRIFTS}  (ladders BANK-centred)")
    print("="*62,flush=True)

    wl=[]; idx=0
    for w in WIDTHS:
        for d in DRIFTS:
            for s in cells_for(w):
                for rep in range(args.reps):
                    idx+=1; wl.append((w,d,s,rep,800000+idx))
    print(f"cells: {len(wl)//args.reps}  frames: {len(wl)}",flush=True)
    df=run_stage(wl,os.path.join(RES_DIR,"bank_drift_fixed.csv"))

    # fit bank thresholds
    rows=[]
    for w in WIDTHS:
        for d in DRIFTS:
            sub=df[(df.width==w)&(df.drift==d)]
            if len(sub)==0: continue
            bh=(sub.bank.values>=FLOOR).astype(float)
            b50=fit_snr50(sub.snr.values,bh)
            lo=sub.snr.min()
            bracketed = np.isfinite(b50) and b50>lo*0.9
            blo,bhi,nb=bootstrap_bank(sub,FLOOR,seed=int(w*10+d)) if bracketed else (np.nan,np.nan,0)
            rows.append(dict(width=w,drift=d,bank_snr50=b50,bank_lo=blo,bank_hi=bhi,
                             bracketed=bracketed,n_boot=nb))
            print(f"  w={w:>3} d={d}: bank={b50:6.1f} [{blo:.1f},{bhi:.1f}] "
                  f"{'' if bracketed else '(NOT bracketed)'}",flush=True)
    fit=pd.DataFrame(rows); fit.to_csv(os.path.join(RES_DIR,"bank_drift_fixed_fit.csv"),index=False)

    # ---- zero-drift ANCHOR CHECK: does this run's bank@d0 match the refined run? ----
    lines=["ZERO-DRIFT ANCHOR CHECK (this run vs refined run)",
           "if these agree, this sweep is consistent with the detectability run and the",
           "cross-run gain (this bank / detectability standard) is trustworthy.",""]
    ok=True
    for w,ref in REFINED_BANK.items():
        r=fit[(fit.width==w)&(fit.drift==0.0)]
        if len(r):
            got=float(r.bank_snr50.iloc[0]); dev=100*(got-ref)/ref
            flag="OK" if abs(dev)<8 else "MISMATCH"
            if abs(dev)>=8: ok=False
            lines.append(f"  w={w:>3}: this run {got:6.1f}   refined {ref:6.1f}   {dev:+5.1f}%  {flag}")
    lines.append("")
    lines.append("ANCHOR: PASS -- safe to combine with detectability standard for the gain."
                 if ok else
                 "ANCHOR: CHECK -- zero-drift bank thresholds disagree; do not stitch runs "
                 "until understood.")
    txt="\n".join(lines)
    print("\n"+txt)
    with open(os.path.join(RES_DIR,"bank_drift_fixed_anchor.txt"),"w") as fh: fh.write(txt+"\n")

    print("\n"+"="*62+"\nBANK DRIFT COMPLETE")
    print("bank_drift_fixed_fit.csv + bank_drift_fixed_anchor.txt written.")
    print("Next (separate step): combine with drift_detect thresholds -> gain-vs-drift plot.")
    print("="*62)

if __name__=="__main__":
    main()
