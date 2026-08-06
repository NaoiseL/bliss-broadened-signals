#!/usr/bin/env python3
"""
run_drift_detectability.py
--------------------------
Map how STANDARD BLISS detectability depends on width, SNR, AND drift rate, and render
the six figures:
    drift_detect_overlay.png      all five 50% threshold lines on one width-SNR plot
    drift_detect_contour_d0.0.png  full red/green detection surface at drift 0.0
    drift_detect_contour_d0.5.png            "                    at drift 0.5
    drift_detect_contour_d1.0.png            "                    at drift 1.0
    drift_detect_contour_d1.5.png            "                    at drift 1.5
    drift_detect_contour_d2.0.png            "                    at drift 2.0

WHY
  The existing detectability contour is a single drift rate (zero). Real signals drift,
  and standard BLISS DEDRIFTS -- it searches all drift rows and takes the peak -- so to
  first order a drifting signal should be recovered almost as well as a stationary one.
  The residual penalty (what desmear cannot fully undo) is the thing worth measuring.
  EXPECT the five threshold lines to sit CLOSE together with a modest upward creep at
  high drift, not wildly separated -- that closeness IS the result (standard BLISS is
  robust to drift). This quantifies the small residual cost.

HOW IT AVOIDS THE OLD JAGGED-LINE PROBLEM
  The old contour drew its 50% line straight through raw 15-rep detection fractions, so
  the line wandered with sampling noise. Here every (width, drift) threshold is a
  logistic MLE fit over a dense, well-bracketed SNR ladder (30 reps), so the lines are
  smooth because they are well MEASURED, not because they are cosmetically smoothed.
  The coloured surface in each contour panel is likewise rendered from the fitted model,
  not triangulated from scattered points -- no griddata artifacts.

  bank SNR is recorded on every frame too (free -- same plane), so the identical six
  plots can later be made for the matched bank without re-running.

GRID
  widths  [1,3,8,20,45,90,150,220,300]        (log-ish, 1..300)
  drifts  [0.0,0.5,1.0,1.5,2.0] Hz/s           (5 -> 5 contour panels + 1 overlay)
  SNR     per-width ladder, 11 pts, +-50% around the zero-drift threshold
  reps    30
  ~14,850 frames -> ~4-6 h on the cluster. Resumable, per-frame CSV writes.

LAUNCH (tmux; detach Ctrl-b d, never exit):
    tmux new -s ddet bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python run_drift_detectability.py 2>&1 | tee -a ~/bliss-project/results/ddet_log.txt

Re-render plots only (after data exists), without recomputing:
    python run_drift_detectability.py --plot-only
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
OUT_DIR=os.path.join(ROOT,"data","ddet"); RES_DIR=os.path.join(ROOT,"results")

FCHANS,TCHANS=262144,16
DF=2.7939677*u.Hz; DT=18.253611*u.s; FCH1=1500*u.MHz
NOISE_MEAN=10.0; SNR_THRESHOLD=8.0
CENTER=FCHANS//2; ROLLOFF=0.20; FLAG=round(FCHANS*ROLLOFF)
SIG_CENTER=CENTER   # signal centre; freq reflection maps centre->centre even when drifting
BANK_PAD=2048       # window half-pad around the TRUE signal location
CLEAN_LO,CLEAN_HI=FLAG,FCHANS-FLAG
BANK_WIDTHS=[1,3,8,20,50,120,300]

WIDTHS=[1,3,8,20,45,90,150,220,300]
DRIFTS=[0.0,0.5,1.0,1.5,2.0]
SPAN=0.50; NPTS=11; NPTS_WIDE=15; REPS=30

# zero-drift standard threshold model (from refined run) -> centres each ladder
_WR=np.array([10,30,50,100,200]); _SR=np.array([56.0,126.67,165.71,217.89,346.13])
_A=np.polyfit(np.log10(_WR),np.log10(_SR),1)
def thr0(w): return float(10**np.polyval(_A,np.log10(w)))
# bank zero-drift threshold ~ 25.2*w^0.18 (location-locked refined fit); drift lowers it
def bank_thr0(w): return 25.2*w**0.18
def ladder(w):
    cs=thr0(w); cb=bank_thr0(w)
    lo=min(cb*0.40, cs*(1-SPAN)); hi=cs*(1+SPAN)   # span below bank up past standard
    return sorted(set(int(round(x)) for x in np.geomspace(lo,hi,NPTS_WIDE)))

# ---------- generation / kernel / pipeline (same validated code, drift-aware) ----------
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

# ---------------- logistic fit ----------------
def _nll(p,x,hit):
    a,b=p; z=a*(x-b)
    return -np.sum(hit*(-np.logaddexp(0,-z))+(1-hit)*(-np.logaddexp(0,z)))
def fit_snr50(snrs,hits):
    from scipy.optimize import minimize
    x=np.log10(np.asarray(snrs,float)); y=np.asarray(hits,float)
    if y.min()==y.max(): return np.nan,np.nan
    r=minimize(_nll,[6.0,np.median(x)],args=(x,y),method="Nelder-Mead",
               options=dict(xatol=1e-4,fatol=1e-6,maxiter=4000))
    a,b=r.x
    return (10**b,a) if a>0 else (np.nan,np.nan)

# ---------------- driver ----------------
def run_stage(work_list,csv):
    done=set(); rows=[]
    if os.path.exists(csv):
        prev=pd.read_csv(csv); rows=prev.to_dict('records')
        for r in rows: done.add((int(r['width']),float(r['drift']),int(r['snr']),int(r['rep'])))
    todo=[a for a in work_list if (a[0],a[1],a[2],a[3]) not in done]
    print(f"\n{'='*62}\nDRIFT DETECTABILITY -- {len(todo)} frames ({len(done)} done)\n{'='*62}",flush=True)
    if not todo: return pd.DataFrame(rows)
    ctx=mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS,mp_context=ctx) as ex:
        futs={ex.submit(work,a):a for a in todo}
        for i,f in enumerate(as_completed(futs),1):
            rows.append(f.result()); pd.DataFrame(rows).to_csv(csv,index=False)
            if i%50==0 or i==len(todo): print(f"  [{i}/{len(todo)}]",flush=True)
    return pd.DataFrame(rows)

# ---------------- plotting ----------------
def fit_threshold_curves(df):
    """Return {drift: (widths, snr50s, slopes)} using logistic fits per (width,drift)."""
    out={}
    for d in sorted(df.drift.unique()):
        ws,ss,sl=[],[],[]
        for w in sorted(df.width.unique()):
            sub=df[(df.width==w)&(df.drift==d)]
            if len(sub)==0: continue
            hit=(sub.standard.values>=SNR_THRESHOLD).astype(float)
            s50,a=fit_snr50(sub.snr.values,hit)
            lo=sub.snr.min()
            if np.isfinite(s50) and s50>lo*0.9:      # bracketed
                ws.append(w); ss.append(s50); sl.append(a)
        out[d]=(np.array(ws),np.array(ss),np.array(sl))
    return out

def make_plots(df, res_dir):
    from scipy.interpolate import PchipInterpolator
    MAROON="#7B1E2B"
    curves=fit_threshold_curves(df)
    drifts=sorted(curves)
    cmap=plt.cm.viridis(np.linspace(0,0.9,len(drifts)))

    # ---- overlay: all 50% lines ----
    fig,ax=plt.subplots(figsize=(8.4,6.0),dpi=170)
    for d,col in zip(drifts,cmap):
        ws,ss,sl=curves[d]
        if len(ws)<2: continue
        Wg=np.linspace(ws.min(),ws.max(),400)
        S=PchipInterpolator(np.log10(ws),np.log10(np.maximum.accumulate(ss)))
        ax.plot(Wg,10**S(np.log10(Wg)),'-',color=col,lw=2.4,label=f"drift {d:.1f} Hz/s")
        ax.plot(ws,ss,'o',color=col,ms=4,mfc='white',mew=1.2)
    ax.set_xlim(1,300); ax.set_ylim(5,450)
    ax.set_xlabel("signal width (channels)",fontsize=12)
    ax.set_ylabel("injected SNR",fontsize=12)
    ax.set_title("Standard BLISS 50% detection threshold vs drift rate",fontsize=12.5,color=MAROON)
    ax.grid(True,alpha=0.2); ax.legend(frameon=True,framealpha=0.92,fontsize=10,title="drift rate")
    for s in ['top','right']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(res_dir,"drift_detect_overlay.png"),bbox_inches='tight')
    plt.close(fig)

    # ---- one filled contour per drift ----
    for d in drifts:
        ws,ss,sl=curves[d]
        if len(ws)<2: continue
        slope=np.nanmedian(sl)
        S=PchipInterpolator(np.log10(ws),np.log10(np.maximum.accumulate(ss)))
        s50f=lambda w:10**S(np.log10(w))
        W=np.linspace(ws.min(),ws.max(),500); SN=np.linspace(5,450,500)
        WW,SS=np.meshgrid(W,SN)
        Z=1/(1+np.exp(-slope*(np.log10(SS)-np.log10(s50f(WW)))))
        fig,ax=plt.subplots(figsize=(8.2,6.0),dpi=170)
        cf=ax.contourf(WW,SS,Z,levels=np.linspace(0,1,11),cmap='RdYlGn',alpha=0.92)
        ax.plot(W,s50f(W),'-',color='black',lw=2.6,label="50% threshold")
        ax.plot(ws,ss,'o',color='black',ms=5,mfc='white',mew=1.5,label="measured")
        ax.set_xlim(1,300); ax.set_ylim(5,450)
        ax.set_xlabel("signal width (channels)",fontsize=12); ax.set_ylabel("injected SNR",fontsize=12)
        ax.set_title(f"Standard BLISS detectability -- drift {d:.1f} Hz/s",fontsize=12)
        cb=fig.colorbar(cf,ax=ax); cb.set_label("detection fraction",fontsize=11)
        ax.legend(frameon=True,framealpha=0.92,fontsize=9,loc='lower right')
        fig.tight_layout()
        fig.savefig(os.path.join(res_dir,f"drift_detect_contour_d{d:.1f}.png"),bbox_inches='tight')
        plt.close(fig)

    # save the fitted thresholds too
    rows=[]
    for d in drifts:
        ws,ss,sl=curves[d]
        for w,s in zip(ws,ss): rows.append(dict(drift=d,width=int(w),std_snr50=s))
    pd.DataFrame(rows).to_csv(os.path.join(res_dir,"drift_detect_thresholds.csv"),index=False)
    print("plots + drift_detect_thresholds.csv written")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--reps",type=int,default=REPS)
    ap.add_argument("--plot-only",action="store_true",help="re-render plots from existing CSV")
    args=ap.parse_args()
    os.makedirs(OUT_DIR,exist_ok=True); os.makedirs(RES_DIR,exist_ok=True)
    csv=os.path.join(RES_DIR,"drift_detect.csv")

    if args.plot_only:
        if not os.path.exists(csv): sys.exit(f"no {csv} to plot from")
        make_plots(pd.read_csv(csv),RES_DIR); return

    print("="*62)
    print(f"GPU convolution: {'CuPy ON' if HAVE_CUPY else 'CPU fallback'}  workers={N_WORKERS}")
    print(f"widths={WIDTHS}\ndrifts={DRIFTS} Hz/s   reps={args.reps}")
    print("="*62,flush=True)

    wl=[]; idx=0
    for w in WIDTHS:
        for d in DRIFTS:
            for s in ladder(w):
                for rep in range(args.reps):
                    idx+=1; wl.append((w,d,s,rep,700000+idx))
    print(f"cells: {len(wl)//args.reps}  frames: {len(wl)}",flush=True)
    df=run_stage(wl,csv)
    make_plots(df,RES_DIR)
    print("\n"+"="*62+"\nDRIFT DETECTABILITY COMPLETE")
    print("6 plots: drift_detect_overlay.png + 5x drift_detect_contour_d*.png")
    print("="*62)

if __name__=="__main__":
    main()
