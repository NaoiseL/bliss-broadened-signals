#!/usr/bin/env python3
"""
run_overnight_gpu2.py
---------------------
Faster GPU overnight. Same science, same stages, same outputs, same resumability
as run_overnight_gpu.py -- but the matched-filter/bank convolutions run ON THE GPU
instead of copying the ~1 GB plane back to the host for CPU FFTs.

KEY SPEEDUP
  The dedrifted plane is already on the GPU after integrate_drifts. Instead of
  pulling it to host (a ~1 GB copy) and doing 7 full-band FFTs per frame on the CPU
  (the Stage-1 bottleneck, ~50 s/frame), we:
    - hand the on-GPU plane to CuPy ZERO-COPY via DLPack (no transfer),
    - run the FFT convolutions on the GPU (float32),
    - pull back only scalar maxima.
  Stage-1 noise frames should drop from ~50 s to well under 10 s.

UNCHANGED ON PURPOSE
  Frame generation is still setigen on the CPU with the same fixed seeds. Every prior
  result (Stage-1 desktop, the parity check, the equal-total-power calibration) depends
  on byte-identical frames, so the RNG/generation is NOT touched.

SAFETY / FALLBACK
  If CuPy isn't importable, the script AUTOMATICALLY falls back to the host CPU path
  (identical to run_overnight_gpu.py) -- it always runs, just slower. It prints which
  path it's using at startup.

PRECISION
  GPU convolution is float32 (a 2080 Ti's float64 is ~1/32 speed). float32 matches
  BLISS's own plane precision (parity showed ~1e-7 agreement). The Stage-1 floor
  printout (~18.3 / ~5.7) is the built-in end-to-end check that the GPU path reproduces
  the desktop. Validate once with gpu_conv_check.py before trusting the long run.

TUNING
  Workers are set by the BLISS_WORKERS env var (default 3), so you can experiment
  without editing the file:   BLISS_WORKERS=4 python run_overnight_gpu2.py
  The node has ample RAM (70 G); the limit is GPU memory (11 G) since each worker now
  also does GPU convolution. 3-4 is a sensible range; watch `nvidia-smi dmon -s um`.

LAUNCH (inside tmux; detach with Ctrl-b d, never `exit`):
    tmux new -s overnight bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python run_overnight_gpu2.py 2>&1 | tee -a ~/bliss-project/results/overnight_log.txt
"""
from astropy import units as u
import setigen as stg
import numpy as np, pandas as pd, h5py, os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- GPU compute backend (CuPy) detection ----
try:
    import cupy as cp
    HAVE_CUPY = True
except Exception:
    cp = None
    HAVE_CUPY = False

# ---- config ----
N_WORKERS = int(os.environ.get("BLISS_WORKERS", "3"))
DEVICE    = "cuda:0"

OUT_DIR = os.path.expanduser("~/bliss-project/data/overnight")
RES_DIR = os.path.expanduser("~/bliss-project/results")
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

FCHANS, TCHANS = 262144, 16
DF = 2.7939677*u.Hz; DT = 18.253611*u.s; FCH1 = 1500*u.MHz
NOISE_MEAN = 10.0; SNR_THRESHOLD = 8.0; FREQ_TOL = 0.009
CENTER = FCHANS//2; ROLLOFF = 0.20; FLAG = round(FCHANS*ROLLOFF)
CLEAN_LO, CLEAN_HI = FLAG, FCHANS-FLAG
BANK_WIDTHS = [1,3,8,20,50,120,300]

CONTOUR_WIDTHS = [1,2,3,5,8,12,20,30,45,65,90,125,160,200,250,300]
CONTOUR_REPS = 15
def contour_snrs(w):
    thr = 9*w**0.67
    return sorted(set(int(round(x)) for x in np.geomspace(max(6,0.45*thr), 2.0*thr, 10)))

GAIN_PLAN = {
    10:[15,25,40,60,90], 30:[20,40,70,110,160], 50:[25,45,90,140,200],
    100:[30,60,120,180,260], 200:[40,90,180,300,430],
}
GAIN_REPS = 40
NOISE_FRAMES = 100

# ================= generation (UNCHANGED from the validated scripts) =================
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
        d=h5.create_dataset('data',data=data); h5.create_dataset('mask',data=np.zeros_like(data,dtype=np.uint8))
        d.attrs['DIMENSION_LABELS']=np.array(['time','feed_id','frequency'],dtype=object)
        for k,v in [('az_start',0.0),('za_start',0.0),('fch1',float(frame.fch1/1e6)),
                    ('foff',float(frame.df/1e6)),('src_dej',0.0),('src_raj',0.0),
                    ('tsamp',float(frame.dt)),('tstart',58832.0)]: d.attrs[k]=np.float64(v)
        for k,v in [('data_type',1),('machine_id',20),('nbits',32),
                    ('nchans',frame.fchans),('nifs',1),('telescope_id',6)]: d.attrs[k]=np.int64(v)
        d.attrs['source_name']='SYNTHETIC'

def make_frame(width,snr,seed,path,signal=True):
    np.random.seed(seed)
    frame = stg.Frame(fchans=FCHANS,tchans=TCHANS,df=DF,dt=DT,fch1=FCH1)
    frame.add_noise(x_mean=NOISE_MEAN,noise_type='chi2')
    f0 = frame.get_frequency(index=CENTER)
    if signal:
        wh = width*DF.value
        level = frame.get_intensity(snr=snr)*(profile_area(1*DF.value)/profile_area(wh))
        frame.add_signal(stg.constant_path(f_start=f0,drift_rate=0*u.Hz/u.s),
                         stg.constant_t_profile(level=level),
                         stg.lorentzian_f_profile(width=wh*u.Hz),
                         stg.constant_bp_profile(level=1),doppler_smearing=True)
    save_h5(frame,path); return float(f0/1e6)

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

# ================= HOST (CPU) path -- fallback, identical to run_overnight_gpu.py =====
def to_numpy(b):
    try: b = b.to("cpu")
    except Exception: pass
    try: return np.array(np.from_dlpack(b),copy=True)
    except Exception: return np.array(b,copy=True)

def fftconv_rows(sub,k):
    nrows,w=sub.shape; K=k.size; n=1
    while n<w+K-1: n*=2
    F=np.fft.rfft(sub,n=n,axis=1); Fk=np.fft.rfft(k,n=n)
    full=np.fft.irfft(F*Fk[None,:],n=n,axis=1); s=(K-1)//2
    return full[:,s:s+w]

def host_win_max(plane,mu,sigma,c0,kernel):
    HW=(kernel.size//2)+2048; lo,hi=max(0,c0-HW),min(plane.shape[1],c0+HW)
    sub=plane[:,lo:hi].astype(np.float64)-mu
    return float((fftconv_rows(sub,kernel)/sigma[:,None]).max())

def host_fullband_bank_max(plane,mu,sigma,bank,chunk=40):
    cb=plane[:,CLEAN_LO:CLEAN_HI]; best=-np.inf
    for k in bank.values():
        for r0 in range(0,cb.shape[0],chunk):
            sub=cb[r0:r0+chunk].astype(np.float64)-mu
            best=max(best,float((fftconv_rows(sub,k)/sigma[r0:r0+chunk,None]).max()))
    return best

# ================= GPU (CuPy) path ===================================================
def _to_cupy(bland):
    """Zero-copy import of the on-GPU bland plane into CuPy via DLPack."""
    try:
        return cp.from_dlpack(bland)
    except Exception:
        return cp.from_dlpack(bland.__dlpack__())   # older CuPy capsule form

def gpu_fftconv_rows(sub, k):
    """Mirror of fftconv_rows on the GPU (float32). sub: cupy [rows,w], k: cupy [K]."""
    rows, w = sub.shape; K = k.size; n = 1
    while n < w + K - 1: n *= 2
    F  = cp.fft.rfft(sub, n=n, axis=1)
    Fk = cp.fft.rfft(k, n=n)
    full = cp.fft.irfft(F * Fk[None, :], n=n, axis=1)
    s = (K - 1)//2
    return full[:, s:s+w]

def gpu_win_max(plane, mu, sigma, c0, kernel):
    HW = (kernel.size//2) + 2048
    lo, hi = max(0, c0-HW), min(plane.shape[1], c0+HW)
    sub = plane[:, lo:hi].astype(cp.float32) - mu
    return float((gpu_fftconv_rows(sub, kernel) / sigma[:, None]).max())

def gpu_fullband_bank_max(plane, mu, sigma, bank, chunk=128):
    cb = plane[:, CLEAN_LO:CLEAN_HI]; best = -np.inf
    for k in bank.values():
        for r0 in range(0, cb.shape[0], chunk):
            sub = cb[r0:r0+chunk].astype(cp.float32) - mu
            m = float((gpu_fftconv_rows(sub, k) / sigma[r0:r0+chunk, None]).max())
            if m > best: best = m
    return best

# per-process kernel caches (built once)
_BANK_HOST=None; _BANK_GPU=None
def get_bank_host():
    global _BANK_HOST
    if _BANK_HOST is None: _BANK_HOST={w:render_kernel(w) for w in BANK_WIDTHS}
    return _BANK_HOST
def get_bank_gpu():
    global _BANK_GPU
    if _BANK_GPU is None:
        _BANK_GPU={w:cp.asarray(render_kernel(w),dtype=cp.float32) for w in BANK_WIDTHS}
    return _BANK_GPU

# ================= pipeline + unified analysis ======================================
def _bliss_pipeline(h5_file):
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
    # return cc/fdp too so the caller can keep them ALIVE while reading the GPU plane
    return c, cc, fdp, mu, npow, desmear, L

def analyze(h5_file, is_noise):
    """One frame: dedrift (GPU) + plane-peak + bank. GPU path keeps the plane on the
    device (zero-copy); host path falls back to the old CPU FFTs. Returns
    (standard_or_peak, bank_max, c0)."""
    c, cc, fdp, mu, npow, desmear, L = _bliss_pipeline(h5_file)   # cc/fdp kept alive below

    if HAVE_CUPY:
        sigma = cp.asarray(npow/np.sqrt(L*desmear), dtype=cp.float32)
        plane = _to_cupy(fdp.integrated_drifts)                    # on GPU, zero-copy
        cb = plane[:, CLEAN_LO:CLEAN_HI].astype(cp.float32) - mu
        snr = cb / sigma[:, None]
        idx = int(cp.argmax(snr)); ncols = cb.shape[1]
        r0, c0cb = idx // ncols, idx % ncols
        standard = float(snr[r0, c0cb]); c0 = int(c0cb + CLEAN_LO)
        del cb, snr
        if is_noise:
            bank = gpu_fullband_bank_max(plane, mu, sigma, get_bank_gpu())
        else:
            bank = max(gpu_win_max(plane, mu, sigma, c0, k) for k in get_bank_gpu().values())
        del plane
        cp.get_default_memory_pool().free_all_blocks()             # keep VRAM bounded
    else:
        plane = to_numpy(fdp.integrated_drifts)                    # host copy (slow path)
        sigma = npow/np.sqrt(L*desmear)
        cb = plane[:, CLEAN_LO:CLEAN_HI].astype(np.float64) - mu
        snr = cb/sigma[:, None]; flat=int(np.argmax(snr))
        r0, c0cb = np.unravel_index(flat, snr.shape)
        standard = float(snr[r0, c0cb]); c0 = int(c0cb + CLEAN_LO); del cb, snr
        if is_noise:
            bank = host_fullband_bank_max(plane, mu, sigma, get_bank_host())
        else:
            bank = max(host_win_max(plane, mu, sigma, c0, k) for k in get_bank_host().values())
    return standard, bank, c0

# ================= worker functions =================
def work_noise(args):
    i,seed = args
    h5=os.path.join(OUT_DIR,f"noise_{i}.h5")
    make_frame(None,None,seed,h5,signal=False)
    std_max, bank_max, _ = analyze(h5, is_noise=True)
    try:os.remove(h5)
    except OSError:pass
    return dict(frame=i,standard_noise_max=std_max,bank_noise_max=bank_max)

def work_signal(args):
    w,s,rep,seed = args
    h5=os.path.join(OUT_DIR,f"w{w}_s{s}_r{rep}.h5")
    make_frame(w,s,seed,h5,signal=True)
    standard, bank, _ = analyze(h5, is_noise=False)
    try:os.remove(h5)
    except OSError:pass
    return dict(width=w,snr=s,rep=rep,standard=standard,bank=bank)

# ================= stage driver =================
def run_stage(name, work_list, worker, csv_path, key_cols):
    done=set(); rows=[]
    if os.path.exists(csv_path):
        prev=pd.read_csv(csv_path); rows=prev.to_dict('records')
        for r in rows: done.add(tuple(int(r[k]) for k in key_cols))
    todo=[a for a in work_list if tuple(a[:len(key_cols)]) not in done]
    print(f"\n{'='*60}\nSTAGE: {name} -- {len(todo)} to run ({len(done)} done)\n{'='*60}",flush=True)
    if not todo:
        print(f"  {name}: already complete, skipping.",flush=True)
        return pd.DataFrame(rows)
    ctx = mp.get_context("spawn")                    # required for CUDA + multiprocessing
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        futs={ex.submit(worker,a):a for a in todo}
        for i,fut in enumerate(as_completed(futs),1):
            rows.append(fut.result())
            pd.DataFrame(rows).to_csv(csv_path,index=False)
            if i%10==0 or i==len(todo):
                print(f"  [{i}/{len(todo)}] {name}",flush=True)
    return pd.DataFrame(rows)

# ================= main =================
def main():
    print("="*60)
    print(f"GPU convolution backend: {'CuPy (ON)' if HAVE_CUPY else 'NOT FOUND -> CPU fallback'}")
    print(f"workers: {N_WORKERS}   device: {DEVICE}")
    if not HAVE_CUPY:
        print("  (install CuPy for the speedup:  pip install cupy-cuda11x )")
    print("="*60, flush=True)

    # STAGE 1
    noise_work=[(i,900000+i) for i in range(NOISE_FRAMES)]
    ndf=run_stage("noise floor",noise_work,work_noise,
                  os.path.join(RES_DIR,"overnight_noise.csv"),["frame"])
    BANK_FLOOR=float(np.percentile(ndf.bank_noise_max.values,95))
    std_floor=float(np.percentile(ndf.standard_noise_max.values,95))
    print(f"\n  bank floor (95th pct) = {BANK_FLOOR:.2f}   standard floor = {std_floor:.2f}",flush=True)

    # STAGE 2
    contour_work=[]; idx=0
    for w in CONTOUR_WIDTHS:
        for s in contour_snrs(w):
            for rep in range(CONTOUR_REPS):
                idx+=1; contour_work.append((w,s,rep,100000+idx))
    cdf=run_stage("matched contour",contour_work,work_signal,
                  os.path.join(RES_DIR,"overnight_contour.csv"),["width","snr","rep"])
    cdf['standard_det']=cdf['standard']>=SNR_THRESHOLD
    cdf['bank_det']=cdf['bank']>=BANK_FLOOR
    cagg=cdf.groupby(['width','snr']).agg(std_frac=('standard_det','mean'),
            bank_frac=('bank_det','mean')).reset_index()
    cagg.to_csv(os.path.join(RES_DIR,"overnight_contour_agg.csv"),index=False)
    try:
        from scipy.interpolate import griddata
        def surf(fraccol):
            x=np.log10(cagg.width.values); y=np.log10(cagg.snr.values); f=cagg[fraccol].values
            gx=np.linspace(x.min(),x.max(),300); gy=np.linspace(y.min(),y.max(),300)
            GX,GY=np.meshgrid(gx,gy)
            Z=griddata((x,y),f,(GX,GY),method='linear')
            Zn=griddata((x,y),f,(GX,GY),method='nearest')
            return 10**GX,10**GY,np.where(np.isnan(Z),Zn,Z)
        PX,PY,ZS=surf('std_frac'); _,_,ZB=surf('bank_frac')
        fig,ax=plt.subplots(figsize=(9,6.5),dpi=140)
        cf=ax.contourf(PX,PY,ZB,levels=np.linspace(0,1,11),cmap='RdYlGn',alpha=0.85)
        ax.contour(PX,PY,ZS,levels=[0.5],colors='#7a1f2b',linewidths=2.5)
        ax.contour(PX,PY,ZB,levels=[0.5],colors='black',linewidths=2.5,linestyles='--')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel("signal width (channels)"); ax.set_ylabel("injected SNR")
        ax.set_title("Recovered sensitivity: standard (solid maroon) vs matched bank (dashed black)")
        fig.colorbar(cf,ax=ax,label="matched-bank detection fraction")
        fig.tight_layout(); fig.savefig(os.path.join(RES_DIR,"overnight_contour_overlay.png"),bbox_inches='tight')
        plt.close(fig)
    except Exception as e:
        print("contour plot failed (data safe):",e,flush=True)

    # STAGE 3
    gain_work=[]; idx=0
    for w,snrs in GAIN_PLAN.items():
        for s in snrs:
            for rep in range(GAIN_REPS):
                idx+=1; gain_work.append((w,s,rep,300000+idx))
    gdf=run_stage("heavy-rep gain",gain_work,work_signal,
                  os.path.join(RES_DIR,"overnight_gain.csv"),["width","snr","rep"])
    gdf['standard_det']=gdf['standard']>=SNR_THRESHOLD
    gdf['bank_det']=gdf['bank']>=BANK_FLOOR
    def snr50(sub,col):
        g=sub.groupby('snr')[col].mean().reset_index().sort_values('snr')
        xs,ys=g.snr.values,g[col].values
        if (ys>=0.5).all(): return xs[0]
        if (ys<0.5).all(): return np.nan
        for k in range(1,len(xs)):
            if ys[k-1]<0.5<=ys[k]:
                t=(0.5-ys[k-1])/(ys[k]-ys[k-1]); return xs[k-1]+t*(xs[k]-xs[k-1])
        return np.nan
    grow=[]
    for w in GAIN_PLAN:
        sub=gdf[gdf.width==w]
        s50=snr50(sub,'standard_det'); b50=snr50(sub,'bank_det')
        grow.append(dict(width=w,std_snr50=s50,bank_snr50=b50,gain=(s50/b50 if b50 else np.nan)))
    gagg=pd.DataFrame(grow); gagg.to_csv(os.path.join(RES_DIR,"overnight_gain_agg.csv"),index=False)

    print("\n"+"="*60); print("ALL STAGES DONE")
    print(f"bank floor (95th pct): {BANK_FLOOR:.2f}")
    print(gagg.to_string(index=False)); print("="*60)

if __name__ == "__main__":
    main()
