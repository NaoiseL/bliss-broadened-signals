#!/usr/bin/env python3
"""
run_multisignal_v2.py — multi-signal with the BOUNDED-WINDOW bank (the fix).

v1 found the matched bank's wide search window (up to ~18k ch for the width-300
template) catches clutter signals the 6000-ch spacing rule allows, inflating the
target's apparent detection (clutter leakage).

The fix: cap each template's window at the distance to the nearest neighbouring
signal (minus a margin). Isolated targets keep full reach -> the validated
wide-signal gain is preserved; only a close neighbour clips the window, which is
correct (you cannot integrate across a neighbour).

Computes BOTH per frame so the fix is shown directly:
  bank_unbound : old behaviour (full window)  -- leaks
  bank_bound   : new behaviour (window capped at nearest neighbour) -- fixed
Standard search and BLISS noise are unchanged (v1 showed both are robust).

Launch: BLISS_WORKERS=3 python run_multisignal_v2.py 2>&1 | tee -a ~/bliss-project/results/multisig_v2_log.txt
Check:  wc -l ~/bliss-project/results/multisig_v2.csv
"""
from astropy import units as u
import setigen as stg
import numpy as np, pandas as pd, h5py, os, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
try:
    import cupy as cp; HAVE_CUPY=True
except Exception: cp=None; HAVE_CUPY=False

N_WORKERS=int(os.environ.get("BLISS_WORKERS","3")); DEVICE="cuda:0"
OUT_DIR=os.path.expanduser("~/bliss-project/data/multisig_v2")
RES_DIR=os.path.expanduser("~/bliss-project/results")
os.makedirs(OUT_DIR,exist_ok=True); os.makedirs(RES_DIR,exist_ok=True)
FCHANS,TCHANS=262144,16
DF=2.7939677*u.Hz; DT=18.253611*u.s; FCH1=1500*u.MHz
NOISE_MEAN=10.0; CENTER=FCHANS//2
ROLLOFF=0.20; FLAG=round(FCHANS*ROLLOFF); CLEAN_LO,CLEAN_HI=FLAG,FCHANS-FLAG
MIN_SEP=6000; TARGET_W=50; BANK_PAD=2048; NN_MARGIN=500
BANK_WIDTHS=[1,3,8,20,50,120,300]
N_LIST=[0,2,4,8,16]
def target_snrs(): return [40,60,90,130,180,240]
REPS=25

_AREA={}
def profile_area(wh):
    k=round(wh,6)
    if k in _AREA: return _AREA[k]
    tf=stg.Frame(fchans=8192,tchans=1,df=DF,dt=DT,fch1=FCH1); tf.add_noise(x_mean=0.0,noise_type='chi2')
    tf.add_signal(stg.constant_path(f_start=tf.get_frequency(4096),drift_rate=0*u.Hz/u.s),
        stg.constant_t_profile(level=1.0),stg.lorentzian_f_profile(width=wh*u.Hz),
        stg.constant_bp_profile(level=1),doppler_smearing=False)
    a=np.asarray(tf.get_data(),dtype=np.float64)[0].sum(); _AREA[k]=a; return a
AREA_W1=profile_area(1*DF.value)

def place(N,rng):
    chosen=[(CENTER,TARGET_W)]; tries=0
    while len(chosen)<N+1 and tries<20000:
        tries+=1
        w=int(rng.choice([1,1,1,2,3,3,5,8,12,20,30,50,100],
              p=[.22,.18,.14,.10,.09,.07,.06,.04,.03,.03,.02,.01,.01]))
        c=int(rng.integers(CLEAN_LO+8000,CLEAN_HI-8000))
        if all(abs(c-c2)>=MIN_SEP+(w+w2)//2 for c2,w2 in chosen): chosen.append((c,w))
    return chosen

def nn_distance(sigs):
    """distance from target (centre) to nearest OTHER signal; inf if none."""
    others=[abs(c-CENTER) for c,w in sigs[1:]]
    return min(others) if others else np.inf

def save_h5(frame,path):
    data=np.asarray(frame.get_data(),dtype=np.float32)[:,np.newaxis,:]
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

def make_frame(N,target_snr,seed,path):
    rng=np.random.default_rng(seed); np.random.seed(seed)
    fr=stg.Frame(fchans=FCHANS,tchans=TCHANS,df=DF,dt=DT,fch1=FCH1); fr.add_noise(x_mean=NOISE_MEAN,noise_type='chi2')
    sigs=place(N,rng)
    for i,(c,w) in enumerate(sigs):
        snr=target_snr if i==0 else float(rng.uniform(15,120))
        wh=w*DF.value; level=fr.get_intensity(snr=snr)*(AREA_W1/profile_area(wh))
        fr.add_signal(stg.constant_path(f_start=fr.get_frequency(c),drift_rate=0*u.Hz/u.s),
            stg.constant_t_profile(level=level),stg.lorentzian_f_profile(width=wh*u.Hz),
            stg.constant_bp_profile(level=1),doppler_smearing=True)
    save_h5(fr,path); return nn_distance(sigs)

def render_kernel(width):
    fr=stg.Frame(fchans=FCHANS,tchans=1,df=DF,dt=DT,fch1=FCH1); fr.add_noise(x_mean=0.0,noise_type='chi2')
    fr.add_signal(stg.constant_path(f_start=fr.get_frequency(CENTER),drift_rate=0*u.Hz/u.s),
        stg.constant_t_profile(level=1.0),stg.lorentzian_f_profile(width=width*DF.value*u.Hz),
        stg.constant_bp_profile(level=1),doppler_smearing=False)
    p=np.asarray(fr.get_data(),dtype=np.float64)[0]; p=p-np.median(p); p[p<0]=0
    eff=1.0/((p/p.sum())**2).sum(); half=int(min(16384,max(32,round(8*eff))))
    k=p[CENTER-half:CENTER+half+1].copy(); k/=np.sqrt((k**2).sum()); return k

def to_numpy(b):
    try: b=b.to("cpu")
    except Exception: pass
    try: return np.array(np.from_dlpack(b),copy=True)
    except Exception: return np.array(b,copy=True)
def fftconv_rows(sub,k,xp):
    r,w=sub.shape; K=k.size; n=1
    while n<w+K-1: n*=2
    F=xp.fft.rfft(sub,n=n,axis=1); Fk=xp.fft.rfft(k,n=n)
    full=xp.fft.irfft(F*Fk[None,:],n=n,axis=1); s=(K-1)//2; return full[:,s:s+w]
_BANK=None
def bank():
    global _BANK
    if _BANK is None:
        _BANK={w:(cp.asarray(render_kernel(w),dtype=cp.float32) if HAVE_CUPY else render_kernel(w)) for w in BANK_WIDTHS}
    return _BANK
def sigma_clip_std(x,k=3.0,iters=5):
    x=np.asarray(x,dtype=np.float64).copy()
    for _ in range(iters):
        m,s=x.mean(),x.std(); keep=x<m+k*s
        if keep.all(): break
        x=x[keep]
    return x.mean(),x.std()

def pipeline(h5):
    import blissdedrift as bliss
    c=bliss.cadence([[h5]]); c.set_device(DEVICE)
    c=bliss.flaggers.flag_filter_rolloff(c,0.2)
    no=bliss.estimators.noise_power_estimate_options(); no.masked_estimate=True
    no.estimator_method=bliss.estimators.noise_power_estimator.stddev
    c=bliss.estimators.estimate_noise_power(c,no)
    io=bliss.integrate_drifts_options(); io.desmear=True; io.low_rate_Hz_per_sec=-2.5; io.high_rate_Hz_per_sec=2.5
    c=bliss.drift_search.integrate_drifts(c,io)
    cc=c.observations[0].scans[0].read_coarse_channel(0); fdp=cc.integrated_drift_plane()
    info=fdp.drift_rate_info()
    desmear=np.array([r.desmeared_bins for r in info],dtype=np.float64)
    drates=np.array([r.drift_rate_Hz_per_sec for r in info],dtype=np.float64)
    mu=float(cc.noise_estimate.noise_floor); npow=float(cc.noise_estimate.noise_power)
    try: L=int(cc.data.shape[0])
    except Exception: L=int(to_numpy(cc.data).shape[0])
    return c,cc,fdp,mu,npow,desmear,drates,L

def analyze(h5,nn_dist):
    c,cc,fdp,mu,npow,desmear,drates,L=pipeline(h5)
    zrow=int(np.argmin(np.abs(drates))); xp=cp if HAVE_CUPY else np
    if HAVE_CUPY:
        _bland=fdp.integrated_drifts
        try: plane=cp.from_dlpack(_bland)
        except Exception: plane=cp.from_dlpack(_bland.__dlpack__())
    else:
        plane=to_numpy(fdp.integrated_drifts)
    zr=(cp.asnumpy(plane[zrow,CLEAN_LO:CLEAN_HI]) if HAVE_CUPY else np.asarray(plane[zrow,CLEAN_LO:CLEAN_HI]))
    _,cs=sigma_clip_std(zr-mu); npow_clip=cs*np.sqrt(L)
    sig=npow/np.sqrt(L*desmear)
    if HAVE_CUPY: sig=cp.asarray(sig,dtype=cp.float32)
    def win(HW):
        HW=int(HW); lo,hi=max(CLEAN_LO,CENTER-HW),min(CLEAN_HI,CENTER+HW)
        return plane[:,lo:hi].astype(xp.float32)-mu
    # standard (tight window at target)
    subS=win(1024); std_bliss=float((subS/sig[:,None]).max())
    # bank: unbounded (old) and bounded (capped at nearest neighbour)
    cap=(nn_dist-NN_MARGIN) if np.isfinite(nn_dist) else np.inf
    bu=-np.inf; bb=-np.inf
    for k in bank().values():
        khw=(k.size//2)+BANK_PAD
        # unbounded
        su=win(khw); cu=fftconv_rows(su,k,xp); bu=max(bu,float((cu/sig[:,None]).max()))
        # bounded
        hwb=min(khw,cap)
        if hwb>=khw: cb=cu
        else: sb=win(hwb); cb=fftconv_rows(sb,k,xp)
        bb=max(bb,float((cb/sig[:,None]).max()))
    if HAVE_CUPY: cp.get_default_memory_pool().free_all_blocks()
    return dict(std_bliss=std_bliss,bank_unbound=bu,bank_bound=bb,
                nn_dist=(float(nn_dist) if np.isfinite(nn_dist) else -1),npow=npow,npow_clip=float(npow_clip))

def work(args):
    N,snr,rep,seed=args
    h5=os.path.join(OUT_DIR,f"N{N}_s{snr}_r{rep}.h5")
    nn=make_frame(N,snr,seed,h5)
    try: r=analyze(h5,nn)
    finally:
        try: os.remove(h5)
        except OSError: pass
    r.update(N=N,snr=snr,rep=rep); return r

def main():
    print(f"backend: {'CuPy' if HAVE_CUPY else 'CPU'}  workers={N_WORKERS}",flush=True)
    wl=[]; idx=0
    for N in N_LIST:
        for s in target_snrs():
            for rep in range(REPS):
                idx+=1; wl.append((N,s,rep,500000+idx))
    csv=os.path.join(RES_DIR,"multisig_v2.csv"); done=set(); rows=[]
    if os.path.exists(csv):
        prev=pd.read_csv(csv); rows=prev.to_dict('records')
        for r in rows: done.add((int(r['N']),int(r['snr']),int(r['rep'])))
    todo=[a for a in wl if (a[0],a[1],a[2]) not in done]
    print(f"{len(todo)} to run ({len(done)} done)",flush=True)
    ctx=mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS,mp_context=ctx) as ex:
        futs={ex.submit(work,a):a for a in todo}
        for i,f in enumerate(as_completed(futs),1):
            rows.append(f.result()); pd.DataFrame(rows).to_csv(csv,index=False)
            if i%20==0 or i==len(todo): print(f"[{i}/{len(todo)}]",flush=True)
    print("done ->",csv)

if __name__=="__main__": main()
