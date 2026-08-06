#!/usr/bin/env python3
"""
make_multisignal.py — multi-signal-per-frame frames + noise-estimator comparison.
Renders a tracked TARGET plus N clutter signals (realistic, skewed narrow) with an
edge-to-edge spacing rule, and provides three noise estimators. Importable; run
directly for the contamination demo.
"""
from astropy import units as u
import setigen as stg, numpy as np

FCHANS,TCHANS=262144,16
DF=2.7939677*u.Hz; DT=18.253611*u.s; FCH1=1500*u.MHz
NOISE_MEAN=10.0; CENTER=FCHANS//2
ROLLOFF=0.20; FLAG=round(FCHANS*ROLLOFF); CLEAN_LO,CLEAN_HI=FLAG,FCHANS-FLAG
MIN_SEP=6000            # ~16.8 kHz edge-to-edge minimum separation
TARGET_W=50; TARGET_SNR=220.0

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

def place(N,rng,target_ch=CENTER,target_w=TARGET_W):
    chosen=[(target_ch,target_w)]; tries=0
    while len(chosen)<N+1 and tries<20000:
        tries+=1
        w=int(rng.choice([1,1,1,2,3,3,5,8,12,20,30,50,100],
                         p=[.22,.18,.14,.10,.09,.07,.06,.04,.03,.03,.02,.01,.01]))
        c=int(rng.integers(CLEAN_LO+8000,CLEAN_HI-8000))
        if all(abs(c-c2)>=MIN_SEP+(w+w2)//2 for c2,w2 in chosen): chosen.append((c,w))
    return chosen

def render(N,seed,target_snr=None):
    rng=np.random.default_rng(seed); np.random.seed(seed)
    fr=stg.Frame(fchans=FCHANS,tchans=TCHANS,df=DF,dt=DT,fch1=FCH1); fr.add_noise(x_mean=NOISE_MEAN,noise_type='chi2')
    sigs=place(N,rng)
    for i,(c,w) in enumerate(sigs):
        snr=(target_snr if target_snr is not None else TARGET_SNR) if i==0 else float(rng.uniform(15,120))
        wh=w*DF.value; level=fr.get_intensity(snr=snr)*(AREA_W1/profile_area(wh))
        fr.add_signal(stg.constant_path(f_start=fr.get_frequency(c),drift_rate=0*u.Hz/u.s),
            stg.constant_t_profile(level=level),stg.lorentzian_f_profile(width=wh*u.Hz),
            stg.constant_bp_profile(level=1),doppler_smearing=True)
    return np.asarray(fr.get_data(),dtype=np.float64).mean(axis=0),sigs

def est_wholeframe(band): return band.mean(),band.std()
def est_sigmaclip(band,k=3.0,iters=5):
    x=band.copy()
    for _ in range(iters):
        m,s=x.mean(),x.std(); keep=x<m+k*s
        if keep.all(): break
        x=x[keep]
    return x.mean(),x.std()
def est_local(band,target_cb,halfwin=8000,exclude=400):
    lo,hi=max(0,target_cb-halfwin),min(len(band),target_cb+halfwin)
    seg=np.delete(band[lo:hi],slice(max(0,target_cb-lo-exclude),target_cb-lo+exclude))
    m,s=seg.mean(),seg.std()
    for _ in range(5):
        keep=seg<m+3*s
        if keep.all(): break
        seg=seg[keep]; m,s=seg.mean(),seg.std()
    return m,s

def _demo():
    print(f"target width {TARGET_W}, SNR {TARGET_SNR}; spacing >= {MIN_SEP} ch (~{MIN_SEP*DF.value/1000:.1f} kHz)")
    print(f"{'N':>3} | {'wf noiseSD':>10} {'infl%':>6} | {'sclip SD':>9} | {'local SD':>9}")
    base=None
    for N in [0,2,4,8,16]:
        sd=[]; ss=[]; sl=[]
        for rep in range(6):
            band,_=render(N,7000+N*100+rep); cb=band[CLEAN_LO:CLEAN_HI]; tcb=CENTER-CLEAN_LO
            sd.append(est_wholeframe(cb)[1]); ss.append(est_sigmaclip(cb)[1]); sl.append(est_local(cb,tcb)[1])
        sd,ss,sl=np.mean(sd),np.mean(ss),np.mean(sl)
        if N==0: base=sd
        print(f"{N:>3} | {sd:10.3f} {100*(sd/base-1):6.1f} | {ss:9.3f} | {sl:9.3f}")

if __name__=="__main__":
    _demo()
