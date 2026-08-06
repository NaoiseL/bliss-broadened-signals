import numpy as np, importlib.util
spec=importlib.util.spec_from_file_location("bhf","blind_hit_finder.py")
bhf=importlib.util.module_from_spec(spec); spec.loader.exec_module(bhf)

def lor_kernel(fwhm):
    s=int(min(16384,max(32,round(8*fwhm))))
    x=np.arange(-s,s+1); p=1.0/(1.0+(2.0*x/fwhm)**2)
    return (p/np.sqrt((p**2).sum())).astype(np.float32)
BANK=[1,3,8,20,50,120,300]; kernels={w:lor_kernel(w) for w in BANK}
n_drift,n_chan=9,60000; drates=np.linspace(-0.2,0.2,n_drift); mu=5.0; sigma=np.ones(n_drift)
xb=np.arange(n_chan)

# TEST1: width_tol on a COMPARABLE narrow/wide case -> narrow preferred
plane=np.full((n_drift,n_chan),mu,np.float32)
plane[4]+=45.0*np.exp(-0.5*((xb-30000)/1.2)**2)      # pure narrow line
c=[dict(drift_idx=4,chan=30000,snr=40.0,width=300,R=300,freq_MHz=0.0,drift=0.0,flag="")]
o=bhf.refine_candidates(plane,sigma,mu,kernels,c,drates,100.0,1e-6,xp=np,half=400,width_tol=0.10)
print("TEST1 pure-narrow -> width=%d (want narrow)"%o[0]['width'])
assert o[0]['width']<=3; print("  PASS")

# TEST2: genuinely broad -> stays wide
plane2=np.full((n_drift,n_chan),mu,np.float32)
plane2[4]+=30.0/(1.0+((xb-30000)/150.0)**2)
o2=bhf.refine_candidates(plane2,sigma,mu,kernels,[dict(drift_idx=4,chan=30000,snr=40.0,width=20,R=300,freq_MHz=0.,drift=0.,flag="")],drates,100.,1e-6,xp=np,half=400,width_tol=0.10)
print("TEST2 broad -> width=%d (want >=120)"%o2[0]['width']); assert o2[0]['width']>=120; print("  PASS")

# TEST3: collapse uses bank/standard ratio
rfi=[dict(freq_MHz=108.0+k*0.006,drift=0.01*k,width=300,snr=300.0,flag="",standard_snr=12.0,templates_skipped="") for k in range(25)]  # ratio 25 -> RFI
broad_sig=dict(freq_MHz=115.0,drift=0.05,width=300,snr=60.0,flag="",standard_snr=15.0,templates_skipped="")  # ratio 4 -> real broad signal
narrow=dict(freq_MHz=130.0,drift=0.0,width=1,snr=40.0,flag="",standard_snr=40.0,templates_skipped="")
mistag_narrow=dict(freq_MHz=108.05,drift=0.0,width=300,snr=90.0,flag="",standard_snr=85.0,templates_skipped="")  # wide tag but ratio~1 -> real
coll,nreg=bhf.collapse_broadband_rfi(rfi+[broad_sig,narrow,mistag_narrow],wide_thresh=120,merge_gap_khz=20.0,rfi_ratio=8.0,chan_bw_hz=2.98)
rfi_e=[c for c in coll if c['flag']=='broadband_rfi']; keep=[c for c in coll if c['flag']!='broadband_rfi']
print("TEST3 collapse: 28 raw -> %d entries, %d RFI region(s)"%(len(coll),nreg))
print("  kept non-RFI: widths/ratios ->", [(c['width'],round(c['snr']/c['standard_snr'],1)) for c in keep])
assert nreg==1 and len(rfi_e)==1 and rfi_e[0]['rfi_n_merged']==25, "RFI not collapsed correctly"
assert any(c['freq_MHz']==115.0 for c in keep), "genuine broad signal wrongly collapsed"
assert any(c['freq_MHz']==130.0 for c in keep), "narrow lost"
assert any(c['freq_MHz']==108.05 for c in keep), "mis-tagged narrow (low ratio) wrongly collapsed"
print("  PASS: 25 RFI->1 region; genuine broad signal, narrow, and low-ratio mis-tag all preserved")
print("\nALL v4 TESTS PASS")
