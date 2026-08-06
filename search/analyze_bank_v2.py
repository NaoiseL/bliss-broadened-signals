#!/usr/bin/env python3
# VERSION_TAG: analyze-bank-candidates-v2
"""
Second-pass diagnosis. Distinguishes three hypotheses for the 40% recovery:
  H1 the frequency axes are miscalibrated (=> even BRIGHT hits miss)
  H2 the faint turboSETI hits are simply below the bank floor (=> bright hits recover)
  H3 broadband RFI is fragmented into many w300 candidates AND their wide NMS
     suppression eats the narrow hits (=> recovery worse NEAR big w300 regions)
"""
import sys, numpy as np, pandas as pd
csv_path = sys.argv[1]; dat_path = sys.argv[2]
CH_KHZ = None
b = pd.read_csv(csv_path); CH_KHZ = b.CHAN_BW_HZ.iloc[0]/1e3
rows=[]
with open(dat_path) as fh:
    for ln in fh:
        if ln.startswith('#') or not ln.strip(): continue
        p=ln.split(); rows.append((float(p[1]),float(p[2]),float(p[4])))
t=pd.DataFrame(rows,columns=['drift','snr','freq_MHz']).sort_values('freq_MHz')
bf=np.sort(b.FREQ_MHZ.values)

def nearest(f):
    j=np.searchsorted(bf,f); cs=[bf[k] for k in (j-1,j) if 0<=k<len(bf)]
    if not cs: return np.inf,np.nan
    c=min(cs,key=lambda x:abs(x-f)); return abs(f-c)*1e3, c   # kHz, matched freq

# ---- axis check on the single brightest turboSETI hit ----
bh=t.loc[t.snr.idxmax()]
d_khz,mf=nearest(bh.freq_MHz)
print("="*66); print("AXIS CHECK (brightest turboSETI hit)"); print("="*66)
print("turboSETI: %.6f MHz  SNR %.1f" % (bh.freq_MHz, bh.snr))
print("nearest bank cand: %.6f MHz  (%.3f kHz = %.0f channels away)"
      % (mf, d_khz, d_khz/CH_KHZ))
print("=> if that is <~a few channels, axes ARE aligned (rules out H1)")

# ---- recovery split by turboSETI SNR ----
print("\n"+"="*66); print("RECOVERY vs turboSETI SNR  (match tol 2 kHz)"); print("="*66)
t['sep_khz']=t.freq_MHz.map(lambda f:nearest(f)[0])
for lo,hi,lab in [(100,np.inf,'SNR>100'),(50,100,'50-100'),(20,50,'20-50'),(0,20,'SNR<20 (below bank floor)')]:
    s=t[(t.snr>=lo)&(t.snr<hi)]
    if len(s)==0: continue
    rec=(s.sep_khz<=2.0).mean()*100
    print("  %-26s n=%3d   recovered %3.0f%%   median sep %.2f kHz"
          % (lab, len(s), rec, s.sep_khz.median()))
print("=> if recovery is high for bright and low only for SNR<20, the floor")
print("   explains the 40% (H2) and the bank is behaving correctly.")

# ---- fragmentation of w300 into RFI regions ----
print("\n"+"="*66); print("w300 FRAGMENTATION"); print("="*66)
w=b[b.WIDTH==300].sort_values('FREQ_MHZ').FREQ_MHZ.values
if len(w):
    gaps=np.diff(w)*1e3   # kHz
    # a new 'region' whenever consecutive w300 candidates are >20 kHz apart
    nreg=1+int((gaps>20).sum())
    print("  %d w300 candidates collapse into ~%d contiguous regions (>20 kHz gaps)"
          % (len(w), nreg))
    print("  => %.0f w300 candidates PER region on average: heavy over-fragmentation"
          % (len(w)/max(nreg,1)))
    # biggest regions
    edges=np.where(gaps>20)[0]
    starts=np.concatenate([[0],edges+1]); ends=np.concatenate([edges,[len(w)-1]])
    sizes=[(w[s],w[e],e-s+1) for s,e in zip(starts,ends)]
    sizes.sort(key=lambda x:-x[2])
    print("  largest regions (MHz_lo, MHz_hi, n_candidates):")
    for lo,hi,n in sizes[:8]:
        print("    %.4f - %.4f  (%.1f kHz wide)  %4d candidates" % (lo,hi,(hi-lo)*1e3,n))

# ---- width the bank assigns AT recovered turboSETI hits ----
print("\n"+"="*66); print("BANK WIDTH at recovered (narrow) turboSETI hits"); print("="*66)
matched=t[t.sep_khz<=2.0]
wids=[]
for f in matched.freq_MHz.values:
    j=np.searchsorted(bf,f); k=min(range(max(0,j-1),min(len(bf),j+1)),key=lambda i:abs(bf[i]-f))
    wids.append(int(b.iloc[np.where(b.FREQ_MHZ.values==bf[k])[0][0]].WIDTH))
if wids:
    vc=pd.Series(wids).value_counts().sort_index()
    print("  turboSETI hits are narrowband; bank width assigned to the matches:")
    print("   ",dict(vc))
    print("  => if these are mostly w300, the bank is MIS-TAGGING narrow hits as wide")
    print("     (wide template winning because a broad RFI pedestal sits under them).")
