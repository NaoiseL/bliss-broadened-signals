#!/usr/bin/env python3
# VERSION_TAG: analyze-bank-candidates-v3
"""
Test the hypothesis that the recovery ceiling is set by the bank's ROLLOFF edge
flagging, not by a bug: the bank searches only the middle 60% of each coarse
channel, so any turboSETI hit in the outer 20%+20% is unrecoverable by design.
Reads the REAL header (no hand constants) and classifies each turboSETI hit as
in the bank's searched (clean) band or in a flagged edge, then recomputes
recovery restricted to the fair (in-clean-band) subset.
"""
import sys, numpy as np, pandas as pd
csv_path, dat_path, h5_path = sys.argv[1], sys.argv[2], sys.argv[3]
ROLLOFF = 0.2; FINE_PER_COARSE = 262144

from blimpy import Waterfall
w = Waterfall(h5_path, load_data=False)
fch1 = float(w.header['fch1']); foff = float(w.header['foff']); nch = int(w.header['nchans'])
n_coarse = nch // FINE_PER_COARSE
print("header: fch1=%.6f MHz  foff=%.6e MHz  nchans=%d  -> %d coarse channels"
      % (fch1, foff, nch, n_coarse))

def classify(f):
    gi = (f - fch1) / foff                      # global fine-channel index (float)
    ci = int(gi // FINE_PER_COARSE)
    pos = (gi - ci*FINE_PER_COARSE) / FINE_PER_COARSE   # 0..1 within coarse channel
    flagged = (pos < ROLLOFF) or (pos > 1-ROLLOFF)
    return ci, pos, flagged

b = pd.read_csv(csv_path)
rows=[]
with open(dat_path) as fh:
    for ln in fh:
        if ln.startswith('#') or not ln.strip(): continue
        p=ln.split(); rows.append((float(p[2]),float(p[4])))
t = pd.DataFrame(rows, columns=['snr','freq_MHz'])
t[['coarse','pos','flagged']] = t.freq_MHz.apply(lambda f: pd.Series(classify(f)))

bf = np.sort(b.FREQ_MHZ.values)
def sep_khz(f):
    j=np.searchsorted(bf,f); cs=[bf[k] for k in (j-1,j) if 0<=k<len(bf)]
    return (min(abs(f-c) for c in cs)*1e3) if cs else np.inf
t['sep_khz'] = t.freq_MHz.map(sep_khz)

# brightest hit
bh = t.loc[t.snr.idxmax()]
print("\nbrightest hit %.6f MHz SNR %.0f: coarse %d  pos %.3f  flagged=%s"
      % (bh.freq_MHz, bh.snr, bh.coarse, bh.pos, bool(bh.flagged)))

print("\n%d turboSETI hits: %d in flagged edges, %d in bank's searched band"
      % (len(t), t.flagged.sum(), (~t.flagged).sum()))
print("fraction of hits in flagged edges: %.0f%%  (band fraction flagged = 40%%)"
      % (100*t.flagged.mean()))

print("\nRECOVERY (2 kHz):")
print("  ALL hits              : %3.0f%%  (n=%d)"
      % (100*(t.sep_khz<=2).mean(), len(t)))
clean = t[~t.flagged]
print("  IN searched band only : %3.0f%%  (n=%d)   <-- the fair number"
      % (100*(clean.sep_khz<=2).mean(), len(clean)))
edge = t[t.flagged]
print("  IN flagged edges only : %3.0f%%  (n=%d)   (should be ~0 -- unsearchable)"
      % (100*(edge.sep_khz<=2).mean(), len(edge)))

print("\nfair recovery split by turboSETI SNR (searched band only):")
for lo,hi,lab in [(100,np.inf,'>100'),(50,100,'50-100'),(20,50,'20-50'),(0,20,'<20')]:
    s=clean[(clean.snr>=lo)&(clean.snr<hi)]
    if len(s): print("  SNR %-7s n=%3d  recovered %3.0f%%" % (lab,len(s),100*(s.sep_khz<=2).mean()))
