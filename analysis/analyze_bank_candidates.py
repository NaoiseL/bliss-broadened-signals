#!/usr/bin/env python3
# VERSION_TAG: analyze-bank-candidates-v1
"""
Characterise blind_hit_finder's candidate CSV and cross-match against the
turboSETI .dat reference for the same file. Answers three questions:
  (1) what is the candidate population (width / SNR / flag breakdown)?
  (2) does the bank RECOVER the turboSETI narrowband hits?
  (3) what does the bank find that turboSETI did NOT (broad, drifting, unflagged)?
No BLISS, no GPU -- pure pandas. Run on the cluster where the files live.
"""
import sys, numpy as np, pandas as pd

csv_path = sys.argv[1] if len(sys.argv) > 1 else 'lofts0005_part000_bank.csv'
dat_path = sys.argv[2] if len(sys.argv) > 2 else \
    '/datax2/oto/split_filterbanks/2024-09-25/LOFTS0005/LOFTS0005.bary.0000_part000.dat'
TOL_KHZ = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0   # match tolerance

b = pd.read_csv(csv_path)
print("="*70); print("(1) BANK CANDIDATE POPULATION  (%d rows)" % len(b)); print("="*70)
print("\nfreq span:  %.4f - %.4f MHz" % (b.FREQ_MHZ.min(), b.FREQ_MHZ.max()))
print("\nby WIDTH (channels):")
print(b.WIDTH.value_counts().sort_index().to_string())
print("\nby FLAG:")
print(b.FLAG.fillna("(drifting)").value_counts().to_string())
print("\nBANK_SNR quantiles: " +
      "  ".join("%s=%.1f" % (q, b.BANK_SNR.quantile(q)) for q in (0.5,0.9,0.99,1.0)))
drifting_wide = b[(b.FLAG.fillna("")=="") & (b.WIDTH > 20)]
print("\n*** drifting (unflagged) AND wide (width>20): %d candidates ***" % len(drifting_wide))
print("    these are the broad drifting candidates -- the scientific target")

# ---- turboSETI reference ----
try:
    rows = []
    with open(dat_path) as fh:
        for ln in fh:
            if ln.startswith('#') or not ln.strip(): continue
            p = ln.split()
            # cols: TopHit Drift SNR UncorrFreq CorrFreq Index fstart fend ...
            rows.append((float(p[1]), float(p[2]), float(p[4])))
    t = pd.DataFrame(rows, columns=['drift','snr','freq_MHz'])
except Exception as e:
    print("\n[could not read turboSETI .dat: %s] -- skipping (2),(3)" % e); sys.exit(0)

print("\n"+"="*70)
print("(2) RECOVERY of turboSETI hits  (%d hits, tol %.1f kHz)" % (len(t), TOL_KHZ))
print("="*70)
print("turboSETI freq span: %.4f - %.4f MHz;  SNR %.1f - %.1f"
      % (t.freq_MHz.min(), t.freq_MHz.max(), t.snr.min(), t.snr.max()))
bf = np.sort(b.FREQ_MHZ.values)
seps_khz, matched = [], 0
for f in t.freq_MHz.values:
    j = np.searchsorted(bf, f)
    cand = [bf[k] for k in (j-1, j) if 0 <= k < len(bf)]
    d = min(abs(f-c) for c in cand)*1e3 if cand else np.inf
    seps_khz.append(d); matched += (d <= TOL_KHZ)
seps = np.array(seps_khz)
print("recovered %d/%d (%.0f%%) within %.1f kHz"
      % (matched, len(t), 100*matched/len(t), TOL_KHZ))
print("nearest-bank-candidate separation (kHz): "
      "median=%.2f  90th=%.2f  max=%.2f" %
      (np.median(seps), np.percentile(seps,90), seps.max()))
print("(if median >> channel width %.5f kHz, the freq axes may be offset -- investigate"
      " before trusting recovery)" % (b.CHAN_BW_HZ.iloc[0]/1e3))

print("\n"+"="*70)
print("(3) BANK-ONLY candidates turboSETI did not report")
print("="*70)
tf = np.sort(t.freq_MHz.values)
def near_turbo(f):
    j = np.searchsorted(tf, f)
    cand = [tf[k] for k in (j-1, j) if 0 <= k < len(tf)]
    return (min(abs(f-c) for c in cand)*1e3 <= TOL_KHZ) if cand else False
b['near_turbo'] = b.FREQ_MHZ.map(near_turbo)
only = b[(~b.near_turbo) & (b.FLAG.fillna("")=="") & (b.WIDTH > 20)]
print("drifting, wide, NOT near any turboSETI hit: %d" % len(only))
print("  -> candidates for 'broad signals the narrowband search missed',")
print("     BUT on this RFI-heavy band most will be broadband RFI. The dual-site")
print("     coincidence step is what separates the two; do not claim detections here.")
print("\ntop 15 such candidates by SNR:")
cols = ['FREQ_MHZ','DR_HZ_S','WIDTH','BANK_SNR','STANDARD_SNR']
print(only.sort_values('BANK_SNR', ascending=False)[cols].head(15).to_string(index=False))
