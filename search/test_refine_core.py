import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("bhf", "blind_hit_finder.py")
bhf = importlib.util.module_from_spec(spec); spec.loader.exec_module(bhf)

rng = np.random.default_rng(0)
n_drift, n_chan = 9, 40000
drates = np.linspace(-0.2, 0.2, n_drift)
mu = 5.0
sigma = np.full(n_drift, 1.0)

# --- Lorentzian-ish kernels like the real bank (unit-L2), a few widths ---
def lor_kernel(fwhm, support):
    x = np.arange(-support, support+1)
    p = 1.0/(1.0+(2.0*x/fwhm)**2)   # Lorentzian
    p = p/np.sqrt((p**2).sum())
    return p.astype(np.float32)
BANK = {1:1, 3:3, 8:8, 20:20, 50:50, 120:120, 300:300}
kernels = {}; eff_by_width={}
for w,fwhm in BANK.items():
    support = int(min(16384, max(32, round(8*fwhm))))   # mirror render_kernel's 8*eff
    kernels[w]=lor_kernel(fwhm, support)
    p=kernels[w].astype(np.float64); eff_by_width[w]=1.0/((p/p.sum())**2).sum() if p.sum()>0 else float(w)
print("kernel sizes:", {w:kernels[w].size for w in kernels})

# --- build a plane: at drift row 4 (drift 0) put a WIDE (w~120) signal at ch 20000,
#     and a NARROW bright neighbour at ch 20450 (450 ch away -> would collapse v2 window) ---
plane = np.full((n_drift, n_chan), mu, dtype=np.float32)
di_true = 4
# wide signal: add a broad lorentzian bump
xb = np.arange(n_chan)
wide = 40.0/(1.0+((xb-20000)/60.0)**2)      # FWHM ~120 ch, peak 40
narrow = 60.0*np.exp(-0.5*((xb-20450)/1.5)**2)  # near-delta neighbour, peak 60
plane[di_true] += wide + narrow

# two seed candidates (as NMS would hand over): the wide one and the neighbour
cands = [dict(drift_idx=4, chan=20000, snr=30.0, width=20, R=300,
              freq_MHz=0.0, drift=0.0, flag=""),
         dict(drift_idx=4, chan=20450, snr=50.0, width=1, R=300,
              freq_MHz=0.0, drift=0.0, flag="")]

out = bhf.refine_candidates(plane, sigma, mu, kernels, cands, drates,
                            fch1=100.0, foff=1e-6, xp=np, half=400)
for c in out:
    print(f"chan={c['chan']:6d} width={c['width']:4d} snr={c['snr']:8.2f} "
          f"skipped='{c['templates_skipped']}' std_snr={c.get('standard_snr'):.2f}")

wide_c = [c for c in out if abs(c['chan']-20000)<400][0]
assert wide_c['width'] >= 50, f"FAIL: wide signal tagged w{wide_c['width']} (v2 bug reproduced)"
assert wide_c['templates_skipped']=="" , f"FAIL: templates skipped: {wide_c['templates_skipped']}"
print("\nPASS: wide signal near a close neighbour is tagged wide, no templates skipped.")

# --- edge test: candidate near channel 0 (window must pad, not crash) ---
plane2 = np.full((n_drift, n_chan), mu, dtype=np.float32)
plane2[4] += 40.0/(1.0+((np.arange(n_chan)-150)/60.0)**2)   # wide signal at ch 150 (near edge)
cands2 = [dict(drift_idx=4, chan=150, snr=30.0, width=20, R=300, freq_MHz=0.0, drift=0.0, flag="")]
out2 = bhf.refine_candidates(plane2, sigma, mu, kernels, cands2, drates, 100.0, 1e-6, xp=np, half=400)
c=out2[0]
print(f"edge: chan={c['chan']} width={c['width']} snr={c['snr']:.2f} skipped='{c['templates_skipped']}'")
assert 0 <= c['chan'] < n_chan and c['width']>=50
print("PASS: near-edge candidate handled (padded), tagged wide, no crash.")
