#!/usr/bin/env python3
# VERSION_TAG: verify-banks-v1
"""
INDEPENDENT verification of the bank comparison.

(1) Recomputes SNR50 from the raw per-frame CSVs with a from-scratch estimator
    (IRLS logistic + a model-free non-parametric estimate) and compares against the
    values run_highdrift.py wrote. Agreement validates both; disagreement localises a bug.
(2) Runs the PAIRED bank-vs-bank test, which is the statistically correct comparison and
    has NOT been done before. The banks share identical noise frames, so resampling the
    SAME frames for both banks cancels the shared noise and is far more sensitive than
    comparing two independent per-bank CIs.

NOTE on the earlier reading of the CIs: the ci_lo/ci_hi columns in *_thresholds.csv are
95% intervals. Overlapping 95% CIs do NOT establish "no difference" -- only a CI on the
DIFFERENCE can do that. That is what (2) provides.
"""
import sys, itertools
import numpy as np, pandas as pd

RES = '/home/lowryn/bliss-project/results/'
TAGS = ['current', 'sparse', 'dense', 'gapfill']
WIDTHS = [20, 90, 150, 220, 300]
KEY = ['width', 'drift', 'snr', 'rep']


# ---------- independent estimators (written from spec, not copied) ----------
def _irls(x, y, iters=200):
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(iters):
        eta = np.clip(X @ b, -500, 500)
        p = 1/(1+np.exp(-eta)); W = np.maximum(p*(1-p), 1e-12)
        z = eta + (y-p)/W
        A = X.T @ (W[:, None]*X) + 1e-8*np.eye(2)
        try: nb = np.linalg.solve(A, X.T @ (W*z))
        except np.linalg.LinAlgError: return np.nan, np.nan
        if not np.all(np.isfinite(nb)): return np.nan, np.nan
        if np.max(np.abs(nb-b)) < 1e-10: b = nb; break
        b = nb
    return b[0], b[1]

def snr50(snr, hit):
    snr = np.asarray(snr, float); hit = np.asarray(hit, float)
    if hit.min() == hit.max(): return np.nan
    b0, b1 = _irls(np.log10(snr), hit)
    if not np.isfinite(b1) or abs(b1) < 1e-12 or b1 <= 0: return np.nan
    return float(10**(-b0/b1))

def snr50_np(snr, hit):
    snr = np.asarray(snr, float); hit = np.asarray(hit, float)
    lv = np.array(sorted(set(snr.tolist())), float)
    rt = np.array([hit[snr == s].mean() for s in lv])
    if rt.max() < 0.5 or rt.min() > 0.5: return np.nan
    c = None
    for i in range(len(lv)-1):
        if rt[i] < 0.5 <= rt[i+1]: c = i
    if c is None: return float(lv[np.argmax(rt >= 0.5)])
    t = (0.5-rt[c])/(rt[c+1]-rt[c]) if rt[c+1] != rt[c] else 0.0
    return float(10**(np.log10(lv[c]) + t*(np.log10(lv[c+1])-np.log10(lv[c]))))


def load(tag, w):
    d = pd.read_csv(RES+'highdrift_bank_m_%s_w%d.csv' % (tag, w))
    n = pd.read_csv(RES+'highdrift_bank_m_%s_w%d_noise.csv' % (tag, w))
    return d.sort_values(KEY).reset_index(drop=True), n


# ============================ (1) CROSS-CHECK ============================
print("="*78)
print("(1) INDEPENDENT RECOMPUTE vs run_highdrift.py's own numbers")
print("="*78)
print("  %-9s %6s | %9s %9s %9s | %8s" %
      ("bank", "width", "theirs", "mine(fit)", "mine(np)", "d%"))
worst = 0.0
for w in WIDTHS:
    for t in TAGS:
        try:
            d, n = load(t, w)
            th = pd.read_csv(RES+'highdrift_bank_m_%s_w%d_thresholds.csv' % (t, w))
        except Exception as e:
            print("  %-9s %6d | MISSING (%s)" % (t, w, type(e).__name__)); continue
        floor = np.percentile(n.bank.values, 95)
        hit = (d.bank.values >= floor).astype(float)
        mine, mnp = snr50(d.snr.values, hit), snr50_np(d.snr.values, hit)
        b = th[th.detector == 'bank']
        theirs = float(b.snr50.values[0]) if len(b) else np.nan
        dp = abs(mine-theirs)/theirs*100 if np.isfinite(mine) and np.isfinite(theirs) else np.nan
        if np.isfinite(dp): worst = max(worst, dp)
        print("  %-9s %6d | %9.1f %9.1f %9.1f | %7.1f%%" % (t, w, theirs, mine, mnp, dp))
print("\n  worst disagreement between the two implementations: %.1f%%" % worst)
print("  (a few %% is optimiser noise; >10%% would indicate a real bug)")

# ======================= (2) PAIRED BANK COMPARISON =======================
print("\n"+"="*78)
print("(2) PAIRED bank-vs-bank test  [the statistically correct comparison]")
print("="*78)
print("  Resamples the SAME frames for both banks, so shared noise cancels.")
print("  Reports the ratio bankB/bankA with a 95% CI. If the CI excludes 1.0,")
print("  the difference is real. 'n.s.' = not significant.\n")
for w in WIDTHS:
    print("  --- width %d ---" % w)
    data = {}
    for t in TAGS:
        try:
            d, n = load(t, w)
            data[t] = (d, np.percentile(n.bank.values, 95))
        except Exception:
            pass
    for a, b in itertools.combinations([t for t in TAGS if t in data], 2):
        da, fa = data[a]; db, fb = data[b]
        m = da[KEY+['bank']].merge(db[KEY+['bank']], on=KEY, suffixes=('_a', '_b'))
        if len(m) == 0:
            print("    %-9s vs %-9s : no common frames" % (a, b)); continue
        ha = (m.bank_a.values >= fa).astype(float)
        hb = (m.bank_b.values >= fb).astype(float)
        s = m.snr.values.astype(float)
        r0 = snr50(s, ha); r1 = snr50(s, hb)
        if not (np.isfinite(r0) and np.isfinite(r1)):
            print("    %-9s vs %-9s : fit failed" % (a, b)); continue
        rng = np.random.default_rng(0); N = len(s); rat = []
        for _ in range(2000):
            i = rng.integers(0, N, N)                 # SAME frames for both banks
            x, y = snr50(s[i], ha[i]), snr50(s[i], hb[i])
            if np.isfinite(x) and np.isfinite(y) and x > 0: rat.append(y/x)
        if len(rat) < 100:
            print("    %-9s vs %-9s : bootstrap failed" % (a, b)); continue
        lo, hi = np.percentile(rat, [2.5, 97.5])
        sig = "SIGNIFICANT" if (lo > 1.0 or hi < 1.0) else "n.s."
        print("    %-9s vs %-9s : %6.1f -> %6.1f  ratio %.3f  CI[%.3f,%.3f]  %s"
              % (a, b, r0, r1, r1/r0, lo, hi, sig))
