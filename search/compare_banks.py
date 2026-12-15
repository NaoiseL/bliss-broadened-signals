#!/usr/bin/env python3
# VERSION_TAG: compare-banks-v1
"""
Compare template banks from the bank-efficiency test (report item ii).

Reads one or more highdrift_bank_<tag>.csv files produced by
  run_highdrift.py --bank-widths ... --bank-tag <tag>
and reports, per bank, the three axes that matter:

  1. DETECTION GAIN   - floor-relative: how much lower the bank's detection
                        threshold is than the standard search's, per injected
                        width. This is the real sensitivity measure (NOT the raw
                        response ratio). Higher = better.
  2. WIDTH-TAG ACCURACY - how close the winning template (best_width) is to the
                        true injected width. This is the flagger's value-add:
                        a finer bank tags width better. Reported as the median
                        |log2(best_width / injected_width)| - 0 = perfect, larger
                        = coarser tagging.
  3. COST             - mean bank_secs per frame (wall-clock of the bank
                        convolution loop). Scales with number of templates.

Usage:
  python compare_banks.py results/highdrift_bank_*.csv
  (each file's noise CSV, highdrift_bank_<tag>_noise.csv, must sit alongside it)
"""
import sys, os, glob
import numpy as np, pandas as pd

FLOOR_PCT = 95.0

def thr(sub, col, floor):
    """Lowest injected SNR at which the median response clears the floor."""
    g = sub.groupby("snr")[col].median()
    ok = g[g >= floor]
    return float(ok.index.min()) if len(ok) else np.nan

def analyse(csv):
    tag = os.path.basename(csv).replace("highdrift_bank_", "").replace(".csv", "")
    ncsv = csv.replace(".csv", "_noise.csv")
    d = pd.read_csv(csv)
    if not os.path.exists(ncsv):
        print(f"[{tag}] no noise file {ncsv} - skipping floor-relative gain")
        bfloor = sfloor = np.nan
    else:
        nf = pd.read_csv(ncsv)
        bfloor = float(np.percentile(nf.bank, FLOOR_PCT))
        sfloor = float(np.percentile(nf.standard, FLOOR_PCT))

    # per injected width: gain = std_threshold / bank_threshold  (>1 = bank wins)
    gains = {}
    for w, sub in d.groupby("width"):
        bt = thr(sub, "bank", bfloor); st = thr(sub, "standard", sfloor)
        if bt and st and not np.isnan(bt) and not np.isnan(st):
            gains[int(w)] = st / bt
    mean_gain = np.nanmean(list(gains.values())) if gains else np.nan

    # width-tag accuracy: |log2(best_width / injected width)|, median over frames
    # (only where a nonzero best_width was recorded)
    dd = d[(d.best_width > 0) & (d.width > 0)].copy()
    dd["werr"] = np.abs(np.log2(dd.best_width / dd.width))
    width_err = float(dd.werr.median()) if len(dd) else np.nan

    # cost: mean bank convolution wall-time per frame
    cost = float(d.bank_secs.mean()) if "bank_secs" in d.columns else np.nan
    ntempl = None
    # infer template count from the bank env if embedded, else from best_width variety
    return dict(tag=tag, mean_gain=mean_gain, width_err=width_err,
                cost_s=cost, per_width_gain=gains, nframes=len(d))

def main():
    files = []
    for a in sys.argv[1:]:
        files.extend(sorted(glob.glob(a)))
    files = [f for f in files if "_noise" not in f and "_thresholds" not in f]
    if not files:
        sys.exit("usage: python compare_banks.py results/highdrift_bank_*.csv")

    rows = [analyse(f) for f in files]
    print("\n=== BANK EFFICIENCY COMPARISON ===")
    print(f"{'bank':<14}{'mean gain':>10}{'width err':>11}{'cost s/frame':>14}"
          f"{'frames':>8}")
    print(f"{'':14}{'(>1 wins)':>10}{'(0=perfect)':>11}{'(lower=faster)':>14}")
    print("-"*57)
    for r in sorted(rows, key=lambda x: -(x['mean_gain'] if not np.isnan(x['mean_gain']) else -9)):
        print(f"{r['tag']:<14}{r['mean_gain']:>10.2f}{r['width_err']:>11.2f}"
              f"{r['cost_s']:>14.3f}{r['nframes']:>8d}")

    print("\n=== per-injected-width detection gain ===")
    allw = sorted({w for r in rows for w in r['per_width_gain']})
    hdr = "bank".ljust(14) + "".join(f"w{w:>6}" for w in allw)
    print(hdr); print("-"*len(hdr))
    for r in rows:
        line = r['tag'].ljust(14)
        for w in allw:
            g = r['per_width_gain'].get(w)
            line += (f"{g:>7.2f}" if g is not None else f"{'-':>7}")
        print(line)

    print("\nReading it: a good bank has HIGH mean gain, LOW width err, LOW cost.")
    print("Denser banks usually improve width err at higher cost; the question is")
    print("whether the gain/accuracy gain is worth the compute for large datasets.")

if __name__ == "__main__":
    main()
