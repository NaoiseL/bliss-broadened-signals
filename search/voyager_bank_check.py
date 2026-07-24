#!/usr/bin/env python3
"""
voyager_bank_check.py  —  run the matched-filter BANK at the real Voyager carrier.

Builds on voyager_recon_sliced.py (which PASSED: standard BLISS detects the carrier
and the plane extraction reproduces the hit SNR to 0.000%). Here we run the 7-template
bank in a window around the carrier and confirm it locks onto the REAL signal.

What to expect (this is the real-data analog of the synthetic width-1 control):
the Voyager carrier is NARROWBAND (a tone, ~1 channel, plus sidebands). A narrowband
signal has no wings to reclaim, so the matched bank should:
  - respond at the carrier (not vanish),
  - be WON by the narrowest template (width 1 or 3),
  - give a bank SNR ~= the standard hit SNR (ratio ~1, NOT a big gain).
A ratio >> 1 on this narrowband signal would mean the bank is inflating -> red flag.
Ratio ~1 with a narrow template winning = the bank behaves correctly on real data.

Reuses render_kernel + fftconv_rows from matched_filter_prototype.py / run_multisignal_v2.py.

Run (bliss-build env; single pasteable lines):
    tmux new -s voybank bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python voyager_bank_check.py ~/bliss-project/data/voyager/<file>.h5 2>&1 | tee ~/bliss-project/results/voyager_bank_log.txt
"""
import argparse
import sys

from astropy import units as u
import setigen as stg
import numpy as np

try:
    import blissdedrift as bliss
except Exception as e:
    sys.exit(f"could not import blissdedrift ({e}); is the bliss-build env active?")
try:
    import cupy as cp
    HAVE_CUPY = True
except Exception:
    cp = None
    HAVE_CUPY = False

CARRIER_MHZ   = 8419.54
CARRIER_DRIFT = -0.39
ROLLOFF       = 0.2
SNR_THRESHOLD = 8.0
DRIFT_LOW, DRIFT_HIGH = -2.5, 2.5
FPC_CANDIDATES = [8192, 16384, 32768, 65536, 131072]
BANK_WIDTHS = [1, 3, 8, 20, 50, 120, 300]
BANK_PAD = 64
BOX_W, BOX_DR = 50, 2

# kernel rendering constants (match the synthetic bank exactly; DF matches Voyager foff)
K_FCHANS = 262144
DF = 2.7939677 * u.Hz
DT = 18.253611 * u.s
FCH1 = 1500 * u.MHz
K_CENTER = K_FCHANS // 2


def choose_fpc(nchans, car_fine):
    best, best_score = None, 1e9
    for fpc in FPC_CANDIDATES:
        if nchans % fpc:
            continue
        idx = car_fine // fpc
        frac = (car_fine - idx * fpc) / fpc
        if 0.2 < frac < 0.8 and abs(frac - 0.5) < best_score:
            best, best_score = fpc, abs(frac - 0.5)
    return best


def render_kernel(width):
    """Unit-L2 Lorentzian kernel, cropped to ~8x effective width (verbatim logic
    from matched_filter_prototype.py). Returns (kernel, eff_width)."""
    fr = stg.Frame(fchans=K_FCHANS, tchans=1, df=DF, dt=DT, fch1=FCH1)
    fr.add_noise(x_mean=0.0, noise_type='chi2')
    fr.add_signal(stg.constant_path(f_start=fr.get_frequency(K_CENTER), drift_rate=0*u.Hz/u.s),
                  stg.constant_t_profile(level=1.0),
                  stg.lorentzian_f_profile(width=width*DF.value*u.Hz),
                  stg.constant_bp_profile(level=1), doppler_smearing=False)
    p = np.asarray(fr.get_data(), dtype=np.float64)[0]
    p = p - np.median(p); p[p < 0] = 0.0
    eff = 1.0 / ((p / p.sum())**2).sum()
    half = int(min(16384, max(32, round(8 * eff))))
    k = p[K_CENTER-half: K_CENTER+half+1].copy()
    k /= np.sqrt((k**2).sum())          # unit L2 -> preserves noise std
    return k, eff


def fftconv_rows(sub, k, xp):
    r, w = sub.shape; K = k.size; n = 1
    while n < w + K - 1: n *= 2
    F = xp.fft.rfft(sub, n=n, axis=1); Fk = xp.fft.rfft(k, n=n)
    full = xp.fft.irfft(F * Fk[None, :], n=n, axis=1); s = (K - 1) // 2
    return full[:, s:s + w]


def get_any(obj, name, default=None):
    try:
        v = getattr(obj, name); return v() if callable(v) else v
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--carrier", type=float, default=CARRIER_MHZ)
    ap.add_argument("--fpc", type=int, default=0)
    args = ap.parse_args()
    device = "cuda:0" if HAVE_CUPY else "cpu"
    xp = cp if HAVE_CUPY else np

    meta = bliss.scan(args.h5)
    fch1_full = float(meta.fch1); foff = float(meta.foff); nchans = int(meta.nchans)
    car_fine = int(round((args.carrier - fch1_full) / foff))
    fpc = args.fpc or choose_fpc(nchans, car_fine)
    if not fpc:
        sys.exit(f"no channelization centres the carrier (car_fine={car_fine}); pass --fpc")

    print(f"# voyager_bank_check  device={device}  backend={'CuPy' if HAVE_CUPY else 'NumPy'}")
    print(f"# carrier {args.carrier} MHz  FPC={fpc}  bank widths {BANK_WIDTHS}")

    sc = bliss.scan(args.h5, fpc)
    idx = sc.get_coarse_channel_with_frequency(args.carrier)
    sc = sc.slice_scan_channels(idx, 1)
    sc.set_device(device)
    sc = bliss.flaggers.flag_filter_rolloff(sc, ROLLOFF)
    no = bliss.estimators.noise_power_estimate_options()
    no.masked_estimate = True
    no.estimator_method = bliss.estimators.noise_power_estimator.stddev
    sc = bliss.estimators.estimate_noise_power(sc, no)
    io = bliss.integrate_drifts_options()
    io.desmear = True; io.low_rate_Hz_per_sec = DRIFT_LOW; io.high_rate_Hz_per_sec = DRIFT_HIGH
    sc = bliss.drift_search.integrate_drifts(sc, io)
    ho = bliss.drift_search.hit_search_options(); ho.snr_threshold = SNR_THRESHOLD
    sc = bliss.drift_search.hit_search(sc, ho)

    cc = sc.read_coarse_channel(0)
    hits = list(getattr(cc, "hits", []) or [])
    fdp = cc.integrated_drift_plane()
    info = fdp.drift_rate_info()
    dsm = np.array([r.desmeared_bins for r in info], dtype=np.float64)
    drate = np.array([r.drift_rate_Hz_per_sec for r in info], dtype=np.float64)
    mu = float(cc.noise_estimate.noise_floor); npow = float(cc.noise_estimate.noise_power)
    try: L = int(cc.data.shape[0])
    except Exception: L = 16
    fch1 = float(cc.fch1); foff = float(cc.foff)

    if not hits:
        print("NO HITS — cannot locate carrier; check --carrier/--fpc."); return

    def d(h): return get_any(h, "drift_rate_Hz_per_sec", float("nan"))
    def s(h): return get_any(h, "snr", float("nan"))
    def f(h): return get_any(h, "start_freq_MHz", float("nan"))
    carrier_hit = max([h for h in hits if abs(d(h) or 0) > 0.1] or hits,
                      key=lambda h: (s(h) or -1e9))
    cf, cd, cs = f(carrier_hit), d(carrier_hit), s(carrier_hit)

    # plane on device (mirror run_multisignal_v2)
    if HAVE_CUPY:
        _b = fdp.integrated_drifts
        try: plane = cp.from_dlpack(_b)
        except Exception: plane = cp.from_dlpack(_b.__dlpack__())
    else:
        plane = np.array(np.from_dlpack(fdp.integrated_drifts), copy=True)
    nchan = plane.shape[1]
    sig = npow / np.sqrt(L * dsm)                       # per drift row
    sig_x = cp.asarray(sig, dtype=cp.float32) if HAVE_CUPY else sig

    # carrier location in the plane
    ci = get_any(carrier_hit, "start_freq_index", None)
    ri = get_any(carrier_hit, "rate_index", None)
    if not (isinstance(ci, (int, np.integer)) and 0 <= ci < nchan):
        ci = int(round((cf - fch1) / foff))
    if not (isinstance(ri, (int, np.integer)) and 0 <= ri < plane.shape[0]):
        ri = int(np.argmin(np.abs(drate - cd)))
    ci = int(np.clip(ci, 0, nchan - 1)); ri = int(np.clip(ri, 0, plane.shape[0] - 1))

    def box_max(snr2d, center_col):
        r0, r1 = max(0, ri - BOX_DR), ri + BOX_DR + 1
        c0, c1 = max(0, center_col - BOX_W), center_col + BOX_W + 1
        b = snr2d[r0:r1, c0:c1]
        return float(cp.asnumpy(b.max()) if HAVE_CUPY else b.max())

    # standard (no kernel) at the carrier
    std_snr = box_max((plane.astype(xp.float32) - mu) / sig_x[:, None], ci)

    # bank
    print(f"\n## bank response at carrier ({cf:.6f} MHz, drift {cd:+.4f}, chan {ci}, rate {ri})")
    print(f"   {'width':>6} {'eff':>7} {'klen':>7} {'bankSNR':>9}")
    best_w, best_snr = None, -np.inf
    for w in BANK_WIDTHS:
        k, eff = render_kernel(w)
        kx = cp.asarray(k, dtype=cp.float32) if HAVE_CUPY else k
        HW = k.size // 2 + BANK_PAD
        lo, hi = max(0, ci - HW), min(nchan, ci + HW)
        window = plane[:, lo:hi].astype(xp.float32) - mu
        conv = fftconv_rows(window, kx, xp)
        snr = conv / sig_x[:, None]
        resp = box_max(snr, ci - lo)                    # carrier sits at column (ci-lo)
        print(f"   {w:>6} {eff:>7.1f} {k.size:>7} {resp:>9.2f}")
        if resp > best_snr:
            best_snr, best_w = resp, w
    if HAVE_CUPY:
        cp.get_default_memory_pool().free_all_blocks()

    ratio = best_snr / std_snr if std_snr else float("nan")
    print(f"\n## verdict")
    print(f"   standard (plane-peak) SNR : {std_snr:.2f}")
    print(f"   bank best SNR             : {best_snr:.2f}   (won by width {best_w})")
    print(f"   ratio bank/standard       : {ratio:.3f}")
    narrow_win = best_w in (1, 3)
    no_inflation = ratio < 1.3
    if narrow_win and no_inflation:
        print("   => PASS: bank locks onto the real carrier, picks a narrow template,")
        print("            and does NOT inflate (ratio ~1) — correct on a narrowband signal.")
    elif not narrow_win:
        print(f"   => CHECK: a wide template (w{best_w}) won on a narrowband carrier — unexpected.")
    else:
        print(f"   => CHECK: ratio {ratio:.2f} > 1.3 on a narrowband signal suggests inflation.")
    print("\n# done.")


if __name__ == "__main__":
    main()
