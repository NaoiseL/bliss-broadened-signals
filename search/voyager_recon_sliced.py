#!/usr/bin/env python3
"""
voyager_recon_sliced.py  —  FAST Voyager sanity + extraction gate.

Same two goals as voyager_recon.py, but instead of dedrifting all 1,048,576
channels on one CPU core (minutes), it re-channelizes the file so the carrier
sits in a small coarse channel, slices to just that channel, and runs on the
GPU. Result in seconds.

Why this is valid: slice_scan_channels offsets into the file (verified in
scan.cpp: _coarse_channel_offset += start_channel), so we genuinely read only
the carrier's band. Noise is estimated locally over that band and the extraction
gate is self-consistent within the run (reconstruction vs BLISS hit on the SAME
plane), which is exactly what the gate tests.

What the first full-band run established:
  - GUPPI DC spike at the exact centre channel (zero drift, enormous SNR) -- an
    artifact, excluded from carrier ID by requiring |drift| > 0.1.
  - Voyager carrier ~8419.5427 MHz, drift ~-0.367 Hz/s, SNR ~136, with two
    sidebands at +/-22.5 kHz. So CARRIER default is 8419.54, not 8419.3.

Run (bliss-build env; single pasteable lines):
    tmux new -s voyslice bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python voyager_recon_sliced.py ~/bliss-project/data/voyager/<file>.h5 2>&1 | tee ~/bliss-project/results/voyager_slice_log.txt
"""
import argparse
import sys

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

CARRIER_MHZ   = 8419.54    # Voyager-1 carrier (measured in the full-band run)
CARRIER_DRIFT = -0.39      # Hz/s, approx known
ROLLOFF       = 0.2
SNR_THRESHOLD = 8.0
DRIFT_LOW     = -2.5
DRIFT_HIGH    = 2.5
# candidate fine-channels-per-coarse (all divide 2^20); auto-pick centres carrier
FPC_CANDIDATES = [8192, 16384, 32768, 65536, 131072]


def choose_fpc(nchans, car_fine):
    """Pick the channelization that lands the carrier nearest the centre of its
    coarse channel (and safely inside the clean 60%)."""
    best, best_score = None, 1e9
    for fpc in FPC_CANDIDATES:
        if nchans % fpc:
            continue
        idx = car_fine // fpc
        frac = (car_fine - idx * fpc) / fpc
        if not (0.2 < frac < 0.8):          # would fall in a flagged edge
            continue
        score = abs(frac - 0.5)
        if score < best_score:
            best, best_score = fpc, score
    return best


def plane_to_host(bland):
    if HAVE_CUPY:
        try:
            p = cp.from_dlpack(bland)
        except Exception:
            p = cp.from_dlpack(bland.__dlpack__())
        return cp.asnumpy(p)
    try:
        return np.array(np.from_dlpack(bland), copy=True)
    except Exception:
        return np.array(bland, copy=True)


def get_any(obj, name, default=None):
    try:
        v = getattr(obj, name)
        return v() if callable(v) else v
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--carrier", type=float, default=CARRIER_MHZ)
    ap.add_argument("--fpc", type=int, default=0, help="force fine-channels-per-coarse")
    args = ap.parse_args()
    device = "cuda:0" if HAVE_CUPY else "cpu"

    # --- metadata + FPC choice ---
    meta = bliss.scan(args.h5)
    fch1_full = float(meta.fch1); foff = float(meta.foff); nchans = int(meta.nchans)
    car_fine = int(round((args.carrier - fch1_full) / foff))
    fpc = args.fpc or choose_fpc(nchans, car_fine)
    if not fpc:
        sys.exit(f"no candidate channelization centres the carrier (car_fine={car_fine}); "
                 f"pass --fpc explicitly")
    print(f"# voyager_recon_sliced  device={device}  backend={'CuPy' if HAVE_CUPY else 'NumPy'}")
    print(f"# carrier {args.carrier} MHz -> fine channel ~{car_fine}; "
          f"FPC={fpc}, position in coarse chan = {(car_fine % fpc)/fpc:.3f}")

    # --- slice to the carrier's coarse channel ---
    sc = bliss.scan(args.h5, fpc)
    idx = sc.get_coarse_channel_with_frequency(args.carrier)
    sc = sc.slice_scan_channels(idx, 1)
    sc.set_device(device)
    print(f"# sliced to coarse channel {idx} of {nchans // fpc}  "
          f"({fpc} fine channels, {fpc*abs(foff)*1e3:.1f} kHz wide)")

    # --- standard pipeline ---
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
    P = plane_to_host(fdp.integrated_drifts)
    info = fdp.drift_rate_info()
    dsm = np.array([r.desmeared_bins for r in info], dtype=np.float64)
    drate = np.array([r.drift_rate_Hz_per_sec for r in info], dtype=np.float64)
    mu = float(cc.noise_estimate.noise_floor); npow = float(cc.noise_estimate.noise_power)
    try:
        L = int(cc.data.shape[0])
    except Exception:
        L = 16
    fch1 = float(cc.fch1); foff = float(cc.foff)

    print(f"\n## plane {P.shape}  L={L}  mu={mu:.4f}  sigma={npow:.4f}  "
          f"desmear[{dsm.min():.0f},{dsm.max():.0f}]")
    print(f"## standard BLISS search: {len(hits)} hit(s) above SNR {SNR_THRESHOLD}")
    if not hits:
        print("   NO HITS in the sliced window — check --carrier / --fpc.")
        return

    def d(h):  return get_any(h, "drift_rate_Hz_per_sec", float("nan"))
    def s(h):  return get_any(h, "snr", float("nan"))
    def f(h):  return get_any(h, "start_freq_MHz", float("nan"))

    for h in sorted(hits, key=lambda h: -(s(h) or -1e9)):
        print(f"   {f(h):14.6f} MHz   drift {d(h):+.4f}   SNR {s(h):9.2f}")

    # carrier = brightest DRIFTING hit (so the zero-drift DC spike can't win)
    drifting = [h for h in hits if abs(d(h) or 0) > 0.1]
    carrier_hit = max(drifting or hits, key=lambda h: (s(h) or -1e9))
    cf, cd, cs = f(carrier_hit), d(carrier_hit), s(carrier_hit)
    print("\n## carrier confirmation")
    print(f"   carrier: {cf:.6f} MHz, drift {cd:+.4f} Hz/s (expected ~{CARRIER_DRIFT}), SNR {cs:.2f}")
    print(f"   => {'DETECTED' if cs and cs >= SNR_THRESHOLD else 'NOT detected'} by standard BLISS")

    # --- extraction gate at the carrier's own location ---
    sigma_eff = npow / np.sqrt(L * dsm)
    snr_plane = (P - mu) / sigma_eff[:, None]
    nchan = P.shape[1]
    ci = get_any(carrier_hit, "start_freq_index", None)
    ri = get_any(carrier_hit, "rate_index", None)
    if not (isinstance(ci, (int, np.integer)) and 0 <= ci < nchan):
        ci = int(round((cf - fch1) / foff))
    if not (isinstance(ri, (int, np.integer)) and 0 <= ri < P.shape[0]):
        ri = int(np.argmin(np.abs(drate - cd)))
    ci = int(np.clip(ci, 0, nchan - 1)); ri = int(np.clip(ri, 0, P.shape[0] - 1))
    W, DR = 50, 2
    box = snr_plane[max(0, ri-DR):ri+DR+1, max(0, ci-W):ci+W+1]
    recon = float(np.nanmax(box))
    print("\n## extraction gate")
    print(f"   BLISS hit SNR {cs:.2f}  vs  reconstructed {recon:.2f}")
    rel = abs(recon - cs) / cs if cs else float("nan")
    ok = rel < 0.02
    print(f"   => |Δ|/SNR = {rel:.3%}  "
          f"({'PASS — plane we hand the bank == what BLISS searches' if ok else 'CHECK'})")
    if not ok:
        print("      constant factor -> mu/sigma convention; location -> channel/rate mapping")
    print("\n# done.")


if __name__ == "__main__":
    main()
