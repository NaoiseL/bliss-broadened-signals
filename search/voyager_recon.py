#!/usr/bin/env python
"""
voyager_recon.py  —  Step-0 Voyager sanity check on REAL data.

Two goals, neither of which needs the matched-filter bank code:
  (1) Does the STANDARD BLISS search detect the Voyager-1 carrier in a real .h5?
  (2) EXTRACTION GATE on real data: does the drift plane we read through the
      Python bindings, reconstructed by hand, reproduce BLISS's own hit SNR?
      (Validated on synthetic frames in the prototype; never re-asserted on real
      data. This is the one outstanding assumption before trusting the bank on .h5.)

The bank-at-the-carrier check (goal 3) is a separate script — it reuses the
validated unit-L2 kernel / FFT-conv helpers from matched_filter_prototype.py.

Runs in the `bliss-build` env on blc00:
    bash                       # default shell is sh; source needs bash
    source ~/setup_bliss.sh
    python voyager_recon.py /path/to/voyager_ON.h5

Defaults to CPU for this one-coarse-channel sanity pass, which sidesteps the
device->host dlpack/CuPy deadlock entirely. Use --gpu only if you want it.

This is a RECON script: it is deliberately defensive and prints a lot. Its first
job is to tell us the ground truth of the file and the API on THIS build. If a
line about the plane/hit access mismatches, the header + hit dump above it still
give us everything we need to fix it in one pass.
"""
import argparse
import sys

import numpy as np

try:
    import blissdedrift as bliss
except Exception as e:
    sys.exit(f"could not import blissdedrift ({e}); is the bliss-build env active?")

# --- Voyager-1 carrier, known (corrected values from the handoff) -------------
CARRIER_MHZ   = 8419.3     # approximate known carrier frequency
CARRIER_DRIFT = -0.39      # approximate known drift rate, Hz/s
# --- standing search options (match the synthetic runs) -----------------------
ROLLOFF       = 0.2
SNR_THRESH    = 8.0
DRIFT_LOW     = -2.5
DRIFT_HIGH    = 2.5
DESMEAR       = True


def to_numpy(a):
    """bland/host ndarray -> numpy. CPU path only (we force CPU for the sanity run)."""
    try:
        return np.asarray(np.from_dlpack(a))
    except Exception:
        try:
            return np.asarray(np.from_dlpack(a.__dlpack__()))
        except Exception as e:
            raise RuntimeError(
                f"plane->numpy failed ({e}). If running with --gpu the plane is a "
                f"device array; drop --gpu for the sanity pass or add a cupy path."
            )


def get_any(obj, name, default="<n/a>"):
    try:
        v = getattr(obj, name)
        return v() if callable(v) else v
    except Exception:
        return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5", help="a Voyager .h5 (an ON scan that contains the carrier)")
    ap.add_argument("--gpu", action="store_true",
                    help="run on CUDA (default: CPU, recommended for this pass)")
    ap.add_argument("--carrier", type=float, default=CARRIER_MHZ,
                    help=f"expected carrier MHz (default {CARRIER_MHZ})")
    ap.add_argument("--fcpc", type=int, default=0,
                    help="fine_channels_per_coarse (0 = file native; leave default "
                         "for the single-coarse Voyager fine-res file)")
    args = ap.parse_args()
    dev = "cuda" if args.gpu else "cpu"

    print(f"# voyager_recon  file={args.h5}  device={dev}")
    print("#" + "=" * 70)

    # ---- read + set device --------------------------------------------------
    sc = bliss.scan(args.h5, args.fcpc) if args.fcpc else bliss.scan(args.h5)
    try:
        sc.set_device(dev)
    except Exception as e:
        print(f"  set_device({dev}) failed, continuing on default device: {e}")

    print("## header")
    for p in ["source_name", "num_coarse_channels", "fch1", "foff", "tsamp",
              "tstart", "nchans", "nbits", "telescope_id"]:
        print(f"   {p:22s} = {get_any(sc, p)}")
    fch1 = get_any(sc, "fch1", None)
    foff = get_any(sc, "foff", None)
    ncc  = get_any(sc, "num_coarse_channels", 1)
    if isinstance(ncc, int) and ncc > 1:
        print(f"   NOTE: {ncc} coarse channels — hit_search runs them all; that is "
              f"fine for a sanity run but slower. The single-coarse Voyager file has 1.")

    # ---- standard pipeline (lazy transforms, then search) -------------------
    print("\n## standard BLISS search")
    sc = bliss.flaggers.flag_filter_rolloff(sc, ROLLOFF)

    nopts = bliss.estimators.noise_power_estimate_options()
    try:
        nopts.estimator_method = bliss.estimators.noise_power_estimator.stddev
        nopts.masked_estimate = True          # use the flagger mask (nothing masks signal)
    except Exception:
        pass
    sc = bliss.estimators.estimate_noise_power(sc, nopts)

    # integrate_drifts_options is a core type, bound at the top level (bind_pycore(m)),
    # not under drift_search. Fall back across locations in case a build differs.
    _IDO = (getattr(bliss, "integrate_drifts_options", None)
            or getattr(bliss.drift_search, "integrate_drifts_options", None))
    if _IDO is None:
        sys.exit("could not find integrate_drifts_options; run "
                 "`python -c 'import blissdedrift as b; print([x for x in dir(b) "
                 "if \"option\" in x.lower()])'` and tell me what it prints")
    dopts = _IDO()
    dopts.desmear = DESMEAR
    dopts.low_rate_Hz_per_sec = DRIFT_LOW
    dopts.high_rate_Hz_per_sec = DRIFT_HIGH
    try:
        dopts.resolution = 1
    except Exception:
        pass
    sc = bliss.drift_search.integrate_drifts(sc, dopts)

    hopts = bliss.drift_search.hit_search_options()
    hopts.snr_threshold = SNR_THRESH
    try:
        hopts.method = bliss.drift_search.hit_search_methods.connected_components
    except Exception:
        pass

    searched = bliss.drift_search.hit_search(sc, hopts)

    # get hits out (hit_search returns a scan-with-hits; be defensive about how)
    hits = None
    for accessor in (lambda: list(searched.hits()),
                     lambda: list(sc.hits())):
        try:
            hits = accessor()
            if hits is not None:
                break
        except Exception:
            continue
    if hits is None:
        print("   could not retrieve hits via .hits(); dumping searched object:")
        print("  ", repr(searched))
        return

    print(f"   {len(hits)} hit(s) above SNR {SNR_THRESH}")
    if hits:
        # dump the first hit's attributes once so we lock the API on this build
        h0 = hits[0]
        print("   first-hit attribute check:", repr(h0))

    def hz(h):  # small helper
        return (get_any(h, "start_freq_MHz", float("nan")),
                get_any(h, "drift_rate_Hz_per_sec", float("nan")),
                get_any(h, "snr", float("nan")),
                get_any(h, "power", float("nan")))

    hits_sorted = sorted(hits, key=lambda h: -get_any(h, "snr", -1e9))
    print("\n   top hits by SNR:")
    print("     {:>14s} {:>12s} {:>10s} {:>12s}".format(
        "freq_MHz", "drift_Hz/s", "SNR", "power"))
    for h in hits_sorted[:8]:
        f, d, s, p = hz(h)
        print(f"     {f:14.6f} {d:12.4f} {s:10.2f} {p:12.3e}")

    # nearest hit to the expected carrier
    def dfreq(h):
        return abs(get_any(h, "start_freq_MHz", 1e9) - args.carrier)
    carrier_hit = min(hits, key=dfreq) if hits else None
    print("\n## carrier confirmation")
    if carrier_hit is not None:
        f, d, s, p = hz(carrier_hit)
        print(f"   nearest hit to {args.carrier:.4f} MHz:")
        print(f"     freq  = {f:.6f} MHz   (offset {1e6*(f-args.carrier):+.1f} Hz)")
        print(f"     drift = {d:+.4f} Hz/s (expected ~{CARRIER_DRIFT:+.2f})")
        print(f"     SNR   = {s:.2f}")
        detected = dfreq(carrier_hit) < 0.005  # ~5 kHz window; carrier drifts
        print(f"   => carrier {'DETECTED' if detected else 'NOT clearly matched'} "
              f"by standard BLISS")
    else:
        print("   no hits at all — investigate before going further")

    # ---- EXTRACTION GATE on real data --------------------------------------
    print("\n## extraction gate (plane reconstruction vs BLISS hit SNR)")
    if args.gpu:
        print("   skipped under --gpu (device array). Re-run without --gpu for the gate.")
        return
    cc = None
    for accessor in (lambda: searched.get_coarse_channel_with_frequency(args.carrier),
                     lambda: searched.read_coarse_channel(0),
                     lambda: sc.get_coarse_channel_with_frequency(args.carrier),
                     lambda: sc.read_coarse_channel(0)):
        try:
            cc = accessor()
            if cc is not None:
                break
        except Exception as e:
            last = e
    if cc is None:
        print(f"   could not materialize the coarse channel ({last}); "
              f"header + hits above still stand.")
        return

    try:
        idp   = cc.integrated_drift_plane()
        P     = to_numpy(idp.integrated_drifts)          # [n_drifts, n_channels]
        info  = idp.drift_rate_info()
        dsm   = np.array([d.desmeared_bins for d in info], dtype=float)
        drate = np.array([d.drift_rate_Hz_per_sec for d in info], dtype=float)
        ne    = cc.noise_estimate
        mu    = float(ne.noise_floor)
        sigma = float(ne.noise_power)                    # used as sigma in protohit
        L     = to_numpy(cc.data).shape[0]               # time steps (=16 expected)
        cfch1 = float(cc.fch1)
        cfoff = float(cc.foff)
    except Exception as e:
        print(f"   plane/noise read failed ({e}); this is the line to reconcile "
              f"against matched_filter_prototype.py's extraction code.")
        return

    print(f"   plane shape = {P.shape}   L = {L}   mu = {mu:.4f}   sigma = {sigma:.4f}")
    print(f"   n_drifts = {len(drate)}   drift range = "
          f"[{drate.min():.3f}, {drate.max():.3f}] Hz/s   desmear_bins in "
          f"[{dsm.min():.0f}, {dsm.max():.0f}]")

    nchan = P.shape[1]
    edge  = int(round(nchan * ROLLOFF))
    lo, hi = edge, nchan - edge
    # reconstructed per-pixel SNR:  (plane - noise_floor) / (sigma / sqrt(L*desmear))
    sigma_eff = sigma / np.sqrt(L * dsm)                 # per drift row
    snr_plane = (P - mu) / sigma_eff[:, None]            # full plane; window below

    # --- context: brightest feature in the clean band (may be a sideband/RFI) ---
    gd, gc = np.unravel_index(np.nanargmax(snr_plane[:, lo:hi]), (P.shape[0], hi - lo))
    gc += lo
    print(f"   brightest feature in clean band: SNR {snr_plane[gd, gc]:.2f} at "
          f"{cfch1 + gc*cfoff:.6f} MHz, drift {drate[gd]:+.4f} Hz/s "
          f"(may be a Voyager sideband, not the carrier)")

    # --- the gate proper: reconstruct SNR AT THE CARRIER HIT'S OWN LOCATION ---
    if carrier_hit is None:
        print("   no carrier hit to gate against; stopping after context line.")
        return
    hit_snr   = float(get_any(carrier_hit, "snr", float("nan")))
    hit_freq  = float(get_any(carrier_hit, "start_freq_MHz", float("nan")))
    hit_drift = float(get_any(carrier_hit, "drift_rate_Hz_per_sec", float("nan")))

    # channel of the hit (from its reported frequency and this cc's fch1/foff)
    car_chan = int(round((hit_freq - cfch1) / cfoff))
    # drift row of the hit: prefer its own rate_index, else nearest by rate
    ri = get_any(carrier_hit, "rate_index", None)
    if not (isinstance(ri, (int, np.integer)) and 0 <= ri < P.shape[0]):
        ri = int(np.argmin(np.abs(drate - hit_drift)))
    # small box: +/-2 drift rows, +/-50 channels, to absorb index-convention offsets
    W, DR = 50, 2
    r0, r1 = max(0, ri - DR), min(P.shape[0], ri + DR + 1)
    c0, c1 = max(0, car_chan - W), min(P.shape[1], car_chan + W + 1)
    box = snr_plane[r0:r1, c0:c1]
    br, bc = np.unravel_index(np.nanargmax(box), box.shape)
    recon_snr   = float(box[br, bc])
    recon_chan  = c0 + bc
    recon_drift = float(drate[r0 + br])

    print(f"   carrier hit: SNR {hit_snr:.2f} at {hit_freq:.6f} MHz, "
          f"drift {hit_drift:+.4f} Hz/s  (channel ~{car_chan}, rate_index {ri})")
    print(f"   reconstructed at that location: SNR {recon_snr:.2f} at "
          f"{cfch1 + recon_chan*cfoff:.6f} MHz, drift {recon_drift:+.4f} Hz/s")
    rel = abs(recon_snr - hit_snr) / hit_snr if hit_snr else float("nan")
    ok  = rel < 0.02
    print(f"   => EXTRACTION GATE: |Δ|/SNR = {rel:.3%}  "
          f"({'PASS — plane we hand the bank == what BLISS searches' if ok else 'CHECK'})")
    if not ok:
        print("      If off by a roughly constant factor: reconcile the mu/sigma "
              "convention (is signal_power plane-minus-floor?) against "
              "matched_filter_prototype.py. If off in LOCATION: the freq->channel or "
              "rate_index mapping under drift needs the prototype's exact convention.")
    print("\n# done.")


if __name__ == "__main__":
    main()
