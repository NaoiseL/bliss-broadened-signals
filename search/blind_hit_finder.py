#!/usr/bin/env python3
"""
blind_hit_finder.py — scan a WHOLE dedrifted plane with the matched-filter bank
and emit deconfused candidates (freq, drift, width, SNR). No known location.

This is the piece that turns the harness into a search tool. Everything upstream
is validated: plane extraction is faithful on real data (voyager gate = 0.000%),
the bank runs correctly on the plane (voyager bank check), and the bounded-window
idea (run_multisignal_v2) handles neighbour leakage. Here we apply the bank
BLINDLY across all channels x all drift rows.

Algorithm:
  1. For every template width, convolve every drift row along frequency (unit-L2
     kernel). Keep, per plane pixel, the MAX SNR over templates and WHICH width won.
     Done in frequency CHUNKS with a halo so nothing splits at a chunk edge.
  2. Threshold the max-response plane against the bank false-alarm floor.
  3. Non-max suppression / deconfusion: greedily take the strongest above-floor
     pixel as a candidate, suppress all pixels within a channel radius (scaled by
     the winning template width) and a few drift rows, repeat. This collapses one
     signal's spread across channels / drift rows / templates into ONE candidate,
     and — like the bounded-window bank — prevents a bright signal from spawning
     phantom candidates under its wide-template sidelobes.
  4. Emit candidates sorted by SNR.

The core (matched_scan + nms_candidates) is BLISS-free and unit-tested separately.

Run on Voyager (a blind known-answer test — should rediscover the carrier ~8419.54
at drift ~-0.37, its two +/-22.5 kHz sidebands, and the centre DC spike):
    tmux new -s blindfind bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    python blind_hit_finder.py ~/bliss-project/data/voyager/<file>.h5 --floor 15 2>&1 | tee ~/bliss-project/results/blindfind_log.txt
"""
import argparse
import sys

import numpy as np


# ----------------------- CORE (no BLISS, unit-testable) -----------------------
def fftconv_rows(sub, k, xp):
    r, w = sub.shape; K = k.size; n = 1
    while n < w + K - 1: n *= 2
    F = xp.fft.rfft(sub, n=n, axis=1); Fk = xp.fft.rfft(k, n=n)
    full = xp.fft.irfft(F * Fk[None, :], n=n, axis=1); s = (K - 1) // 2
    return full[:, s:s + w]


def matched_scan(plane, sigma, mu, kernels, floor, clean_lo, clean_hi,
                 xp=np, chunk=65536, halo=None):
    """Matched-filter the whole plane with every kernel; return above-floor pixels.

    plane   : [n_drift, n_chan] (device array if xp is cupy)
    sigma   : per-drift-row noise std, length n_drift (same backend as plane)
    kernels : {width: 1-D unit-L2 kernel (same backend as plane)}
    returns : list of (drift_idx, chan_idx, snr, width) for pixels whose max-over-
              templates SNR exceeds `floor`.
    """
    n_drift, n_chan = plane.shape
    widths = list(kernels.keys())
    halo = halo if halo is not None else max(k.size // 2 for k in kernels.values()) + 8
    out = []
    c = clean_lo
    while c < clean_hi:
        c1 = min(c + chunk, clean_hi)
        lo = max(0, c - halo); hi = min(n_chan, c1 + halo)
        sub = plane[:, lo:hi].astype(xp.float32) - mu
        width_here = c1 - c
        off = c - lo
        best = xp.full((n_drift, width_here), -np.inf, dtype=xp.float32)
        bestw = xp.zeros((n_drift, width_here), dtype=xp.int32)
        for w in widths:
            conv = fftconv_rows(sub, kernels[w], xp)
            snr = conv[:, off:off + width_here] / sigma[:, None]
            m = snr > best
            best = xp.where(m, snr, best)
            bestw = xp.where(m, xp.int32(w), bestw)
        above = best > floor
        if bool(above.any()):
            di, li = xp.where(above)
            sn = best[di, li]; ww = bestw[di, li]
            if xp is not np:
                di = xp.asnumpy(di); li = xp.asnumpy(li)
                sn = xp.asnumpy(sn); ww = xp.asnumpy(ww)
            for a in range(di.size):
                out.append((int(di[a]), int(c + li[a]), float(sn[a]), int(ww[a])))
        c = c1
        if xp is not np:
            try: xp.get_default_memory_pool().free_all_blocks()
            except Exception: pass
    return out


def refine_candidates(plane, sigma, mu, kernels, cands, drates, fch1, foff,
                      xp=np, half=400, margin=64):
    """Correct each candidate's (drift, width) by peak-first localisation.

    NMS gives the right FREQUENCY but seeds on the max-SNR pixel, which for a faint
    signal can be a wide template at high drift (where desmear shrinks sigma and
    inflates SNR) rather than the signal's true peak. Fix, per candidate:

      1. DRIFT, from the RAW peak in a tight window (NOT divided by sigma). A real
         signal's coherent peak is largest at its true drift, while high-drift
         noise is SMALLER in raw units -- so raw-peak localisation is immune to
         the desmear/low-sigma SNR inflation that fools a max-SNR seed.
         (Dividing by sigma here would re-introduce the bug.)

      2. WIDTH, at that drift row, from the template with the largest matched
         (sigma-normalised) response.

    The width window must be big enough to CONTAIN the kernel: convolving a window
    shorter than the kernel yields edge artefacts, not a matched response, and a
    wide template can then "win" on nothing. The widest kernel here is ~15k
    samples, so a naive few-hundred-channel window silently invalidates every
    template above w8. The window is therefore sized to the widest kernel, but
    capped at half the distance to the nearest other candidate (minus a margin) so
    it can never reach across into a neighbouring signal -- the same bounded-window
    reasoning as the multi-signal fix. Templates that still cannot fit are skipped
    rather than evaluated on a truncated window.
    """
    n_drift, n_chan = plane.shape
    widths = list(kernels.keys())
    kmax = max(k.size for k in kernels.values())
    to_host = (lambda a: xp.asnumpy(a)) if xp is not np else (lambda a: a)
    chans = [c["chan"] for c in cands]
    for idx, c in enumerate(cands):
        ci = c["chan"]
        # ---- 1. drift: raw peak in a tight window ----
        lo, hi = max(0, ci - half), min(n_chan, ci + half)
        win = plane[:, lo:hi].astype(xp.float32) - mu
        di = int(np.argmax(to_host(win.max(axis=1))))
        del win

        # ---- 2. width: window sized for the kernels, bounded by the neighbour ----
        nn = [abs(o - ci) for j, o in enumerate(chans) if j != idx]
        cap = (min(nn) // 2 - margin) if nn else n_chan
        hw = int(max(half, min(kmax // 2 + margin, max(half, cap))))
        lo2, hi2 = max(0, ci - hw), min(n_chan, ci + hw)
        row = plane[di:di + 1, lo2:hi2].astype(xp.float32) - mu
        best_w, best_snr, best_col, skipped = widths[0], -np.inf, 0, []
        for w in widths:
            if kernels[w].size // 2 + margin > hw:
                skipped.append(w)                     # kernel cannot fit; not comparable
                continue
            snr = to_host(fftconv_rows(row, kernels[w], xp)[0] / sigma[di])
            col = int(np.argmax(snr)); val = float(snr[col])
            if val > best_snr:
                best_snr, best_w, best_col = val, w, col
        del row
        c["drift_idx"] = di
        c["drift"] = float(drates[di])
        c["width"] = best_w
        c["snr"] = best_snr
        c["chan"] = lo2 + best_col
        c["freq_MHz"] = fch1 + c["chan"] * foff
        c["templates_skipped"] = ",".join(str(x) for x in skipped)
        # re-evaluate the artifact flag at the corrected drift/channel
        c["flag"] = ""
        if abs(c["chan"] - n_chan // 2) <= 150 and abs(c["drift"]) <= 0.15:
            c["flag"] = "dc_spike"
        elif abs(c["drift"]) <= 0.05:
            c["flag"] = "zero_drift"
    return cands


def nms_candidates(pixels, drates, fch1, foff, eff_by_width, dc_center=None,
                   min_sep_chan=300, fan_scale=2.0, max_R=3000,
                   zero_drift_tol=0.05, dc_chan_tol=150):
    """Frequency-primary greedy NMS -> one candidate per frequency locus.

    A signal responds across many drift ROWS and many template WIDTHS (a 'fan'):
    the matched filter fires weakly at wrong drifts, and a bright signal can pierce
    the floor across the whole drift axis. But the signal has ONE true drift rate,
    and its STRONGEST pixel sits at its true (freq, drift, width). So we sort by
    SNR, seed on the strongest pixel, and suppress every pixel within a frequency
    radius of it -- across ALL drift rows -- collapsing the fan to one candidate.

    Suppression radius is at least `min_sep_chan` (which must cover the max drift
    shear, ~245 ch at +/-2.5 Hz/s, so a fan can't fragment) and grows with the
    winning template's width for genuinely broad signals. Well-separated signals
    (Voyager's +/-8055-ch sidebands) stay distinct.

    Each candidate is flagged: 'dc_spike' (zero drift at the band centre),
    'zero_drift' (zero drift elsewhere -> likely local RFI), or '' (drifting).

    Limitation (v1): two real signals within ~min_sep_chan at different drifts
    (a genuine crossing) collapse to one. Rare; noted for the dense-band case.
    """
    pixels = sorted(pixels, key=lambda p: -p[2])   # by SNR desc
    kept = []
    for (di, ci, snr, w) in pixels:
        R = min(max_R, max(min_sep_chan, int(round(fan_scale * eff_by_width.get(w, 1.0)))))
        if any(abs(k["chan"] - ci) <= max(R, k["R"]) for k in kept):
            continue
        drift = float(drates[di])
        flag = ""
        if abs(drift) <= zero_drift_tol:
            flag = ("dc_spike" if (dc_center is not None and abs(ci - dc_center) <= dc_chan_tol)
                    else "zero_drift")
        kept.append(dict(drift_idx=di, chan=ci, snr=snr, width=w, R=R,
                         freq_MHz=fch1 + ci * foff, drift=drift, flag=flag))
    return kept


# ----------------------------- BLISS driver -----------------------------------
def _build_and_scan(args):
    from astropy import units as u
    import setigen as stg
    import blissdedrift as bliss
    try:
        import cupy as cp; HAVE_CUPY = True
    except Exception:
        cp = None; HAVE_CUPY = False
    xp = cp if HAVE_CUPY else np
    device = "cuda:0" if HAVE_CUPY else "cpu"

    ROLLOFF = 0.2
    DF = 2.7939677 * u.Hz; DT = 18.253611 * u.s; FCH1 = 1500 * u.MHz
    K_FCHANS = 262144; K_CENTER = K_FCHANS // 2
    BANK_WIDTHS = [1, 3, 8, 20, 50, 120, 300]

    def render_kernel(width):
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
        k = p[K_CENTER-half:K_CENTER+half+1].copy(); k /= np.sqrt((k**2).sum())
        return k, eff

    print(f"# blind_hit_finder  device={device}  backend={'CuPy' if HAVE_CUPY else 'NumPy'}")
    kernels = {}; eff_by_width = {}
    for w in BANK_WIDTHS:
        k, eff = render_kernel(w)
        kernels[w] = xp.asarray(k, dtype=xp.float32) if HAVE_CUPY else k
        eff_by_width[w] = eff

    # --- pipeline (native channelization, full coarse channel, or a --slice) ---
    sc = bliss.scan(args.h5)
    nchans = int(sc.nchans)
    if args.fpc:
        sc = bliss.scan(args.h5, args.fpc)
        if args.coarse is not None:
            sc = sc.slice_scan_channels(args.coarse, 1)
    sc.set_device(device)
    sc = bliss.flaggers.flag_filter_rolloff(sc, ROLLOFF)
    no = bliss.estimators.noise_power_estimate_options()
    no.masked_estimate = True
    no.estimator_method = bliss.estimators.noise_power_estimator.stddev
    sc = bliss.estimators.estimate_noise_power(sc, no)
    io = bliss.integrate_drifts_options()
    io.desmear = True; io.low_rate_Hz_per_sec = args.drift_lo; io.high_rate_Hz_per_sec = args.drift_hi
    sc = bliss.drift_search.integrate_drifts(sc, io)

    cc = sc.read_coarse_channel(0)
    fdp = cc.integrated_drift_plane()
    info = fdp.drift_rate_info()
    dsm = np.array([r.desmeared_bins for r in info], dtype=np.float64)
    drates = np.array([r.drift_rate_Hz_per_sec for r in info], dtype=np.float64)
    mu = float(cc.noise_estimate.noise_floor); npow = float(cc.noise_estimate.noise_power)
    try: L = int(cc.data.shape[0])
    except Exception: L = 16
    fch1 = float(cc.fch1); foff = float(cc.foff)

    if HAVE_CUPY:
        _b = fdp.integrated_drifts
        try: plane = cp.from_dlpack(_b)
        except Exception: plane = cp.from_dlpack(_b.__dlpack__())
    else:
        plane = np.array(np.from_dlpack(fdp.integrated_drifts), copy=True)
    n_chan = plane.shape[1]
    sigma = npow / np.sqrt(L * dsm)
    sigma_x = xp.asarray(sigma, dtype=xp.float32) if HAVE_CUPY else sigma

    flag = int(round(n_chan * ROLLOFF))
    clean_lo, clean_hi = flag, n_chan - flag
    print(f"# plane {plane.shape}  clean band [{clean_lo},{clean_hi}]  floor {args.floor}  "
          f"drift [{drates.min():.2f},{drates.max():.2f}]")

    pixels = matched_scan(plane, sigma_x, mu, kernels, args.floor,
                          clean_lo, clean_hi, xp=xp, chunk=args.chunk)
    print(f"# {len(pixels)} above-floor pixels -> deconfusing")
    cands = nms_candidates(pixels, drates, fch1, foff, eff_by_width,
                           dc_center=n_chan // 2, min_sep_chan=args.min_sep)
    # correct each candidate's (drift, width): NMS gives frequency; a faint signal's
    # seed can sit at an inflated high-drift/wide-template pixel -> re-localise.
    cands = refine_candidates(plane, sigma_x, mu, kernels, cands, drates, fch1, foff,
                              xp=xp, half=args.refine_half)

    cands.sort(key=lambda c: -c["snr"])
    n_drift_cand = sum(1 for c in cands if not c["flag"])
    n_flagged = len(cands) - n_drift_cand
    print(f"\n## {len(cands)} candidate(s): {n_drift_cand} drifting, {n_flagged} flagged "
          f"(zero-drift/DC)")
    print(f"   {'freq_MHz':>14} {'drift':>9} {'width':>6} {'SNR':>10}  flag / templates too wide to fit")
    for c in cands[:args.top]:
        sk = c.get("templates_skipped","")
        tail = c['flag'] + ("" if not sk else f"   [skipped w{sk}]")
        print(f"   {c['freq_MHz']:14.6f} {c['drift']:+9.4f} {c['width']:6d} {c['snr']:10.2f}  {tail}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["freq_MHz","drift_Hz_s","width","snr","flag","templates_skipped"])
            for c in cands:
                wr.writerow([f"{c['freq_MHz']:.6f}", f"{c['drift']:.5f}", c["width"],
                             f"{c['snr']:.3f}", c["flag"], c.get("templates_skipped","")])
        print(f"\n# wrote {args.csv}")
    print("\n# done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--floor", type=float, default=19.0, help="bank false-alarm floor (SNR)")
    ap.add_argument("--drift-lo", type=float, default=-2.5)
    ap.add_argument("--drift-hi", type=float, default=2.5)
    ap.add_argument("--fpc", type=int, default=0, help="re-channelize (fine chans/coarse)")
    ap.add_argument("--coarse", type=int, default=None, help="with --fpc, scan only this coarse channel")
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--min-sep", type=int, default=300,
                    help="NMS frequency suppression radius (channels); must cover the "
                         "max drift shear (~245 ch at +/-2.5 Hz/s)")
    ap.add_argument("--refine-half", type=int, default=400,
                    help="half-window (channels) for per-candidate drift/width refine")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    _build_and_scan(args)


if __name__ == "__main__":
    main()
