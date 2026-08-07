#!/usr/bin/env python3
# VERSION_TAG: blind-hit-finder-v6-pertemplate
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
import os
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
                      xp=np, half=400, margin=64, width_tol=0.10):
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
    samples.

    *** v3 fix (handoff 2.59 problem 2) ***
    The v2 window was SHRUNK to half the distance to the nearest neighbouring
    candidate and any template whose kernel no longer fit was SKIPPED. On a crowded
    real band (LOFAR) neighbours sit a few hundred channels apart, so the window
    collapsed to `half` (~400 ch) and EVERY wide template (w50/w120/w300, whose
    kernels are thousands of channels) was skipped at every candidate -- every hit
    came back tagged w20, the widest template that fit. The bank could not look for
    broad signals at all, which is the whole point of the project.

    The fix keeps the full kernel-sized window (so no template is ever evaluated on
    a truncated support) but instead MASKS the neighbour: the window is built at the
    widest-kernel half-width, out-of-band positions are padded with the baseline,
    and every channel that is closer to another candidate than to this one (the
    Voronoi split) is set to the baseline too. After baseline subtraction those
    positions contribute ~0, so a neighbour's power can never leak into this
    candidate's matched response, yet every template -- narrow and wide -- is
    evaluated over its full support. This implements the same "don't reach into a
    neighbour" intent as the bounded window, without blinding the bank to width.
    A template is now recorded in `templates_skipped` only in the pathological case
    where its half-support exceeds the entire coarse channel (never for the LOFAR
    bank on a 262144-channel coarse channel).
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

        # ---- 2. width: full kernel-sized window, NEIGHBOUR MASKED (v3) ----
        # Fixed half-width big enough for the widest kernel; the window always
        # contains every kernel in full, so none is evaluated on a truncated support.
        hw = int(kmax // 2 + margin)
        win_start = ci - hw                                   # may be < 0 (padded)
        W = 2 * hw + 1
        # baseline-subtracted, baseline-padded window (0 == baseline after -mu)
        row = xp.zeros((1, W), dtype=xp.float32)
        src_lo, src_hi = max(0, win_start), min(n_chan, win_start + W)
        dst_lo = src_lo - win_start
        row[0, dst_lo:dst_lo + (src_hi - src_lo)] = (
            plane[di:di + 1, src_lo:src_hi].astype(xp.float32) - mu)[0]
        # Voronoi mask: zero (=baseline) any window channel closer to a neighbour.
        left_b, right_b = win_start, win_start + W - 1         # inclusive global range
        for j, o in enumerate(chans):
            if j == idx:
                continue
            mp = (ci + o) // 2                                 # midpoint to neighbour o
            if o < ci:
                left_b = max(left_b, mp + 1)
            elif o > ci:
                right_b = min(right_b, mp - 1)
        gl = np.arange(win_start, win_start + W)
        keep = (gl >= left_b) & (gl <= right_b) & (gl >= 0) & (gl < n_chan)
        keep_x = xp.asarray(keep) if xp is not np else keep
        row = row * keep_x[None, :].astype(xp.float32)
        # only accept a peak within `half` channels of the seed frequency, and only
        # where the window is real signal (not padded/masked) -- prevents jumping
        # onto a mask edge or a neighbour.
        col_ok = keep & (np.abs(gl - ci) <= half)
        # Evaluate every template, then pick the NARROWEST whose response is within
        # `width_tol` of the best (v4, 2.59 follow-up). Pure argmax mis-tags a narrow
        # line sitting on a broad RFI pedestal as w300, because the wide kernel also
        # integrates the pedestal; ~1/3 of recovered narrow hits were mis-tagged this
        # way. Preferring the narrowest comparable template tags the line correctly
        # while genuinely broad power (wide >> narrow) still selects the wide template.
        per_w, skipped = {}, []
        for w in widths:
            if kernels[w].size // 2 > hw:                     # pathological: kernel > window
                skipped.append(w)
                continue
            snr = to_host(fftconv_rows(row, kernels[w], xp)[0] / sigma[di])
            snr = np.where(col_ok, snr, -np.inf)
            col = int(np.argmax(snr)); per_w[w] = (float(snr[col]), col)
        del row
        if per_w:
            best_val = max(v for v, _ in per_w.values())
            thresh = best_val * (1.0 - width_tol)
            best_w = next(w for w in widths if w in per_w and per_w[w][0] >= thresh)
            best_snr, best_col = per_w[best_w]
        else:
            best_w, best_snr, best_col = widths[0], -np.inf, hw
        c["drift_idx"] = di
        c["drift"] = float(drates[di])
        c["width"] = best_w
        c["snr"] = best_snr
        c["chan"] = win_start + best_col
        c["freq_MHz"] = fch1 + c["chan"] * foff
        c["templates_skipped"] = ",".join(str(x) for x in skipped)
        # per-template response vector at this candidate's drift row (winning column),
        # for the optional --per-template-csv export. Each entry: width -> bank SNR of
        # that template evaluated at the SAME drift row, at its own best column within
        # the search window. Lets the downstream stage see where a wide template is
        # background-dominated relative to the narrow ones at the same candidate.
        c["per_width_snr"] = {int(w): float(v) for w, (v, _) in per_w.items()}
        # ---- 3. standard (single-channel) SNR at the SAME corrected pixel ----
        # This is the un-convolved plane value, i.e. what a plain narrowband search
        # would see here. Emitted alongside the bank SNR so the downstream stage can
        # condition on how the two detectors responded to the same candidate.
        _ch = int(c["chan"])
        if 0 <= _ch < n_chan:
            _pix = plane[di:di + 1, _ch:_ch + 1].astype(xp.float32) - mu
            c["standard_snr"] = float(to_host(_pix / sigma[di])[0, 0])
            del _pix
        else:
            c["standard_snr"] = float("nan")
        # re-evaluate the artifact flag at the corrected drift/channel
        c["flag"] = ""
        if abs(c["chan"] - n_chan // 2) <= 150 and abs(c["drift"]) <= 0.15:
            c["flag"] = "dc_spike"
        elif abs(c["drift"]) <= 0.05:
            c["flag"] = "zero_drift"
    return cands


def collapse_broadband_rfi(cands, wide_thresh=120, merge_gap_khz=20.0,
                           rfi_ratio=8.0, chan_bw_hz=1.0):
    """Collapse runs of adjacent BROADBAND-RFI candidates into one entry (v4).

    On a real band, broadband RFI (tens-hundreds of kHz wide) fires the wide
    templates continuously and fragments into dozens of candidates (measured:
    4320 w300 -> 552 regions, largest ~170 kHz / 25 candidates).

    A candidate is treated as broadband RFI only if it is BOTH wide
    (width >= wide_thresh) AND has bank_SNR / standard_SNR >= rfi_ratio. That
    ratio is the physical discriminant: the matched-bank gain for a genuinely
    broadened signal tops out at ~3-6x (the measured gain curve), while broadband
    RFI far wider than the widest template gives bank/standard ~ sqrt(extent) >> 8.
    So this preserves, as individual candidates:
      - narrow lines (width < wide_thresh), including any mis-tagged wide;
      - GENUINE broadened signals (wide but ratio <= ~6) -- the science target --
        which must NOT be collapsed into RFI.
    Only true broadband RFI (wide AND high ratio) is merged: the max-SNR member is
    kept as representative, flagged 'broadband_rfi', annotated with extent + count.
    Returns (collapsed, n_regions).
    """
    def is_rfi(c):
        if c["width"] < wide_thresh:
            return False
        s = c.get("standard_snr", float("nan"))
        if not (s == s) or s <= 0:      # no usable standard SNR -> treat wide as RFI
            return True
        return (c["snr"] / s) >= rfi_ratio

    rfi = sorted([c for c in cands if is_rfi(c)], key=lambda c: c["freq_MHz"])
    other = [c for c in cands if not is_rfi(c)]
    merge_gap_MHz = merge_gap_khz / 1e3
    collapsed, n_regions, i = list(other), 0, 0
    while i < len(rfi):
        j = i
        while j + 1 < len(rfi) and (rfi[j+1]["freq_MHz"] - rfi[j]["freq_MHz"]) <= merge_gap_MHz:
            j += 1
        group = rfi[i:j+1]
        n_regions += 1
        rep = dict(max(group, key=lambda c: c["snr"]))
        rep["flag"] = "broadband_rfi"
        rep["rfi_lo_MHz"] = min(c["freq_MHz"] for c in group)
        rep["rfi_hi_MHz"] = max(c["freq_MHz"] for c in group)
        rep["rfi_n_merged"] = len(group)
        collapsed.append(rep)
        i = j + 1
    collapsed.sort(key=lambda c: -c["snr"])
    return collapsed, n_regions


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
    # Template bank (Lorentzian FWHM in channels). Capped at 120 ch: at LOFAR's
    # 2.98 Hz channels that is ~358 Hz, which covers the ambient Exo-IPM broadening
    # range in Gajjar & Brown 2026 (~hundreds of Hz at 100 MHz; their Fig. 11). The
    # old w300 (~850 Hz) only mattered for the direct-CME tail (<3% of encounters),
    # was the most expensive template (largest FFTs), and drove the broadband-RFI
    # fragmentation. Widen again (or set the env override in run_highdrift) only to
    # chase the CME regime. Was: [1, 3, 8, 20, 50, 120, 300].
    BANK_WIDTHS = [1, 3, 8, 20, 50, 120]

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

    # --- pipeline (native channelization; loops over ALL coarse channels) ---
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
    io.desmear = True
    io.low_rate_Hz_per_sec = args.drift_lo
    io.high_rate_Hz_per_sec = args.drift_hi
    if args.drift_res is not None:
        io.resolution = args.drift_res
    sc = bliss.drift_search.integrate_drifts(sc, io)

    # -------- coarse-channel loop (problem 2.59#3: v2 read only channel 0) --------
    # The transforms above are LAZY per-coarse-channel transforms in BLISS, so each
    # read_coarse_channel(i) applies rolloff-flag + noise-estimate + drift-integrate
    # to channel i ALONE (one channel in memory at a time -> safe on 27M-channel files).
    n_coarse = int(sc.num_coarse_channels)
    c_start = max(0, args.coarse_start)
    c_stop = n_coarse if args.coarse_count is None else min(n_coarse, c_start + args.coarse_count)
    print(f"# {n_coarse} coarse channels total; processing [{c_start},{c_stop}) "
          f"= {c_stop - c_start} channel(s)")
    print(f"# *** DRIFT SEARCH RANGE = [{args.drift_lo:+.3f},{args.drift_hi:+.3f}] Hz/s ***  "
          f"(v2 IGNORED this and used the -2.5..+2.5 default; see 2.59#1)")

    all_cands = []
    chan_bw_hz = None
    band_lo_MHz = None; band_hi_MHz = None
    for ci_coarse in range(c_start, c_stop):
        cc = sc.read_coarse_channel(ci_coarse)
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

        pixels = matched_scan(plane, sigma_x, mu, kernels, args.floor,
                              clean_lo, clean_hi, xp=xp, chunk=args.chunk)
        cands = nms_candidates(pixels, drates, fch1, foff, eff_by_width,
                               dc_center=n_chan // 2, min_sep_chan=args.min_sep)
        # NMS gives frequency; a faint seed can sit at an inflated high-drift/wide
        # pixel -> re-localise drift + width (v3 refine: neighbour-masked, no skips).
        cands = refine_candidates(plane, sigma_x, mu, kernels, cands, drates, fch1, foff,
                                  xp=xp, half=args.refine_half, width_tol=args.width_tol)
        # post-refine floor gate: refine can lower an inflated seed SNR; keep only
        # candidates that still clear the bank floor (2.59 "Also": v2 emitted SNRs
        # BELOW the --floor it was given). --keep-below-floor disables this.
        if not args.keep_below_floor:
            cands = [c for c in cands if c["snr"] >= args.floor]

        # tag each candidate with its coarse channel and give it a global id
        for c in cands:
            c["coarse"] = ci_coarse
        all_cands.extend(cands)

        # book-keeping for the coverage banner
        if chan_bw_hz is None:
            chan_bw_hz = abs(float(foff)) * 1e6
        edges = [fch1 + clean_lo * foff, fch1 + clean_hi * foff]
        lo_e, hi_e = min(edges), max(edges)
        band_lo_MHz = lo_e if band_lo_MHz is None else min(band_lo_MHz, lo_e)
        band_hi_MHz = hi_e if band_hi_MHz is None else max(band_hi_MHz, hi_e)

        print(f"#  coarse {ci_coarse:4d}/{c_stop-1}  plane {tuple(plane.shape)}  "
              f"clean[{clean_lo},{clean_hi}]  {lo_e:.4f}-{hi_e:.4f} MHz  "
              f"drift[{drates.min():+.3f},{drates.max():+.3f}]  "
              f"pix={len(pixels)}  cand={len(cands)}", flush=True)

        del plane
        if HAVE_CUPY:
            try: cp.get_default_memory_pool().free_all_blocks()
            except Exception: pass

    raw_cands = list(all_cands)                      # uncollapsed, for the .raw.csv
    raw_cands.sort(key=lambda c: -c["snr"])
    if args.no_rfi_collapse:
        cands = raw_cands; n_regions = 0
    else:
        cands, n_regions = collapse_broadband_rfi(
            all_cands, wide_thresh=args.wide_thresh,
            merge_gap_khz=args.rfi_merge_khz, rfi_ratio=args.rfi_ratio,
            chan_bw_hz=(chan_bw_hz or 1.0))
    n_rfi = sum(1 for c in cands if c["flag"] == "broadband_rfi")
    n_drift_cand = sum(1 for c in cands if not c["flag"])
    n_flagged = len(cands) - n_drift_cand
    print(f"\n## coverage {band_lo_MHz:.4f}-{band_hi_MHz:.4f} MHz "
          f"({c_stop - c_start} coarse channels)")
    n_wide_raw = sum(1 for c in raw_cands if c["width"] >= args.wide_thresh)
    print(f"## raw candidates: {len(raw_cands)}  ->  after broadband-RFI collapse: {len(cands)} "
          f"({n_rfi} broadband-RFI regions from {n_wide_raw} wide rows; "
          f"{len(raw_cands) - n_wide_raw} narrow rows kept)")
    print(f"## {len(cands)} entries: {n_drift_cand} drifting, {n_flagged} flagged "
          f"(zero-drift / DC / broadband-RFI)")
    print(f"   {'freq_MHz':>14} {'drift':>9} {'width':>6} {'SNR':>10}  flag / templates too wide to fit")
    for c in cands[:args.top]:
        sk = c.get("templates_skipped","")
        extra = ""
        if c["flag"] == "broadband_rfi":
            extra = f"   [{c.get('rfi_n_merged',1)} merged, {c.get('rfi_lo_MHz',0):.4f}-{c.get('rfi_hi_MHz',0):.4f} MHz]"
        tail = c['flag'] + extra + ("" if not sk else f"   [skipped w{sk}]")
        print(f"   {c['freq_MHz']:14.6f} {c['drift']:+9.4f} {c['width']:6d} {c['snr']:10.2f}  {tail}")

    def _write_csv(path, rows):
        import csv
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["OBS", "CANDIDATE_ID", "STATION", "FREQ_MHZ", "DR_HZ_S",
                         "WIDTH", "WIDTH_HZ", "CHAN_BW_HZ",
                         "BANK_SNR", "STANDARD_SNR", "DETECTED",
                         "FLAG", "TEMPLATES_SKIPPED"])
            for i, c in enumerate(rows):
                ssnr = c.get("standard_snr", float("nan"))
                wr.writerow([obs, i, args.station,
                             f"{c['freq_MHz']:.6f}", f"{c['drift']:.5f}",
                             c["width"], f"{c['width'] * chan_bw_hz:.4f}", f"{chan_bw_hz:.7f}",
                             f"{c['snr']:.3f}",
                             ("" if ssnr != ssnr else f"{ssnr:.3f}"),   # NaN -> empty
                             1,
                             c["flag"], c.get("templates_skipped", "")])

    if args.csv:
        # Per-station candidate export for the dual-station coincidence stage.
        # WIDTH is the SELECTED TEMPLATE's nominal Lorentzian FWHM, in CHANNELS
        # (quantised to the bank set) -- NOT the kernel support, which is ~50x larger
        # because Lorentzian tails are heavy. WIDTH_HZ / CHAN_BW_HZ are written so the
        # units are unambiguous downstream. Schema is the stable 13-column set promised
        # to Zainab; broadband_rfi appears in FLAG. chan_bw_hz was captured in the
        # coarse loop (constant across the band); fall back to 0 if nothing processed.
        if chan_bw_hz is None:
            chan_bw_hz = 0.0
        obs = args.obs if args.obs else os.path.splitext(os.path.basename(args.h5))[0]
        _write_csv(args.csv, cands)
        print(f"\n# wrote {args.csv}  ({len(cands)} rows, OBS={obs}, STATION={args.station})")
        if not args.no_rfi_collapse:
            raw_path = args.csv[:-4] + ".raw.csv" if args.csv.endswith(".csv") else args.csv + ".raw"
            _write_csv(raw_path, raw_cands)
            print(f"# wrote {raw_path}  ({len(raw_cands)} uncollapsed rows, for audit)")
        if args.per_template_csv:
            # Long-format per-width responses: one row per (candidate, tested width).
            # Uses the UNCOLLAPSED candidate set so every candidate is represented.
            import csv as _csv
            allw = sorted({w for c in raw_cands for w in c.get("per_width_snr", {})})
            with open(args.per_template_csv, "w", newline="") as fh:
                wr = _csv.writer(fh)
                wr.writerow(["OBS", "CANDIDATE_ID", "STATION", "FREQ_MHZ", "DR_HZ_S",
                             "WINNING_WIDTH", "TEMPLATE_WIDTH", "TEMPLATE_WIDTH_HZ",
                             "TEMPLATE_BANK_SNR", "STANDARD_SNR", "FLAG"])
                for i, c in enumerate(raw_cands):
                    pw = c.get("per_width_snr", {})
                    ssnr = c.get("standard_snr", float("nan"))
                    for w in allw:
                        if w not in pw:
                            continue
                        wr.writerow([obs, i, args.station,
                                     f"{c['freq_MHz']:.6f}", f"{c['drift']:.5f}",
                                     c["width"], w, f"{w * chan_bw_hz:.4f}",
                                     f"{pw[w]:.3f}",
                                     ("" if ssnr != ssnr else f"{ssnr:.3f}"),
                                     c["flag"]])
            print(f"# wrote {args.per_template_csv}  (per-width responses, "
                  f"{len(raw_cands)} candidates x {len(allw)} widths)")
    print("\n# done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--floor", type=float, default=19.0, help="bank false-alarm floor (SNR)")
    # Drift range (2.59#1). v2 hard-defaulted to +/-2.5 and IGNORED BLISS_DRIFT_SEARCH,
    # which is what the 2.59 run actually hit. --drift sets a symmetric +/-D; if it is
    # not given it falls back to the BLISS_DRIFT_SEARCH env var (so the existing
    # muscle-memory command works), else to +/-2.5. --drift-lo/--drift-hi override
    # asymmetrically. For LOFAR use ~0.05-0.2 (drift scales with freq; see 2.57/2.59).
    ap.add_argument("--drift", type=float, default=None,
                    help="symmetric drift half-range +/-D Hz/s (default: $BLISS_DRIFT_SEARCH, else 2.5)")
    ap.add_argument("--drift-lo", type=float, default=None, help="explicit low drift rate (overrides --drift)")
    ap.add_argument("--drift-hi", type=float, default=None, help="explicit high drift rate (overrides --drift)")
    ap.add_argument("--drift-res", type=int, default=None,
                    help="BLISS integrate_drifts resolution (drift-row coarsening; default 1)")
    ap.add_argument("--coarse-start", type=int, default=0,
                    help="first coarse channel to process (default 0)")
    ap.add_argument("--coarse-count", type=int, default=None,
                    help="number of coarse channels to process (default: all). "
                         "Use --coarse-count 1 to TIME a single channel before the full band.")
    ap.add_argument("--keep-below-floor", action="store_true",
                    help="keep candidates whose refined bank SNR falls below --floor "
                         "(default: drop them, so output respects --floor)")
    ap.add_argument("--fpc", type=int, default=0, help="re-channelize (fine chans/coarse)")
    ap.add_argument("--coarse", type=int, default=None, help="with --fpc, scan only this coarse channel")
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--min-sep", type=int, default=300,
                    help="NMS frequency suppression radius (channels); must cover the "
                         "max drift shear (~245 ch at +/-2.5 Hz/s)")
    ap.add_argument("--refine-half", type=int, default=400,
                    help="half-window (channels) for per-candidate drift/width refine")
    # v4 (2.59 follow-up)
    ap.add_argument("--width-tol", type=float, default=0.10,
                    help="width tagging: pick the narrowest template whose SNR is within "
                         "this fraction of the best (avoids tagging a narrow line on a broad "
                         "RFI pedestal as wide). 0 = pure argmax (old v3 behaviour).")
    ap.add_argument("--wide-thresh", type=int, default=120,
                    help="templates >= this width are treated as 'wide' for broadband-RFI collapse")
    ap.add_argument("--rfi-merge-khz", type=float, default=20.0,
                    help="adjacent broadband-RFI candidates within this many kHz collapse "
                         "into one region")
    ap.add_argument("--rfi-ratio", type=float, default=8.0,
                    help="a WIDE candidate is broadband RFI only if bank_SNR/standard_SNR >= "
                         "this (matched-signal gain tops out ~3-6x; RFI is far higher). "
                         "Protects genuine broadened signals from the RFI collapse.")
    ap.add_argument("--no-rfi-collapse", action="store_true",
                    help="disable broadband-RFI collapse; emit every raw candidate")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--per-template-csv", default=None,
                    help="also write a long-format CSV of every tested template's response "
                         "at each candidate (for downstream background-domination checks)")
    ap.add_argument("--obs", default=None,
                    help="observation identifier written to the OBS column (the "
                         "cross-station key used to join the two stations). "
                         "Defaults to the input filename stem.")
    ap.add_argument("--station", default="IRL",
                    help="station tag written to the STATION column, e.g. IRL or SWE")
    args = ap.parse_args()

    # Resolve the drift range: explicit --drift-lo/--drift-hi win; else symmetric
    # --drift; else $BLISS_DRIFT_SEARCH; else +/-2.5. This closes 2.59#1 (env ignored).
    if args.drift is not None:
        d = abs(args.drift)
    else:
        try:
            d = abs(float(os.environ.get("BLISS_DRIFT_SEARCH", "2.5")))
        except ValueError:
            d = 2.5
    if args.drift_lo is None:
        args.drift_lo = -d
    if args.drift_hi is None:
        args.drift_hi = d

    _build_and_scan(args)


if __name__ == "__main__":
    main()
