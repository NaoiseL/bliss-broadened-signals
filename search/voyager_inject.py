#!/usr/bin/env python3
# VERSION_TAG: bank-widths-v16-symmetric
"""
voyager_inject.py — recover injected broadened signals from the REAL Voyager
background.

WHY THIS RUN EXISTS
  Every gain measured so far used synthetic chi-squared noise: clean, stationary,
  statistically ideal. Real telescope data is not. This script injects a
  synthetic broadened signal of KNOWN width and drift into the REAL Voyager .h5
  and asks whether the bank still recovers it -- testing the filter against real
  noise and (in the full band) real RFI structure, with ground truth because we
  put the signal there ourselves.

  It reuses the sliced-recon machinery (voyager_recon_sliced.py): re-channelise so
  a chosen band sits in one small coarse channel, slice to it, run on GPU in
  seconds. Injection is done by WRITING A MODIFIED .h5 (real data + signal) and
  pointing BLISS at that, because BLISS reads from disk, not from an array.

THREE MODES (proof-of-concept scale by default; --full for the grid)
  --mode coexist   inject a broadened signal in a clean band OFFSET from the real
                   carrier, so real carrier+sidebands+DC and the injection are all
                   present. Tests recovery alongside real structure.        (POC 1)
  --mode isolated  inject into a signal-FREE slice of the band (no real carrier in
                   the window). Cleanest bank-vs-standard on real noise.     (POC 2)
  --mode broaden   take the real carrier and BROADEN IT IN PLACE.            (POC 3)
                   Two sub-methods, --broaden-how:
                     convolve  smear the real carrier region with a Lorentzian
                               kernel (broadens the noise too; closest physical
                               analogue of scattering).
                     replace   measure the carrier's integrated power, remove it,
                               inject a broadened signal of equal power at the same
                               location (cleaner control; "replace with broadened").

WHAT IT REPORTS
  For each injected width: standard-search SNR, bank best SNR and winning
  template, and the ratio -- the same gain quantity as the synthetic runs, now on
  a real background. In coexist/broaden it also lists every hit so you can confirm
  the real carrier/sidebands are still found.

INJECTION UNITS
  setigen's SNR is defined against ITS OWN synthetic noise model. Here the
  background is real, so we do NOT trust setigen's SNR: we inject at a specified
  peak amplitude relative to the LOCAL measured noise (amp = k * sigma_local),
  measured from the real slice before injection. Report is in those terms.

LAUNCH (bliss-build env; single pasteable lines)
    tmux new -s voyinj bash
    cd ~/bliss-project/search ; source ~/setup_bliss.sh
    F=~/bliss-project/data/voyager/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5
    python voyager_inject.py "$F" --mode isolated 2>&1 | tee ~/bliss-project/results/voyinj_isolated.txt
    python voyager_inject.py "$F" --mode coexist  2>&1 | tee ~/bliss-project/results/voyinj_coexist.txt
    python voyager_inject.py "$F" --mode broaden --broaden-how convolve 2>&1 | tee ~/bliss-project/results/voyinj_broaden.txt
"""
import argparse, os, sys, tempfile, shutil
import numpy as np
import h5py

try:
    import blissdedrift as bliss
except Exception as e:
    sys.exit(f"could not import blissdedrift ({e}); is the bliss-build env active?")
try:
    import cupy as cp; HAVE_CUPY = True
except Exception:
    cp = None; HAVE_CUPY = False

CARRIER_MHZ = 8419.54
# Fine channels per coarse channel passed to bliss.scan(). BLISS auto-detects when
# this is 0, but its auto-detect mis-guesses non-GUPPI files (e.g. LOFTS) and
# divides by zero (FPE) on small channel counts. 16384 is the Voyager-native value
# and keeps the drift search GPU-sized. Confirmed in bliss/core/scan.cpp (the second
# scan() arg overrides infer_number_coarse_channels). See handoff Part 2 sec 2.27.
NCHAN_PER_COARSE = 16384
# Drift-search step, in units of BLISS's unit drift resolution (foff/total_time).
# 1 = finest (Voyager default). Long integrations (LOFTS ~72 min) make the unit
# resolution tiny, so the search balloons to thousands of rows and OOMs the GPU;
# raise this to coarsen back to a Voyager-sized search. 1 for Voyager, ~16 for LOFTS.
DRIFT_RESOLUTION = 1
ROLLOFF = 0.2; SNR_THRESHOLD = 8.0
DRIFT_LOW, DRIFT_HIGH = -2.5, 2.5
FPC_CANDIDATES = [8192, 16384, 32768, 65536, 131072]

# proof-of-concept widths (channels) and injection amplitudes (x local sigma)
POC_WIDTHS = [1, 8, 50, 120]
FULL_WIDTHS = [1, 3, 8, 20, 50, 120, 300]
POC_AMPS = [6.0]                 # peak amplitude in units of local noise sigma
FULL_AMPS = [3.0, 4.0, 6.0, 8.0, 12.0]
DEFAULT_DRIFT = -0.37            # match Voyager's real drift so injection is realistic
# The template bank. This is the seven-template bank used in every run so far; it was
# never optimised (report item ii). Override with --bank-widths to test alternative
# banks, e.g. filling the large 120->300 gap where a width-200 signal currently falls
# between templates. Set from CLI in main() via the module global.
BANK_WIDTHS = [1, 3, 8, 20, 50, 120, 300]


# ----------------------------------------------------------------------------
def choose_fpc(nchans, fine):
    """Pick channelisation landing `fine` nearest the centre of its coarse chan."""
    best, best_score = 0, -1.0
    for fpc in FPC_CANDIDATES:
        if nchans % fpc:
            continue
        pos = (fine % fpc) / fpc
        score = 1.0 - abs(pos - 0.5) * 2.0     # 1 at centre, 0 at edge
        if score > best_score:
            best, best_score = fpc, score
    return best


def lorentzian_kernel(width_ch, n=None):
    """Unit-L2 Lorentzian over channels, FWHM = width_ch."""
    if n is None:
        n = int(max(65, 8 * width_ch)) | 1
    x = np.arange(n) - n // 2
    k = 1.0 / (1.0 + (2.0 * x / max(width_ch, 1e-6)) ** 2)
    k -= k.min()
    k /= np.sqrt((k ** 2).sum())
    return k.astype(np.float32)


def read_full(h5):
    with h5py.File(h5, "r") as f:
        d = f["data"]                      # (time, 1, freq)
        data = d[:, 0, :].astype(np.float32)
        attrs = {k: d.attrs[k] for k in d.attrs}
    return data, attrs                     # data[t, chan]


def write_modified(src_h5, data, dst_h5):
    """Copy src structure, overwrite the data cube with `data` (time, freq)."""
    shutil.copyfile(src_h5, dst_h5)
    with h5py.File(dst_h5, "r+") as f:
        f["data"][:, 0, :] = data[:, np.newaxis, :][:, 0, :]


def inject_signal(data, chan0, width_ch, amp_sigma, drift_ch_per_row, sigma_local):
    """Add a drifting Lorentzian into data[t, chan] in place.
    chan0: start channel; width_ch: FWHM; amp_sigma: peak = amp_sigma*sigma_local;
    drift_ch_per_row: channels moved per time row."""
    T, C = data.shape
    prof = lorentzian_kernel(width_ch)
    prof = prof / prof.max() * amp_sigma * sigma_local     # peak-normalised
    half = prof.size // 2
    for t in range(T):
        c = int(round(chan0 + drift_ch_per_row * t))
        lo, hi = c - half, c + half + 1
        a = max(0, lo); b = min(C, hi)
        if a >= b:
            continue
        data[t, a:b] += prof[(a - lo):(b - lo)]
    return data


def slice_and_search(h5, target_mhz, fpc_hint):
    """Re-channelise, slice to the coarse channel containing target_mhz, run the
    pipeline. Returns the plane plus base_fine (the full-array fine channel of the
    slice's left edge) so callers can map an injection channel into the plane."""
    meta = bliss.scan(h5, NCHAN_PER_COARSE)
    fch1_full = float(meta.fch1); foff = float(meta.foff); nchans = int(meta.nchans)
    fine = int(round((target_mhz - fch1_full) / foff))
    # The pipeline scan MUST use NCHAN_PER_COARSE (16384) so BLISS builds
    # Voyager-sized coarse channels and a GPU-sized drift search. choose_fpc /
    # fpc_hint historically also fed this scan, which let a non-16384 width through
    # and produced a 7314-row search that OOMs the GPU. Always scan at 16384; use
    # the hint only if it is explicitly a valid coarse width.
    fpc = NCHAN_PER_COARSE
    if fpc_hint and nchans % fpc_hint == 0:
        fpc = fpc_hint
    sc = bliss.scan(h5, fpc)
    idx = sc.get_coarse_channel_with_frequency(target_mhz)
    sc = sc.slice_scan_channels(idx, 1)
    sc.set_device("cuda:0" if HAVE_CUPY else "cpu")
    sc = bliss.flaggers.flag_filter_rolloff(sc, ROLLOFF)
    no = bliss.estimators.noise_power_estimate_options()
    no.masked_estimate = True
    no.estimator_method = bliss.estimators.noise_power_estimator.stddev
    sc = bliss.estimators.estimate_noise_power(sc, no)
    io = bliss.integrate_drifts_options()
    io.desmear = True; io.low_rate_Hz_per_sec = DRIFT_LOW; io.high_rate_Hz_per_sec = DRIFT_HIGH
    # BLISS's unit drift resolution is foff/(total_obs_time). LOFTS integrates ~16x
    # longer than Voyager (72 min vs 4.5 min), giving 16x finer resolution and 7314
    # drift rows that OOM the GPU. `resolution` multiplies the search step (searches
    # every Nth unit rate), bringing the count back to Voyager-scale (~460) at the
    # same effective drift granularity. Exposed in bliss/core/.../pyblisscore.hpp:102.
    io.resolution = DRIFT_RESOLUTION
    sc = bliss.drift_search.integrate_drifts(sc, io)
    ho = bliss.drift_search.hit_search_options(); ho.snr_threshold = SNR_THRESHOLD
    sc = bliss.drift_search.hit_search(sc, ho)
    cc = sc.read_coarse_channel(0)
    hits = list(getattr(cc, "hits", []) or [])
    fdp = cc.integrated_drift_plane()
    # DLPack-first extraction (matches voyager_recon_sliced.py). cp.asnumpy() on a
    # non-CuPy BLISS object silently returns a 0-d wrapper, so order matters.
    bland = fdp.integrated_drifts
    if HAVE_CUPY:
        try:
            plane = cp.asnumpy(cp.from_dlpack(bland))
        except Exception:
            try:
                plane = cp.asnumpy(cp.from_dlpack(bland.__dlpack__()))
            except Exception:
                plane = np.array(np.from_dlpack(bland), copy=True)
    else:
        try:
            plane = np.array(np.from_dlpack(bland), copy=True)
        except Exception:
            plane = np.array(bland, copy=True)
    info = fdp.drift_rate_info()
    dsm = np.array([r.desmeared_bins for r in info], dtype=np.float64)
    drate = np.array([r.drift_rate_Hz_per_sec for r in info], dtype=np.float64)
    mu = float(cc.noise_estimate.noise_floor); npow = float(cc.noise_estimate.noise_power)
    try:
        L = int(cc.data.shape[0])
    except Exception:
        L = 16
    base_fine = idx * fpc               # left-edge fine channel of this slice
    return (plane, mu, npow, L, drate, dsm, float(cc.fch1), float(cc.foff), hits,
            base_fine, fpc)


# Search half-window (channels) used by BOTH detectors in BOTH the floor and injection
# paths. Set via BLISS_VOY_HALFWIN / --halfwin.
#   None  -> legacy behaviour, kept only for reproducing old numbers:
#            standard uses its own default and the bank uses a kernel-sized window, which is
#            ASYMMETRIC between detectors AND inconsistent between floor and injection
#            (standard's floor was measured over the whole slice but its injected response
#            over only +/-256 channels, which inflates the gain).
#   int   -> both detectors, both paths, search the same +/-halfwin. Use -1 for the full slice.
SEARCH_HALFWIN = os.environ.get("BLISS_VOY_HALFWIN", "")
SEARCH_HALFWIN = int(SEARCH_HALFWIN) if SEARCH_HALFWIN else None


def bank_best(plane, mu, npow, L, dsm, center_chan, sigma_vec, halfwin=None):
    """Max matched-filter response over the 7 templates, around center_chan."""
    best_snr, best_w = -np.inf, 0
    nrows, nchan = plane.shape
    for w in BANK_WIDTHS:
        k = lorentzian_kernel(w)
        half = k.size // 2
        hw = (nchan if halfwin is not None and halfwin < 0 else halfwin)
        if hw is None:
            lo = max(0, center_chan - half - 256)
            hi = min(nchan, center_chan + half + 256)
        else:
            lo = max(0, center_chan - hw)
            hi = min(nchan, center_chan + hw)
        sub = plane[:, lo:hi].astype(np.float64) - mu
        # convolve each row, normalise by per-row sigma
        from numpy.fft import rfft, irfft
        n = 1
        while n < sub.shape[1] + k.size - 1:
            n <<= 1
        F = rfft(sub, n=n, axis=1); K = rfft(k, n=n)
        conv = irfft(F * K[None, :], n=n, axis=1)[:, half:half + sub.shape[1]]
        snr = conv / sigma_vec[:, None]
        m = float(np.nanmax(snr))
        if m > best_snr:
            best_snr, best_w = m, w
    return best_snr, best_w


def standard_snr(plane, mu, sigma_vec, center_chan, halfwin=256):
    nrows, nchan = plane.shape
    lo = max(0, center_chan - halfwin); hi = min(nchan, center_chan + halfwin)
    sub = plane[:, lo:hi].astype(np.float64) - mu
    return float(np.nanmax(sub / sigma_vec[:, None]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--mode", choices=["coexist", "isolated", "broaden", "floor"],
                    default="isolated")
    ap.add_argument("--broaden-how", choices=["convolve", "replace"], default="convolve")
    ap.add_argument("--carrier", type=float, default=CARRIER_MHZ)
    ap.add_argument("--offset-khz", type=float, default=200.0,
                    help="coexist/isolated: how far from the carrier to inject")
    ap.add_argument("--fpc", type=int, default=0)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--drift", type=float, default=DEFAULT_DRIFT)
    ap.add_argument("--drift-resolution", type=int, default=DRIFT_RESOLUTION,
                    help="coarsen the drift search by this factor (1=finest; use "
                         "~16 for long LOFTS integrations to fit the GPU)")
    ap.add_argument("--floor-slices", type=int, default=32,
                    help="floor mode: number of clean bands to search (no injection)")
    ap.add_argument("--floor-pct", type=float, default=95.0)
    ap.add_argument("--floor-max-hits", type=int, default=5,
                    help="floor mode: slices with more hits are treated as RFI")
    ap.add_argument("--halfwin", type=int, default=None,
                    help="search half-window in channels applied to BOTH detectors in "
                         "BOTH the floor and injection paths (-1 = full slice). Omit for "
                         "legacy behaviour, in which standard and bank searched different "
                         "windows AND standard's floor and response used different windows.")
    ap.add_argument("--bank-widths", type=str, default=None,
                    help="comma-separated template widths to use as the bank, e.g. "
                         "'1,3,8,20,50,120,200,300' to add a width-200 template and "
                         "close the 120->300 gap. Default is the standard seven-template "
                         "bank. Lets you test alternative banks without editing code.")
    args = ap.parse_args()
    global SEARCH_HALFWIN
    if args.halfwin is not None:
        SEARCH_HALFWIN = int(args.halfwin)
        os.environ["BLISS_VOY_HALFWIN"] = str(SEARCH_HALFWIN)
    print("# search window: " + ("LEGACY (asymmetric: standard and bank use different windows)"
          if SEARCH_HALFWIN is None else
          ("full slice, both detectors (SYMMETRIC)" if SEARCH_HALFWIN < 0
           else "+/-%d ch, both detectors (SYMMETRIC)" % SEARCH_HALFWIN)))
    DRIFT_RESOLUTION_LOCAL = args.drift_resolution
    globals()["DRIFT_RESOLUTION"] = DRIFT_RESOLUTION_LOCAL
    if args.bank_widths:
        bw = sorted(int(x) for x in args.bank_widths.split(",") if x.strip())
        globals()["BANK_WIDTHS"] = bw
        print(f"# using custom template bank: {bw}")

    widths = FULL_WIDTHS if args.full else POC_WIDTHS
    amps = FULL_AMPS if args.full else POC_AMPS
    dev = "CuPy" if HAVE_CUPY else "NumPy(CPU)"
    print(f"# voyager_inject  mode={args.mode}  backend={dev}")
    print(f"# widths={widths}  amps(xsigma)={amps}  drift={args.drift} Hz/s")

    data, attrs = read_full(args.h5)
    T, C = data.shape
    foff = float(attrs["foff"]); fch1 = float(attrs["fch1"])
    tsamp = float(attrs["tsamp"])
    # channels moved per time row at the injected drift
    drift_ch_per_row = args.drift / (foff * 1e6) * tsamp * -1.0
    print(f"# file {T}x{C}  foff={foff*1e6:.4f} Hz  tsamp={tsamp:.3f}s  "
          f"drift={args.drift} Hz/s -> {drift_ch_per_row:.3f} ch/row")

    car_fine = int(round((args.carrier - fch1) / foff))
    off_ch = int(round(args.offset_khz * 1e-3 / abs(foff)))

    def find_clean_band(data, half=8192, exclude=None, nprobe=64):
        """Scan the array for the quietest coarse-channel-sized band: lowest
        time-collapsed peak (no bright signal) with a stable per-channel median.
        exclude: list of (center, radius) fine-channel regions to avoid.
        Restricts to REAL data channels (column power > 0): converted LOFTS files
        are ~74% zero-padding, and an all-zero band would otherwise score as the
        'cleanest' and get the injection dropped into fake data."""
        T, C = data.shape
        exclude = exclude or []
        spectrum = data.max(axis=0)                 # time-collapsed: signals show as peaks
        med = np.median(spectrum)
        col_power = np.abs(data).sum(axis=0).ravel()
        nz = np.where(col_power > 0)[0]
        lo, hi = (int(nz.min()), int(nz.max()) + 1) if nz.size else (half, C - half)
        if hi - lo < C:
            print(f"# clean-band search restricted to real channels {lo}..{hi} "
                  f"(rest is zero-padding)")
        lo = max(lo, half); hi = min(hi, C - half)
        step = max(1, (hi - lo) // nprobe)
        best_c, best_score = None, np.inf
        for c in range(lo, hi, step):
            if any(abs(c - ec) < er + half for ec, er in exclude):
                continue
            seg = spectrum[c - half:c + half]
            if np.count_nonzero(seg) < 0.9 * seg.size:
                continue
            score = float(np.percentile(seg, 99.9) - med)   # how bright is the brightest thing
            if score < best_score:
                best_score, best_c = score, c
        return best_c, best_score

    # regions to avoid: carrier, both sidebands, DC spike at band centre
    sb = int(round(22.5e-3 / abs(foff)))            # 22.5 kHz sideband offset
    avoid = [(car_fine, 2000), (car_fine + sb, 2000), (car_fine - sb, 2000),
             (C // 2, 4000)]

    # -------- floor mode: measure both detectors' false-alarm floor on the REAL
    # background, no injection. This is what makes the injection gains citable:
    # gain must be judged against the level each detector reaches on real noise.
    if args.mode == "floor":
        print(f"# FLOOR mode: up to {args.floor_slices} clean slices, no injection, "
              f"reporting {args.floor_pct:.0f}th percentile")
        print(f"# slices with > {args.floor_max_hits} hits are treated as RFI-"
              f"contaminated and reported separately")
        T_, C_ = data.shape
        spectrum = data.max(axis=0); med0 = np.median(spectrum)
        # Converted LOFTS files are zero-PADDED up to a BLISS-valid channel count, so
        # most of the array is silent zeros. Probing there gives NaN floors (see the
        # padding note in fil2h5_slice_clone.py). Detect the real-data region as the
        # channels whose column power is above zero, and only probe within it.
        col_power = np.abs(data).sum(axis=0).ravel()
        nonzero = np.where(col_power > 0)[0]
        if nonzero.size:
            real_lo, real_hi = int(nonzero.min()), int(nonzero.max()) + 1
            if real_hi - real_lo < C_:
                print(f"# real data occupies channels {real_lo}..{real_hi} of {C_} "
                      f"({100*(real_hi-real_lo)/C_:.0f}%); probing only there "
                      f"(rest is zero-padding)")
        else:
            real_lo, real_hi = 0, C_
        cand = []
        # probe window scales with the file: for a small converted slice an
        # 8192-half window can exceed the whole file (0 slices -> NaN floor).
        span = real_hi - real_lo
        half = min(8192, max(512, span // (args.floor_slices + 2)))
        if span < 4 * half:
            print(f"# WARN only {span} real channels; using half-window {half}. "
                  f"Convert a wider band for a more robust floor.")
        # probe more locations than we need, keep the quietest
        nprobe = max(args.floor_slices * 4, 48)
        step = max(1, (span - 2 * half) // nprobe)
        for c in range(real_lo + half, real_hi - half, step):
            if any(abs(c - ec) < er + half for ec, er in avoid):
                continue
            seg = spectrum[c - half:c + half]
            cand.append((float(np.percentile(seg, 99.9) - med0), c))
        cand.sort()
        picks = [c for _, c in cand[:args.floor_slices]]
        clean_std, clean_bank, raw_std, raw_bank = [], [], [], []
        tmpdir = tempfile.mkdtemp(prefix="voyfloor_")
        try:
            for i, c in enumerate(picks):
                fmhz = fch1 + c * foff
                m5 = os.path.join(tmpdir, f"f{i}.h5")
                write_modified(args.h5, data, m5)   # verbatim copy, no injection
                (plane, mu, npow, L, drate, dsm, cfch1, cfoff, hits,
                 base_fine, fpc) = slice_and_search(m5, fmhz, args.fpc)
                os.remove(m5)
                if plane.ndim != 2:
                    continue
                sigma_vec = npow / np.sqrt(L * dsm)
                mid = plane.shape[1] // 2
                _hw = SEARCH_HALFWIN if SEARCH_HALFWIN is not None else plane.shape[1] // 2
                _hws = plane.shape[1] if (SEARCH_HALFWIN is not None and SEARCH_HALFWIN < 0) else _hw
                s = standard_snr(plane, mu, sigma_vec, mid, halfwin=_hws)
                b, bw = bank_best(plane, mu, npow, L, dsm, mid, sigma_vec,
                                  halfwin=SEARCH_HALFWIN)
                nh = len(hits)
                raw_std.append(s); raw_bank.append(b)
                tag = ""
                if nh <= args.floor_max_hits:
                    clean_std.append(s); clean_bank.append(b)
                else:
                    tag = "  <- RFI, excluded from clean floor"
                print(f"  slice {i:2d} @ {fmhz:.4f} MHz: standard {s:7.2f}  "
                      f"bank {b:7.2f} (w{bw})  [{nh} hits]{tag}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        def pct(x): return float(np.percentile(x, args.floor_pct)) if x else float("nan")
        print(f"\n## real-background false-alarm floor ({args.floor_pct:.0f}th pct)")
        print(f"   RAW   (all {len(raw_std)} slices): standard {pct(raw_std):.2f}   "
              f"bank {pct(raw_bank):.2f}")
        print(f"   CLEAN ({len(clean_std)} slices, <= {args.floor_max_hits} hits): "
              f"standard {pct(clean_std):.2f}   bank {pct(clean_bank):.2f}")
        print(f"\nThe CLEAN floor is the fair one for judging injected gains: it excludes")
        print(f"bands where real RFI, not thermal noise, sets the level. A detection")
        print(f"must clear its own clean floor. Quote injected responses against these.")
        return

    if args.mode == "isolated":
        inj_chan, cleanliness = find_clean_band(data, exclude=avoid)
        print(f"# clean-band search -> fine channel {inj_chan} "
              f"(peak-excess {cleanliness:.3g} above median)")
    elif args.mode == "coexist":
        inj_chan = car_fine + off_ch              # same band, offset from carrier
    else:  # broaden
        inj_chan = car_fine

    # local noise sigma from a clean stretch near the injection (robust MAD)
    lo = max(0, inj_chan - 4000); hi = min(C, inj_chan + 4000)
    band = data[:, lo:hi]
    med = np.median(band)
    sigma_local = 1.4826 * np.median(np.abs(band - med))
    # frequency of the injection, so the search slices to ITS coarse channel
    inj_mhz = fch1 + inj_chan * foff
    print(f"# inject at fine channel {inj_chan} ({inj_mhz:.6f} MHz)  "
          f"local sigma~{sigma_local:.4g}")

    results = []
    tmpdir = tempfile.mkdtemp(prefix="voyinj_")
    try:
        for w in widths:
            for amp in amps:
                mod = data.copy()
                if args.mode == "broaden" and args.broaden_how == "convolve":
                    # Broaden the REAL carrier IN PLACE, following its drift track.
                    # The carrier moves ~2.4 ch/row, so a static frequency window
                    # would let the per-row baseline sit on the moving signal and
                    # subtract it away (the failure that gave standard~0.3). Instead,
                    # per row: locate the carrier's channel at that row, isolate its
                    # excess over a LOCAL baseline in a tight window around THAT point,
                    # spread the excess to width w (unit-sum kernel, power conserved),
                    # and write it back. Noise outside the tight window is untouched.
                    kf = lorentzian_kernel(w).astype(np.float64)
                    kf = kf / kf.sum()                       # conserve power
                    # half-window: contain the kernel plus a little slack
                    hw = max(160, kf.size // 2 + 128)
                    car_drift_cpr = args.drift / (foff * 1e6) * tsamp * -1.0
                    for t in range(T):
                        c = int(round(car_fine + car_drift_cpr * t))
                        a = max(0, c - hw); b = min(C, c + hw)
                        seg = mod[t, a:b]
                        # local baseline from the EDGES of the window (carrier is central)
                        edge = np.concatenate([seg[:hw // 2], seg[-hw // 2:]])
                        base = np.median(edge)
                        excess = seg - base
                        excess[excess < 0] = 0.0
                        if excess.sum() <= 0:
                            continue
                        k = kf
                        if k.size > seg.size:                # near array edge only
                            s = (k.size - seg.size) // 2
                            k = k[s:s + seg.size]; k = k / k.sum()
                        spread = np.convolve(excess, k, mode="same")[:seg.size]
                        # replace: baseline noise (seg-excess) + broadened signal
                        mod[t, a:b] = (seg - excess) + spread
                else:
                    if args.mode == "broaden" and args.broaden_how == "replace":
                        # remove carrier: flatten its region to the local median
                        a = max(0, car_fine - 200); b = min(C, car_fine + 200)
                        mod[:, a:b] = med
                    inject_signal(mod, inj_chan, w, amp, drift_ch_per_row, sigma_local)

                mh5 = os.path.join(tmpdir, f"m_w{w}_a{amp}.h5")
                write_modified(args.h5, mod, mh5)
                (plane, mu, npow, L, drate, dsm, cfch1, cfoff, hits,
                 base_fine, fpc) = slice_and_search(mh5, inj_mhz, args.fpc)
                os.remove(mh5)

                # diagnostic: BLISS plane shape can vary by binding version
                print(f"    [plane shape {plane.shape}, ndim {plane.ndim}, "
                      f"drate {drate.shape}, dsm {dsm.shape}]")
                if plane.ndim == 0:
                    sys.exit("plane extraction failed: got a 0-d array. The "
                             "DLPack path did not fire; check the binding's "
                             "integrated_drifts export.")
                if plane.ndim == 1:
                    # some bindings return a flat (rows*chan) buffer; reshape by drate
                    nrows = drate.shape[0]
                    if plane.size % nrows == 0:
                        plane = plane.reshape(nrows, plane.size // nrows)
                        print(f"    [reshaped to {plane.shape}]")
                    else:
                        sys.exit(f"cannot reshape flat plane size {plane.size} "
                                 f"by nrows {nrows}")
                sigma_vec = npow / np.sqrt(L * dsm)
                # injection's channel within the sliced coarse channel
                inj_local = inj_chan - base_fine
                if not (0 <= inj_local < plane.shape[1]):
                    print(f"    [WARN inj_local {inj_local} outside plane "
                          f"width {plane.shape[1]}; clamping]")
                inj_local = min(max(inj_local, 0), plane.shape[1] - 1)
                if SEARCH_HALFWIN is None:
                    s_snr = standard_snr(plane, mu, sigma_vec, inj_local)
                else:
                    _hws = plane.shape[1] if SEARCH_HALFWIN < 0 else SEARCH_HALFWIN
                    s_snr = standard_snr(plane, mu, sigma_vec, inj_local, halfwin=_hws)
                b_snr, b_w = bank_best(plane, mu, npow, L, dsm, inj_local, sigma_vec,
                                       halfwin=SEARCH_HALFWIN)
                gain = s_snr / b_snr if b_snr > 0 else float("nan")
                results.append((w, amp, s_snr, b_snr, b_w, gain, len(hits)))
                print(f"  w{w:>3} amp{amp:>4.1f}x  standard {s_snr:7.2f}   "
                      f"bank {b_snr:7.2f} (w{b_w})   gain {gain:5.2f}   "
                      f"[{len(hits)} real hits present]")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    print("\n## summary (gain = standard/bank; <1 means bank wins)")
    print(f"{'width':>6} {'amp':>5} {'standard':>9} {'bank':>8} {'winW':>5} {'gain':>6}")
    for w, amp, s, b, bw, g, nh in results:
        print(f"{w:>6} {amp:>5.1f} {s:>9.2f} {b:>8.2f} {bw:>5} {g:>6.2f}")
    print("\nNOTE: amplitudes are peak/local-sigma, NOT setigen SNR — the background")
    print("is real, so setigen's synthetic-noise SNR does not apply. Gains here are")
    print("on a REAL background and are not directly comparable to the synthetic runs.")


if __name__ == "__main__":
    main()
