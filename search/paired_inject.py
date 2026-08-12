#!/usr/bin/env python3
# VERSION_TAG: paired-inject-v1.1 (neg-drift fix, smoke-tested)
"""
Paired dual-station broadened-signal injection harness for Stage-4 Test-B.

Injects synthetic broadened, drifting signals into COPIES of the real barycentric
IRL/SWE .bary.*.h5 backgrounds, runs BLISS (blind_hit_finder.py) independently per
station, and — AFTER the truth-blind search — associates injections to recovered
candidates. Emits a segregated truth sidecar and a recovery/association table.

CPU-COMPATIBLE: uses only numpy + h5py + blissdedrift's CPU path. No cupy/CUDA here;
the search is delegated to blind_hit_finder.py, which itself falls back to CPU.

PAIRED COORDINATE CONVENTION (the important bit)
------------------------------------------------
A shared event is defined by:
  - f_ref_MHz : a common PHYSICAL reference frequency (barycentric frame)
  - t_ref_MJD : a common reference epoch (MJD)
  - drift_Hz_s: the signed PHYSICAL drift df/dt (same physical value at both stations)
Each station's injected first-integration frequency is computed FROM ITS OWN header:
  f_station_firstrow = f_ref_MHz + drift_Hz_s * (tstart_station - t_ref_MJD)*86400 / 1e6
i.e. we propagate the common physical tone to each station's own tstart using the
signed drift, then place it at that station's own (fch1, foff) channel grid. Stations
are therefore NOT injected at matching channel indices or identical first-row freqs.

SIGNAL CONVENTION
-----------------
profile: 'lorentzian' (default), 'gaussian', or 'box'.
FWHM: full-width-half-maximum, specified in Hz (converted to channels via each
  station's own foff). WIDTH in channels = round(FWHM_Hz / |foff_Hz|).
normalization: the injected profile PEAK amplitude is set so the requested strength
  (peak S/N) equals amp_peak / sigma_local, where sigma_local is the robust per-channel
  noise std estimated from the background column region at the injection site.
strength: requested peak signal-to-noise (per-integration, at the brightest row).
"""
import os, sys, json, argparse, shutil, hashlib, csv
import numpy as np
import h5py

# ---------- profiles ----------
def _profile(width_ch, kind, n=None):
    if width_ch < 1: width_ch = 1
    if n is None:
        n = int(max(9, round(width_ch * 8) | 1))
    x = np.arange(n) - n // 2
    if kind == "lorentzian":
        g = (width_ch / 2.0)**2 / (x**2 + (width_ch / 2.0)**2)
    elif kind == "gaussian":
        s = width_ch / 2.3548200450309493  # FWHM -> sigma
        g = np.exp(-0.5 * (x / s)**2)
    elif kind == "box":
        g = (np.abs(x) <= width_ch / 2.0).astype(float)
    else:
        raise ValueError(f"unknown profile {kind}")
    return g / g.max()  # peak-normalised: peak == 1

# ---------- h5 helpers ----------
def read_header(h5):
    with h5py.File(h5, "r") as f:
        d = f["data"]
        return dict(fch1=float(d.attrs["fch1"]), foff=float(d.attrs["foff"]),
                    nchans=int(d.attrs["nchans"]), tstart=float(d.attrs["tstart"]),
                    tsamp=float(d.attrs.get("tsamp", 0.0)), nifs=int(d.attrs.get("nifs", 1)),
                    shape=tuple(d.shape))

def copy_h5(src, dst):
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copyfile(src, dst)  # preserves all scientific metadata & geometry verbatim

def robust_sigma(col_block):
    # MAD-based robust std over a background block (time x few channels)
    med = np.median(col_block)
    mad = np.median(np.abs(col_block - med))
    return 1.4826 * mad + 1e-12

def station_firstrow_freq(f_ref_MHz, drift_Hz_s, tstart_station, t_ref_MJD):
    dt_s = (tstart_station - t_ref_MJD) * 86400.0
    return f_ref_MHz + (drift_Hz_s * dt_s) / 1e6  # Hz/s * s = Hz -> /1e6 MHz

def inject_one(h5_path, station, ev, rng):
    """Inject one event into h5_path (a COPY) in place. Returns truth dict."""
    hdr = read_header(h5_path)
    fch1, foff, nchans = hdr["fch1"], hdr["foff"], hdr["nchans"]
    tstart, tsamp = hdr["tstart"], hdr["tsamp"]
    foff_Hz = foff * 1e6

    # width in channels from FWHM in Hz (station-specific via its own foff)
    width_ch = max(1, int(round(ev["fwhm_Hz"] / abs(foff_Hz))))

    # station's first-row physical frequency for this shared event
    f_first = station_firstrow_freq(ev["f_ref_MHz"], ev["drift_Hz_s"], tstart, ev["t_ref_MJD"])
    chan0 = (f_first - fch1) / foff  # fractional channel index at first row
    chan0i = int(round(chan0))
    if not (0 <= chan0i < nchans):
        return dict(**_truth_common(ev, station), width_ch=width_ch,
                    f_first_MHz=f_first, chan0=chan0i, injected=False,
                    reason="off-band at this station")

    # signed drift in channels per time row: df/dt [Hz/s] * tsamp [s] / foff [Hz/ch]
    drift_ch_per_row = (ev["drift_Hz_s"] * tsamp) / foff_Hz

    prof = _profile(width_ch, ev["profile"])
    half = len(prof) // 2

    with h5py.File(h5_path, "r+") as f:
        d = f["data"]
        # data shape (time, [nif], chan); handle nif axis if present
        arr = d
        nt = arr.shape[0]
        # estimate local noise from a background block near chan0 (few cols, all time)
        lo = max(0, chan0i - 200); hi = min(nchans, chan0i + 200)
        # read a strip to estimate sigma (works for (t,chan) or (t,1,chan))
        if arr.ndim == 2:
            strip = arr[:, lo:hi]
        else:
            strip = arr[:, 0, lo:hi]
        sigma_local = robust_sigma(np.asarray(strip, dtype=np.float64))
        amp_peak = ev["strength"] * sigma_local  # peak S/N * sigma

        for t in range(nt):
            c = int(round(chan0 + drift_ch_per_row * t))
            a = c - half; b = c + half + 1
            pa = 0; pb = len(prof)
            if a < 0: pa = -a; a = 0
            if b > nchans: pb -= (b - nchans); b = nchans
            if a >= b: continue
            add = (amp_peak * prof[pa:pb]).astype(arr.dtype)
            if arr.ndim == 2:
                arr[t, a:b] = arr[t, a:b] + add
            else:
                arr[t, 0, a:b] = arr[t, 0, a:b] + add

    return dict(**_truth_common(ev, station), width_ch=width_ch,
                f_first_MHz=f_first, chan0=chan0i, sigma_local=float(sigma_local),
                amp_peak=float(amp_peak), drift_ch_per_row=float(drift_ch_per_row),
                injected=True, reason="")

def _truth_common(ev, station):
    return dict(event_id=ev["event_id"], station=station, profile=ev["profile"],
                fwhm_Hz=ev["fwhm_Hz"], strength=ev["strength"],
                f_ref_MHz=ev["f_ref_MHz"], t_ref_MJD=ev["t_ref_MJD"],
                drift_Hz_s=ev["drift_Hz_s"], seed=ev["seed"],
                background_block=ev["background_block"], split=ev["split"])

# ---------- event grid ----------
def build_events(args, rng):
    fwhms = [float(x) for x in args.fwhm_Hz_list.split(",")]
    strengths = [float(x) for x in args.strengths.split(",")]
    freqs = [float(x) for x in args.freqs_MHz.split(",")]
    drifts = [float(x) for x in args.drifts.split(",")]
    events = []; eid = 0
    for blk in range(args.n_blocks):
        split = "calibration" if blk < args.n_cal_blocks else "evaluation"
        for f0 in freqs:
            for w in fwhms:
                for s in strengths:
                    for dr in drifts:
                        eid += 1
                        events.append(dict(
                            event_id=f"ev{eid:05d}", f_ref_MHz=f0, fwhm_Hz=w,
                            strength=s, drift_Hz_s=dr, profile=args.profile,
                            t_ref_MJD=args.t_ref_MJD, seed=int(rng.integers(1, 2**31)),
                            background_block=blk, split=split))
    return events

# ---------- association (AFTER search) ----------
def associate(truth_rows, cand_csv, station, ftol_kHz, dtol_Hz_s):
    """Link each injected truth event to recovered candidates by freq+drift.
    Preserves ALL matches (ambiguous kept), and unrecovered = explicit miss."""
    import pandas as pd
    out = []
    try:
        c = pd.read_csv(cand_csv)
    except Exception:
        c = None
    for tr in truth_rows:
        if tr["station"] != station or not tr.get("injected", False):
            continue
        matches = []
        if c is not None and len(c):
            df = abs(c.FREQ_MHZ - tr["f_first_MHz"]) * 1e3  # kHz
            dd = abs(c.DR_HZ_S - tr["drift_Hz_s"])
            m = c[(df <= ftol_kHz) & (dd <= dtol_Hz_s)]
            for _, r in m.iterrows():
                matches.append(dict(
                    cand_freq_MHz=float(r.FREQ_MHZ), cand_dr=float(r.DR_HZ_S),
                    cand_width=int(r.WIDTH), cand_bank_snr=float(r.BANK_SNR),
                    cand_flag=(r.FLAG if isinstance(r.FLAG, str) else ""),
                    sep_kHz=float(abs(r.FREQ_MHZ - tr["f_first_MHz"]) * 1e3)))
        if matches:
            for k, mm in enumerate(matches):
                out.append(dict(event_id=tr["event_id"], station=station,
                                recovered=True, n_assoc=len(matches), assoc_rank=k,
                                **mm))
        else:
            out.append(dict(event_id=tr["event_id"], station=station,
                            recovered=False, n_assoc=0, assoc_rank=-1))
    return out

# ---------- main ----------
def main():
    # allow leading-negative comma lists like --drifts -0.06,0.06 (argparse quirk)
    import sys as _sys
    _fixed=[]; _i=0
    while _i < len(_sys.argv):
        _a=_sys.argv[_i]
        if _a in ("--drifts","--freqs-MHz","--strengths","--fwhm-Hz-list") and _i+1 < len(_sys.argv):
            _fixed.append(_a+"="+_sys.argv[_i+1]); _i+=2; continue
        _fixed.append(_a); _i+=1
    _sys.argv=_fixed
    ap = argparse.ArgumentParser(description="Paired IRL/SWE broadened-signal injection harness")
    ap.add_argument("--irl-h5", required=True, help="source IRL .bary.*.h5 (not modified)")
    ap.add_argument("--swe-h5", required=True, help="source SWE .bary.*.h5 (not modified)")
    ap.add_argument("--outdir", required=True, help="dir for injected copies + truth/recovery")
    ap.add_argument("--t-ref-MJD", type=float, required=True,
                    help="common reference epoch (MJD); e.g. min(tstart) of the pair")
    ap.add_argument("--profile", default="lorentzian", choices=["lorentzian","gaussian","box"])
    ap.add_argument("--fwhm-Hz-list", default="10,20,30,50,75,100")
    ap.add_argument("--strengths", default="8,15,30,60")
    ap.add_argument("--freqs-MHz", required=True,
                    help="comma list of common reference freqs in the shared overlap band")
    ap.add_argument("--drifts", default="-0.18,-0.06,0.06,0.18",
                    help="signed physical drifts (Hz/s), within +/-0.2")
    ap.add_argument("--n-blocks", type=int, default=2)
    ap.add_argument("--n-cal-blocks", type=int, default=1,
                    help="first N blocks are 'calibration', rest 'evaluation'")
    ap.add_argument("--seed", type=int, default=20260811)
    ap.add_argument("--assoc-ftol-kHz", type=float, default=0.3)
    ap.add_argument("--assoc-dtol-Hz-s", type=float, default=0.007)
    ap.add_argument("--search", action="store_true",
                    help="also run blind_hit_finder.py per station (CPU ok) and associate")
    ap.add_argument("--blind-hit-finder", default="./blind_hit_finder.py")
    ap.add_argument("--drift", default="0.2"); ap.add_argument("--floor", default="20")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    events = build_events(args, rng)

    irl_hdr = read_header(args.irl_h5); swe_hdr = read_header(args.swe_h5)
    print(f"# IRL fch1={irl_hdr['fch1']:.5f} tstart={irl_hdr['tstart']:.8f}")
    print(f"# SWE fch1={swe_hdr['fch1']:.5f} tstart={swe_hdr['tstart']:.8f}")
    print(f"# {len(events)} shared events; injecting into per-station copies")

    # one injected copy per station holding ALL events (blocks distinguish subsets)
    irl_copy = os.path.join(args.outdir, "IRL_injected.bary.h5")
    swe_copy = os.path.join(args.outdir, "SWE_injected.bary.h5")
    copy_h5(args.irl_h5, irl_copy); copy_h5(args.swe_h5, swe_copy)

    truth = []
    for ev in events:
        truth.append(inject_one(irl_copy, "IRL", ev, rng))
        truth.append(inject_one(swe_copy, "SWE", ev, rng))

    # write truth sidecar
    tpath = os.path.join(args.outdir, "truth.csv")
    keys = ["event_id","station","profile","fwhm_Hz","width_ch","strength",
            "f_ref_MHz","t_ref_MJD","f_first_MHz","chan0","drift_Hz_s",
            "drift_ch_per_row","sigma_local","amp_peak","seed",
            "background_block","split","injected","reason"]
    with open(tpath, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in truth: w.writerow(r)
    print(f"# wrote {tpath} ({len(truth)} rows)")

    if args.search:
        import subprocess
        for st, h5c in [("IRL", irl_copy), ("SWE", swe_copy)]:
            cand = os.path.join(args.outdir, f"{st}_injected_bank.csv")
            cmd = [sys.executable, args.blind_hit_finder, h5c,
                   "--drift", args.drift, "--floor", args.floor,
                   "--obs", f"testB_{st}", "--station", st, "--csv", cand]
            print("#", " ".join(cmd))
            # truth-blind: the search sees only the h5, never the truth file
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")  # force CPU
            subprocess.run(cmd, check=True, env=env)
        # associate AFTER both catalogs exist
        recs = []
        for st in ["IRL","SWE"]:
            cand = os.path.join(args.outdir, f"{st}_injected_bank.raw.csv")
            if not os.path.exists(cand):
                cand = os.path.join(args.outdir, f"{st}_injected_bank.csv")
            recs += associate(truth, cand, st, args.assoc_ftol_kHz, args.assoc_dtol_Hz_s)
        rpath = os.path.join(args.outdir, "recovery.csv")
        rkeys = ["event_id","station","recovered","n_assoc","assoc_rank",
                 "cand_freq_MHz","cand_dr","cand_width","cand_bank_snr","cand_flag","sep_kHz"]
        with open(rpath, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rkeys, extrasaction="ignore"); w.writeheader()
            for r in recs: w.writerow(r)
        print(f"# wrote {rpath} ({len(recs)} association rows; misses preserved)")

    # write a conventions + provenance sidecar
    meta = dict(version="paired-inject-v1", t_ref_MJD=args.t_ref_MJD,
                profile=args.profile, fwhm_Hz=args.fwhm_Hz_list, strengths=args.strengths,
                freqs_MHz=args.freqs_MHz, drifts=args.drifts, seed=args.seed,
                assoc_ftol_kHz=args.assoc_ftol_kHz, assoc_dtol_Hz_s=args.assoc_dtol_Hz_s,
                irl_header=irl_hdr, swe_header=swe_hdr,
                frozen_search=dict(drift=args.drift, floor=args.floor,
                                   bank="1,3,8,20,50,120"))
    with open(os.path.join(args.outdir, "conventions.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print("# wrote conventions.json")

if __name__ == "__main__":
    main()
