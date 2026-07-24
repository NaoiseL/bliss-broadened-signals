# bliss-broadened-signals

Extending **BLISS** (Breakthrough Listen's GPU dedrifting search) to detect
**spectrally broadened** drifting technosignatures, not just classic narrowband
ones.

A matched-filter template bank is added on top of BLISS's dedrifted plane and
characterised against a measured false-alarm floor. Validated on synthetic
injections and on real Voyager-1 data.

- **BLISS upstream:** https://github.com/UCBerkeleySETI/bliss
- **Motivation:** Gajjar & Brown (2026), *Exo-IPM Scattering as a Hidden
  Gatekeeper of Narrowband Technosignatures*, ApJ **999**:210
  ([doi:10.3847/1538-4357/ae3d33](https://doi.org/10.3847/1538-4357/ae3d33))

---

## Why

Turbulence in a host star's interplanetary medium scatters a narrowband
transmission, redistributing power from a sharp δ-function into Lorentzian
wings. Gajjar & Brown find >30% of nearby systems broaden a signal beyond 10 Hz
at 1 GHz, and ~60% beyond 100 Hz at 100 MHz. A 1 Hz carrier broadened to 10 Hz
retains only **6%** of its peak SNR.

BLISS integrates along the drift track over *time*, but never across *frequency
width* — so that wing power is discarded. Gajjar & Brown recommend pipelines
deploy "width-aware matched filters spanning both Doppler drift and spectral
broadening". This repository implements and characterises that.

## Headline results

**Recovered sensitivity at zero drift** — bank SNR₅₀ vs standard SNR₅₀, judged
against a false-alarm floor measured with the identical search on pure noise:

| width (ch) | 10 | 20 | 30 | 50 | 100 | 200 | 300 |
|---|---|---|---|---|---|---|---|
| gain | 1.37× | 2.32× | 2.60× | 3.26× | 4.06× | 4.55× | 5.13× |

Rises monotonically as `width^0.36`, no plateau. Bootstrap CIs ±1–3%,
non-overlapping.

**Recovery ceiling.** Measured `L2/peak = 0.89·√w`, empirically confirming the
`√Δν_sb` matched-filtering recovery anticipated by Gajjar & Brown. The bank
reaches 30–45% of this ceiling and never exceeds it.

**Drift.** Dedrifting averages noise along each tilted track (`desmear`), so
per-row noise falls as `1/√n_desmear`; wide signals fill that band and benefit.
Consequently standard BLISS is *not* peak-limited — maximising over ~490 drift
rows already gives it near-L2 width scaling (measured exponent 0.54 vs 0.5
optimum, 1.0 peak-limited). The bank's advantage erodes gently with drift
(~4.8× → ~4.2× at w=200 out to 2 Hz/s), and the erosion is the standard search
catching up, not the bank degrading.

**High drift (0-10 Hz/s).** The drift study was extended to the range real
surveys search (16,200 frames, own in-run floor). Standard BLISS has an *optimum*
drift beyond which further smearing dilutes a signal faster than desmearing
recovers it -- well resolved for narrow widths, where any drift hurts (w1: 5.6 ->
24.1 from 0 to 10 Hz/s). The bank shows no such turnover anywhere in 0-10 Hz/s.
Because drift smears a signal over ~65 channels at 10 Hz/s, narrow signals are
progressively converted into the bank's regime: at zero drift the bank is far
worse than standard on them; by 10 Hz/s it has drawn level (1.11-1.17x, though
bootstrap intervals overlap, so parity rather than advantage is the defensible
claim). Restricted to detections, the winning template follows the drift smear
rather than the injected width.

**Populated bands.** The bank's widest templates reach ±18k channels, exceeding
the ~6000-channel signal spacing, so neighbours leak into the target window
(faint-target false rate 0.24 → 0.80 with occupancy). Bounding each template's
window at the nearest-neighbour distance removes the leak at no cost on
isolated signals. Standard BLISS needs no such fix (noise estimate inflates only
~1.2% at 16 signals/frame).

**Real data (Voyager-1).** Standard BLISS recovers the carrier at
**8419.5427 MHz, drift −0.367 Hz/s**, plus both ±22.5 kHz sidebands.
Reconstructing SNR at the hit's own location from the extracted plane reproduces
BLISS's reported hit SNR to **0.000%** — closing the last outstanding
assumption on real data. The bank peaks at the template matching the carrier's
effective width (w3), reaching 95% of the ceiling without exceeding it -- the
correct answer for an unmodulated tone with no wings to reclaim.

The sidebands are the more useful case: they carry telemetry modulation, so they
are genuinely ~40x broader than the carrier, and the bank's response peaks
cleanly at **w120** for both. Measured independently, the two agree to ~1.5% at
every template. There the bank recovers **2.70x and 2.83x** over the standard
search, ~28% of that width's ceiling and consistent with the 30-45% found on
synthetic injections. This is the first demonstration of the intended gain on a
genuinely broadened signal in real data, and it doubles as a width measurement:
the bank correctly separates two features in the same file whose widths differ by
a factor of ~40.

---

## Repository layout

```
search/          analysis + run scripts (the bulk of the code)
simulations/     signal-generation helpers
results/         CSVs and figures
data/            voyager/ real .h5 (keep) + regenerable synthetic frames (skip)
archive/         superseded scripts — see "Superseded" below
docs/            report, handoff notes
figures/         report figures
```

`archive/` and `data/` are listed in `.gitignore`: superseded code is kept locally
for provenance but not published, and the real Voyager `.h5` files are far too
large for GitHub (~130 MB each) while synthetic frames are regenerable.

## Environment

Runs on the Breakthrough Listen GPU node `blc00`.

```bash
bash                        # default shell is sh, where `source` fails
source ~/setup_bliss.sh     # conda env `bliss-build`, Python 3.10, CUDA 11.7
```

BLISS is built from source with the GPU path enabled (RTX 2080 Ti, 11 GB,
shared). A CPU-only build works for everything except the heavy sweeps.

Heavy runs are launched under `tmux` and are **resumable** — every script writes
its CSV after each frame and skips completed cells on restart:

```bash
tmux new -s <name> bash
cd ~/bliss-project/search ; source ~/setup_bliss.sh
BLISS_WORKERS=3 python <script>.py 2>&1 | tee -a ~/bliss-project/results/<name>_log.txt
```

---

## Scripts

### Core results

| Script | Produces |
|---|---|
| `run_gain_refined_fixed.py` | Zero-drift gain vs width (the headline table), logistic fits + bootstrap CIs |
| `run_drift_detectability_fixed.py` | Standard & bank thresholds across the width × drift grid |
| `run_drift_gain_fixed.py` | Matched-filter advantage vs drift |
| `run_bank_drift_fixed.py` | Bank threshold vs (width, drift); the smear-to-width collapse |
| `run_multisignal_v2.py` | Multi-signal with the bounded-window bank (`bank_unbound` vs `bank_bound`) |
| `run_highdrift.py` | Extension to injected drift rates 0–10 Hz/s, with an in-run floor |

### Real data (Voyager)

| Script | Does |
|---|---|
| `voyager_recon.py` | Full-band standard search + plane-extraction gate |
| `voyager_recon_sliced.py` | Same, re-channelised and sliced to the carrier — seconds on GPU |
| `voyager_bank_check.py` | Runs the 7-template bank at the carrier's location |
| `blind_hit_finder.py` | Blind scan of the whole plane → deconfused candidates (freq, drift, width, SNR) |

### Generation and reference

| Script | Does |
|---|---|
| `run_detailed_sweep.py` | The authoritative `profile_area` + `make_frame` injection path — every other script copies its generation code |
| `make_multisignal.py` | Multi-signal frame generator (spacing rule, clutter mix, 3 noise estimators) |
| `matched_filter_prototype.py` | First matched filter on the plane; extraction cross-check + width-1 control |
| `measure_ceiling.py` | peak / L2 / L1 and the L2/peak headroom per width (no BLISS) |
| `run_overnight_gpu2.py` | Reference for the proven GPU pipeline (`_to_cupy`, `fftconv_rows`) |
| `plot_gain_curve.py`, `replot_contour.py` | Figure generation |

### Superseded — in `archive/`, do not use

`run_overnight*.py` (pre-fix), `run_gain_refined.py`, unfixed `run_drift_*.py`,
`run_bank_drift.py`, `run_multisignal.py` (v1). All carry the **windowing bug**:
the bank was searched around the standard search's brightest pixel rather than
the signal's known location, which produced a spurious gain plateau near 2.4×.

---

## Key results files

Current: `refined_gain_fit.csv`, `refined_gain.csv`, `drift_detect_fixed.csv`,
`drift_detect_thresholds.csv`, `drift_gain_fit.csv`, `bank_drift_fixed_fit.csv`,
`multisig_v2.csv`, `gainfix_noise.csv`, `voyager_blind_candidates.csv`,
`highdrift.csv`, `highdrift_thresholds.csv`, `highdrift_noise.csv`.

Superseded (windowed bug): `drift_detect.csv`, `drift_gain.csv`,
`bank_drift.csv`, `overnight_*`, `winfix_*`, `recovery*`, `multisig.csv`.

## Standing constants

Frame **262144** channels × **16** time samples · **DF = 2.7939677 Hz** ·
**DT = 18.253611 s** · **FCH1 = 1500 MHz** · chi² noise mean 10.0 ·
clean band **[52429, 209715]** (20% roll-off flagged each side) · signal at
centre channel 131072 · equal total power via `area_w1 / profile_area(width)` ·
detection threshold SNR 8 · frequency reflection `bliss_freq = 2·fch1 − setigen_freq`,
`bliss_drift = −setigen_drift` · bank widths **[1, 3, 8, 20, 50, 120, 300]** ·
standard noise floor ~5.7, bank floor ~18.5 (95th pct).

---

## Gotchas

- **`source` needs bash.** The default shell is `sh`, where it fails. Type `bash` first.
- **CuPy plane reads.** Use
  `try: cp.from_dlpack(x) except: cp.from_dlpack(x.__dlpack__())`, and
  `cp.asnumpy()` for device→host. A plain `to_numpy` on a device array
  **deadlocks** under the spawned CUDA context.
- **The false-alarm floor is per-run, not a constant.** Widening the drift range
  adds candidate rows (490 at ±2.5, 1961 at ±10 Hz/s) and gives noise more
  chances to fluke, so the bank floor climbs 18.55 → 24.05 → 30.25. Each run
  must measure its own floor; thresholds are comparable *within* a run, not
  across runs.
- **Memory at wide drift ranges.** A ±10.5 Hz/s plane is ~2 GB on the card.
  Reduce over drift-row chunks rather than materialising full-band copies, and
  drop `BLISS_WORKERS` to 2.
- **Real `.h5` differ from synthetic.** Voyager files are 1,048,576 channels
  with *descending* `foff` at ~8419 MHz, so nothing may assume the synthetic
  `fch1`/`foff` constants or the frequency reflection.

## Known issues

- `plot_gain_curve.py` still has the **pre-correction** numbers hardcoded
  (`bank = [9, 50, 62.5, 45, 87.5, 135]`, "plateau" wording, 18.7 floor). It
  contradicts the current results — update before regenerating any figure.
- `voyager_test.py` uses dict-style hit access (`h.get('frequency')`); the
  bindings expose attributes (`.start_freq_MHz`, `.snr`,
  `.drift_rate_Hz_per_sec`). Fixed in the `voyager_*` scripts above.
- The blind hit-finder's false-alarm floor is a scalar; the drift/template
  structure of the real floor is not yet characterised.
- `run_highdrift.py`'s template plot medians over *all* frames, including
  non-detections. At low detection fraction the "winning" template is a noise
  fluke and wide templates fluke highest, so its zero-drift column is not
  physical -- restrict to `bank >= floor` before drawing conclusions.
- `voyager_bank_check.py`'s verdict logic assumes a narrowband target, so it
  prints a spurious CHECK when pointed at a (genuinely broad) sideband. The
  numbers are unaffected.

## Status and next steps

The bank is characterised, validated and demonstrated on real data. It is an
**addition alongside** standard BLISS, not a replacement — standard keeps
narrowband and mildly broadened signals at a far lower threshold.

1. Re-measure the false-alarm floor on real data (against RFI, not synthetic noise).
2. Optimise bank spacing — the 7 templates were never tuned.
3. Port the filter into the BLISS C++ pipeline, at the `hit_search` insertion
   point between `integrate_drifts` and `protohit_search`, carrying the
   neighbour-aware windowing requirement with it.

---

*Internship project, University of Galway / SETI Institute · supervised by
Dr. Aaron Golden, with Dr. Vishal Gajjar and Owen Johnson.*
