> **Status: work in progress.** This is not a final release. The search, its
> conventions, and the output schema may still change as the dual-site analysis
> develops — pin the commit hash you use for reproducibility.

# bliss-broadened-signals

Search for **spectrally broadened, drifting** narrowband signals in LOFAR/Voyager
filterbank data, built on top of BLISS. Part of the Breakthrough Listen LOFAR
dual-site technosignature work (Naoise Lowry, Univ. Galway; supervisors Vishal
Gajjar, Aaron Golden, Owen Johnson).

Standard narrowband searches (e.g. turboSETI) assume the signal sits in one channel.
If a signal is broadened — e.g. by plasma scattering in the transmitter's stellar
system — its power spreads across many channels and a single-channel search loses
sensitivity. This code adds a **bank of Lorentzian matched-filter templates** of
increasing width on top of BLISS's GPU dedrift, so broadened signals are recovered
while keeping the standard single-channel statistic for comparison.

---

## What you actually run

The main tool is **`search/blind_hit_finder.py`**. Point it at a `.h5` filterbank,
it searches every coarse channel over drift rate **and** spectral width, and writes a
candidate table (CSV). Everything else in the repo either prepares its input,
validates the method, or checks its output — you do not need to read or re-implement
anything to use it.

Typical end-to-end run:

```bash
# 0. one-time: install BLISS (see Requirements) and `source` your env

# 1. if your data is .fil, convert to a BLISS-readable .h5 first
python search/fil2h5_slice_clone.py IN.fil \
    --template YOUR_KNOWN_GOOD.h5 --f-start 109.0 --f-stop 110.0 \
    --source B0329+54 --out obs.h5

# 2. run the broadened-signal search
python search/blind_hit_finder.py obs.h5 \
    --drift 0.2 --floor 20 --obs OBSID --station SWE --csv obs_bank.csv

# 3. (optional) cross-check recovery against a turboSETI .dat for the same file
python analysis/analyze_bank_v3.py obs_bank.csv turboseti_hits.dat obs.h5
```

Step 2 writes `obs_bank.csv` (RFI-collapsed candidates) and `obs_bank.raw.csv`
(every candidate, uncollapsed). Those CSVs are the product — for the dual-site work,
run the same command on the matched Ireland and Sweden files and compare the two
tables.

`blind_hit_finder.py --help` lists all options. The important ones:
`--drift D` (symmetric drift half-range ±D Hz/s), `--floor` (SNR threshold),
`--station IRL|SWE`, `--obs`, `--csv`. GPU is used automatically if `cupy` is present;
it falls back to CPU otherwise (slow on full files).

---

## Reproducing the report's results

The gain curve in the Stage 2 report (Section 7 / Figure 2: sensitivity gain over standard
BLISS versus signal width, at zero drift) comes from `run_highdrift.py`:

```bash
bash scripts/run_symmetric.sh         # ~2 h on an RTX 2080 Ti; resumable
python analysis/analyse_symmetric.py  # SNR50s, bootstrap CIs, gain per width
```

Expected: gain ≈ 1.03× (w1), 1.45× (w3), 1.89× (w8), 2.49× (w20), 3.24× (w50), 3.65× (w90).

| Setting | Value | Why |
|---|---|---|
| Search volume | `--full-band --bank-blind` | both detectors search the whole clean band blind |
| False-alarm rate | `--floor-pct 99`, 200 noise frames | each detector at the 99th percentile of its own pure-noise response (matched 1%) |
| Drift search | matched per width (±0.10 Hz/s at w≤20, ±0.24 at w50, ±0.43 at w90) | the gain depends on the drift range; always quote it |
| Trials | 30 reps × 24 geometric SNR rungs per width | both detection curves bracketed |

The drift study (Figure 6) is `scripts/run_driftsym.sh` + `analysis/analyse_driftsym.py`
(drift search = |drift| + 0.5 Hz/s). The shell scripts and the analysis/figure scripts
assume the cluster layout (`~/bliss-project/search`, results under
`/home/lowryn/bliss-project/results/`): edit the `cd` line and the `RES` line at the top.

Pitfalls that have each produced a wrong number at least once: an unequal search volume
(one detector windowed around the known injection), unequal false-alarm bars (a fixed
SNR ≥ 8 for the standard search inflates the gain to ~5.5–5.8×), an unstated drift range,
and SNR ladders that do not bracket the transition (`analyse_symmetric.py` flags these).

---

## Files

Layout: `search/` holds the search and the measurement harness, `analysis/` turns their
output into numbers, `figures/` draws the report's figures, `scripts/` runs the cluster jobs.

| file | role |
|---|---|
| `search/blind_hit_finder.py` | **main search** — blind broadened-signal detection on real data, per-station CSV export |
| `search/fil2h5_slice_clone.py` | `.fil` → `.h5` converter (BLISS reads `.h5`); needs a known-good template `.h5` |
| `search/run_highdrift.py` | synthetic bank-efficiency harness (gain vs width and drift) — documents/validates the method |
| `search/voyager_inject.py` | injects a known broadened signal into the **real** Voyager background and checks recovery |
| `search/paired_inject.py` | paired dual-station injections for the coincidence stage |
| `search/test_refine_core.py`, `test_v4_core.py` | self-contained unit tests (no BLISS/GPU needed) |
| `scripts/run_symmetric.sh`, `analysis/analyse_symmetric.py` | the report's headline gain curve (Section 7) |
| `scripts/run_driftsym.sh`, `analysis/analyse_driftsym.py` | drift dependence on the same basis (Figure 6) |
| `analysis/verify_banks.py`, `analysis/compare_banks.py` | independent SNR50 recompute and paired bank-vs-bank comparison (Section 8.9) |
| `analysis/analyze_bank_candidates.py` | candidate-population summary + turboSETI cross-match for a real file |
| `analysis/analyze_bank_v3.py` | turboSETI recovery restricted to the band the bank searches |
| `figures/make_figure1.py`, `make_drift_figure.py`, `make_bank_figure3.py`, `make_realdata_figure.py` | report Figures 1 & 3, 6, 8, 10 |
| `requirements.txt` | Python dependencies (BLISS installed separately) |
---

## Requirements

- **BLISS** (`blissdedrift`) — the GPU dedrift backend, built from source (C++), not on
  PyPI. Install it separately; `requirements.txt` lists the rest.
- Python: `numpy pandas h5py astropy blimpy setigen` (+ `matplotlib scipy` for figures).
  Optional `cupy` for GPU. Full pinned list in `requirements.txt`.
- Verify the install with the two tests (they need only numpy/pandas):
  ```bash
  cd search && python3 test_refine_core.py && python3 test_v4_core.py
  ```
  Expect `ALL v4 TESTS PASS` and no `FAIL`.

---

## Output schema & conventions

CSV columns (stable):
`OBS, CANDIDATE_ID, STATION, FREQ_MHZ, DR_HZ_S, WIDTH, WIDTH_HZ, CHAN_BW_HZ, BANK_SNR,
STANDARD_SNR, DETECTED, FLAG, TEMPLATES_SKIPPED`

- **Frequency epoch:** `FREQ_MHZ` is referenced to the **first integration** (start of
  the scan).
- **Drift sign:** positive `DR_HZ_S` = frequency **increasing** with time (for foff > 0).
- **Width:** `WIDTH` is the selected template's nominal **Lorentzian FWHM in channels**
  (bank-quantised to {1, 3, 8, 20, 50, 120}); `WIDTH_HZ = WIDTH × CHAN_BW_HZ`.
- **Statistics:** `BANK_SNR` = best unit-L2 matched-template response / noise σ at the
  candidate; `STANDARD_SNR` = single-channel response at the same pixel (what a plain
  narrowband search sees). Kernels are unit-L2 normalised, so `BANK_SNR` is directly
  comparable across widths while the drift search stays within about ±0.25 Hz/s
  (wider ranges: see `KNOWN_ISSUES.md`).
- **`FLAG`** ∈ { "" (genuine drifting candidate), `zero_drift`, `dc_spike`,
  `broadband_rfi` }. A wide candidate is called `broadband_rfi` only if
  `BANK_SNR / STANDARD_SNR ≥ 8`, and contiguous RFI is merged into one region. This
  test can flag genuine signals wider than about 100 channels (see `KNOWN_ISSUES.md`).

---

## Status

Validated on synthetic and Voyager backgrounds and cross-checked against turboSETI on a
real LOFAR file (~69% recovery of in-band narrowband hits, 79% of the bright ones; the
shortfall is turboSETI's sub-floor tail plus the coarse-channel rolloff edges the search
does not cover). Single-file real-data output is a **candidate list, not a detection
claim** — the dual-site coincidence step is the RFI-rejection layer.
