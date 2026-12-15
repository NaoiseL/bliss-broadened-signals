# Known issues

Found in a code review in December 2026. None of these affect the Section 7 gain measurement as
reported; items 1 and 4 affect how far it generalises.

1. **Bank noise normalisation at higher drift rates.** With `desmear=True`, BLISS averages
   d = round(|drift| × Δt / Δf) adjacent channels per time step, which correlates neighbouring
   channels. The bank divides each template's output by the single-channel noise, which assumes
   independent channels, so wide templates read too high in rows with d > 1 (by about √d). At
   LOFAR's ±0.2 Hz/s every row has d = 1 and the normalisation is exact. Over wider drift
   ranges it raises the bank's false-alarm floor and makes the measured gain depend on the range.
   Fix: divide by σ × c(w, d), with c from the triangular correlation of desmeared noise, and
   give each template its own floor calibrated jointly to the overall false-alarm rate.

2. **`blind_hit_finder.py`: width selection.** `width_tol=0.10` picks the narrowest template
   within 10% of the best. Neighbouring templates correlate at ~0.90, so a matched signal is
   usually tagged one template too narrow (true w20 → 8, w50 → 20, w120 → 50). Fix: ~0.03.

3. **`blind_hit_finder.py`: broadband-RFI collapse.** Flags wide candidates with bank/standard
   SNR ≥ 8 as RFI, but a genuine Lorentzian of width w has a ratio of about √(πw/4) (9.7 at w120),
   so real broad signals are flagged. Run with the collapse off until a shape-based test replaces it.

4. **LOFAR channelisation.** BLISS coarse channels of 262,144 fine channels span four LOFAR
   subbands of 65,536. One mean and noise estimate covers four bandpass shapes, and internal
   subband edges are not flagged. On LOFTS0050 (Irish station) 98.6% of raw candidates were w120,
   and their positions lock to the 65,536-channel subband grid: bandpass ripple, not sky signals.
   Fix: `fpc=65536`, bandpass flattening per subband, local baseline subtraction.

5. **`blind_hit_finder.py` floor.** The default `--floor 19` is fixed. The right floor depends on
   the number of trials in each file and the drift range; calibrate it per file (e.g. on a
   time-reversed copy).
