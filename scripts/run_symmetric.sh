#!/bin/bash
# VERSION_TAG: run-symmetric-v2-matchedfa
#
# THE DEFINITIVE SENSITIVITY-vs-WIDTH MEASUREMENT, done symmetrically.
#
# Everything before this measured `standard` over the full clean band while the BANK only
# searched a kernel-sized window around the KNOWN injection site (2.6%-12% of the band).
# That flattered the bank and inflated every absolute gain. --bank-blind makes both
# detectors search the same volume, which is what a real deployment does.
#
# Conventions, all deliberate and matching the earlier study so numbers stay comparable:
#   --full-band       : standard scans the whole clean band (blind)
#   --bank-blind      : bank does too  <-- THE NEW BIT
#   --floor-pct 99    : BOTH detectors judged at the 99th pct of their own pure-noise
#                       response, i.e. a MATCHED 1% false-alarm rate. This replaces the
#                       earlier --std-threshold 8.0, which held `standard` to the
#                       conventional SETI bar -- ~30% stricter than its own 95th pct (~6.1)
#                       -- and inflated the gain from ~3.3x to ~5.8x. Matched FA is the
#                       defensible basis for comparing two detectors; measured across 5%,
#                       1% and 0.5% FA the gain is stable at 3.3-3.6x.
#   drift search matched per width (edge shear ~0.5 x width) so the smeared-off-drift-row
#   artefact does not corrupt the result.
#
# Ladders are per-width and span from BELOW the bank crossing to ABOVE the standard crossing,
# 24 geometric rungs, so BOTH logistic fits are bracketed. This has bitten us twice: an
# unbracketed crossing makes the fit extrapolate and returns confident nonsense.
#
# 30 reps -> intrinsic precision ~6%. Fully resumable: completed cells are skipped, and
# adding rungs later only computes the NEW frames.
set -u
source ~/setup_bliss.sh
cd ~/bliss-project/search
RES=~/bliss-project/results
BANK="1,3,8,20,50,120,300"      # the current default bank -- the report's subject
START=$(date +%s)

cell () {   # width  drift_search  ladder
  local W=$1 DS=$2 L=$3
  local NAME="sym2_current_w${W}"
  local OUT=$RES/highdrift_bank_${NAME}.csv
  local NEED=$(( 30 * $(echo "$L" | tr ',' '\n' | wc -l) ))
  if [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge $((NEED+1)) ]; then
    echo "=== SKIP $NAME ==="; return; fi
  echo "=== $NAME  drift_search=+/-$DS  $(date +%H:%M:%S) ==="
  BLISS_DRIFT_SEARCH=$DS python run_highdrift.py \
    --widths $W --drifts 0 --full-band --bank-blind --floor-pct 99 \
    --snr-list "$L" --reps 30 --noise-frames 200 \
    --bank-widths "$BANK" --bank-tag "$NAME" 2>&1 | tail -3
  echo "    elapsed: $(( ($(date +%s)-START)/60 )) min"
}

# widest first: if the night is cut short, the widest widths are the ones the project is about
cell 300 1.43 "30,34,39,45,52,59,68,78,90,103,118,135,155,178,204,234,268,308,353,405,464,532,610,700"
cell 220 1.05 "28,32,36,41,47,54,61,70,79,90,103,117,134,152,173,198,225,256,292,333,379,432,492,560"
cell 150 0.72 "25,28,32,37,42,47,54,61,69,79,90,102,116,131,149,169,192,219,248,282,321,364,414,470"
cell 90  0.43 "20,23,26,30,34,38,44,50,57,65,74,84,95,109,124,141,161,183,209,238,271,308,351,400"
cell 50  0.24 "20,23,25,29,32,37,41,47,52,59,67,75,85,96,108,122,138,155,175,198,223,251,284,320"
cell 20  0.10 "16,18,20,23,26,29,32,36,41,46,52,58,66,74,83,94,105,118,133,150,169,190,213,240"
cell 8   0.10 "12,13,15,17,19,22,24,27,31,35,39,44,49,55,62,70,79,89,100,112,126,142,160,180"
cell 3   0.10 "8,9,10,11,13,14,16,18,21,23,26,29,33,37,42,47,53,59,67,75,84,95,107,120"
cell 1   0.10 "6,7,8,9,10,11,12,14,15,17,19,22,25,28,31,35,39,44,50,56,63,71,80,90"

echo
echo "############ DONE in $(( ($(date +%s)-START)/60 )) min ############"
for W in 1 3 8 20 50 90 150 220 300; do
  f=$RES/highdrift_bank_sym2_current_w${W}.csv
  [ -f "$f" ] && echo "  w=$W: $(( $(wc -l < $f) - 1 ))/720 frames" || echo "  w=$W: MISSING"
done
