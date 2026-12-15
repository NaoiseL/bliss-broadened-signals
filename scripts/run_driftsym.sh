#!/bin/bash
# VERSION_TAG: run-driftsym-v1
# SYMMETRIC DRIFT RE-RUN -- the last major part of the report still on the old convention.
#
# Figures 4, 5 and 6 and Appendix A1-A5 come from the original drift study, which used the
# older, more generous basis: the bank searched a kernel-sized window around the known
# injection while `standard` scanned wider, and `standard` was held to a fixed SNR>=8 bar
# rather than a matched false-alarm rate. Its ratios (the text quotes "about 4.8x at zero
# drift, falling to 4.2x at width 200") are systematically larger than the Section 7 numbers
# (3.4-3.7x at zero drift), which is why Section 8 currently carries a caveat paragraph.
#
# This re-measures the drift dependence on the SAME footing as Section 7:
#   --full-band --bank-blind --floor-pct 99  (both detectors blind, matched 1% false alarm)
#
# DRIFT RANGE: each cell must CONTAIN its injected drift, so range = |drift| + 0.5. Going
# wider than that re-introduces the smeared-off-drift-row artefact (handoff 2.43), which
# corrupts the recovered width and costs sensitivity. Total shear is 104.5 channels per Hz/s
# here, so drift 8 already smears a width-20 signal across 42x its own width.
#
# Ordered by drift ascending: the cheap, most important cells finish first.
set -u
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"; export CPATH="${CPATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
source ~/setup_bliss.sh
cd ~/bliss-project/search
RES=~/bliss-project/results
BANK="1,3,8,20,50,120,300"     # the current default bank, as in the original drift study
START=$(date +%s)

cell () {   # width drift drift_search snrs
  local W=$1 D=$2 DS=$3 SNRS=$4
  local NAME="ds_w${W}_d${D}"
  local OUT=$RES/highdrift_bank_${NAME}.csv
  local NEED=$(( 15 * $(echo "$SNRS" | tr ',' '\n' | wc -l) ))
  if [ -f "$OUT" ] && [ "$(wc -l < "$OUT")" -ge $((NEED+1)) ]; then
    echo "=== SKIP $NAME ==="; return; fi
  echo "=== $NAME  (search +/-$DS)  $(date +%H:%M:%S) ==="
  BLISS_DRIFT_SEARCH=$DS python run_highdrift.py \
    --widths $W --drifts $D --full-band --bank-blind --floor-pct 99 \
    --snr-list "$SNRS" --reps 15 --noise-frames 200 \
    --bank-widths "$BANK" --bank-tag "$NAME" 2>&1 | tail -2
  echo "    elapsed: $(( ($(date +%s)-START)/60 )) min"
}

L20="16,21,27,35,46,60,78,101,131,171,222"
L90="20,26,34,44,58,75,98,127,166,215,280"
L300="30,39,50,65,84,109,141,183,237,307,398"

for SPEC in "0 0.5" "2 2.5" "4 4.5" "8 8.5"; do
  set -- $SPEC; D=$1; DS=$2
  cell 20  $D $DS "$L20"
  cell 90  $D $DS "$L90"
  cell 300 $D $DS "$L300"
done

echo
echo "############ DONE in $(( ($(date +%s)-START)/60 )) min ############"
for D in 0 2 4 8; do for W in 20 90 300; do
  f=$RES/highdrift_bank_ds_w${W}_d${D}.csv
  [ -f "$f" ] && printf "  w=%-4s d=%-2s %s/165\n" "$W" "$D" "$(( $(wc -l < $f) - 1 ))" \
              || printf "  w=%-4s d=%-2s MISSING\n" "$W" "$D"
done; done
