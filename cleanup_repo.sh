#!/usr/bin/env bash
# cleanup_repo.sh — curate bliss-project down to what belongs on GitHub.
#
# NOTHING IS DELETED except pure Windows junk (*.Zone.Identifier). Everything
# else is MOVED into archive/, which .gitignore keeps off GitHub while leaving it
# on disk for provenance.
#
#   ./cleanup_repo.sh          # DRY RUN — prints what it would do, changes nothing
#   ./cleanup_repo.sh --apply  # actually moves files
#
set -u
ROOT="$HOME/Documents/bliss-project"
SEARCH="$ROOT/search"; RESULTS="$ROOT/results"
ARC_S="$ROOT/archive/search_superseded"; ARC_R="$ROOT/archive/results_superseded"
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1

say(){ printf '%s\n' "$*"; }
run(){ if [ $APPLY -eq 1 ]; then eval "$@"; else say "   would: $*"; fi; }

# ---------------------------------------------------------------- KEEP LISTS
# search/ — the 17 scripts the README documents
KEEP_SEARCH=(
  # corrected result generators
  run_gain_refined_fixed.py run_drift_detectability_fixed.py
  run_drift_gain_fixed.py run_bank_drift_fixed.py
  run_multisignal_v2.py run_highdrift.py
  # real data
  voyager_recon.py voyager_recon_sliced.py voyager_bank_check.py blind_hit_finder.py
  # generation + reference
  run_detailed_sweep.py make_multisignal.py matched_filter_prototype.py
  measure_ceiling.py run_overnight_gpu2.py
  # plotting
  plot_gain_curve.py replot_contour.py
)
# results/ — current, trustworthy outputs only
KEEP_RESULTS=(
  refined_gain.csv refined_gain_fit.csv
  drift_detect_fixed.csv drift_detect_thresholds.csv
  drift_gain_fit.csv drift_gain_fixed.csv
  bank_drift_fixed_fit.csv bank_drift_fixed_anchor.txt
  multisig_v2.csv gainfix_noise.csv ceiling_table.csv
  voyager_blind_candidates.csv
  highdrift.csv highdrift_thresholds.csv highdrift_noise.csv
  highdrift_bank_threshold.png highdrift_standard_threshold.png
  highdrift_gain.png highdrift_template.png
)

in_list(){ local n="$1"; shift; for k in "$@"; do [ "$k" = "$n" ] && return 0; done; return 1; }

say "=============================================================="
say " bliss-project cleanup   $([ $APPLY -eq 1 ] && echo '(APPLYING)' || echo '(DRY RUN)')"
say "=============================================================="

run "mkdir -p '$ARC_S' '$ARC_R'"

# ---------------------------------------------------------------- junk
say ""; say "## deleting Windows junk (*.Zone.Identifier)"
n=$(find "$ROOT" -name '*Zone.Identifier*' 2>/dev/null | wc -l)
say "   $n file(s)"
run "find '$ROOT' -name '*Zone.Identifier*' -delete"

# mis-named ImageMagick PostScript output + stray file
for j in os pd wider; do
  if [ -f "$SEARCH/$j" ]; then
    say "   stray '$j' -> archive"
    run "mv '$SEARCH/$j' '$ARC_S/'"
  fi
done

# ---------------------------------------------------------------- search
say ""; say "## search/ — archiving superseded scripts"
kept=0; moved=0
for f in "$SEARCH"/*.py; do
  [ -e "$f" ] || continue
  b=$(basename "$f")
  if in_list "$b" "${KEEP_SEARCH[@]}"; then kept=$((kept+1))
  else moved=$((moved+1)); run "mv '$f' '$ARC_S/'"; fi
done
say "   keep $kept   archive $moved"

# ---------------------------------------------------------------- results
say ""; say "## results/ — archiving superseded outputs"
kept=0; moved=0
for f in "$RESULTS"/*; do
  [ -f "$f" ] || continue
  b=$(basename "$f")
  if in_list "$b" "${KEEP_RESULTS[@]}"; then kept=$((kept+1))
  else moved=$((moved+1)); run "mv '$f' '$ARC_R/'"; fi
done
say "   keep $kept   archive $moved"

say ""
say "=============================================================="
if [ $APPLY -eq 1 ]; then
  say " done. Remaining in search/:"; ls "$SEARCH" 2>/dev/null | sed 's/^/   /'
  say " Remaining in results/:";      ls "$RESULTS" 2>/dev/null | sed 's/^/   /'
else
  say " DRY RUN — nothing changed. Re-run with --apply to do it."
fi
say "=============================================================="
