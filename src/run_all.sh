#!/bin/bash
# Reproduce every number of the paper.   usage:  bash src/run_all.sh
# Full run, about forty minutes on two cores; outputs and logs in out/.
# For the quick check (about ten seconds) use:  python3 verify/verify_all.py
set -eo pipefail
cd "$(dirname "$0")"
O=../out
mkdir -p $O
run () { name=$1; shift; echo "== $name"; python3 -I -u "$name.py" "$@" | tee "$O/$name.log"; }
# constants (interval upper bounds, then the displayed values rounded up / ranges rounded down)
run constants_rigorous   $O/constants_rigorous.json
run constants_safe       $O/constants_rigorous.json $O/constants_safe.json
# Fisher information of the Husimi function; third moment; Theorems M and T for density operators
run info_identity        $O/info_identity.json
run third_moment_search  $O/third_moment_search.json
run third_moment_lattice $O/third_moment_lattice.json
run mixtures_check       $O/mixtures_check.json
# two-point formula, the Moyal term and the remainder theorem
run twopoint_general     $O/twopoint_general.json
run coherent_mixtures    $O/coherent_mixtures.json
run coherent_scaling     $O/coherent_scaling.json
run general_scaling      $O/general_scaling.json
run moyal_sign           $O/coherent_mixtures.json $O/general_scaling.json $O/moyal_sign.json
run remainder_chain      $O/remainder_chain.json $O/constants_rigorous.json
run infinite_rank        $O/infinite_rank.json
# the gap at the cut: two-mode products, sharpness, staircase, examples of the N-form
run twomode_products     $O/twomode_products.json
run twomode_mode1_trend  $O/twomode_mode1_trend.json
run twomode_small_hbar   $O/twomode_small_hbar.json
run sharp_gauss          $O/sharp_gauss.json
run sharp_schroedinger   $O/sharp_schroedinger.json
run thmB_examples        $O/thmB_examples.json
# above the cut
run nearcut_simple       $O/nearcut_simple.json
run nearcut_family       $O/nearcut_family.json
run nearcut_unsqueezed   $O/nearcut_unsqueezed.json
run lattice_floor        $O/lattice_floor.json
# figures
mkdir -p ../figs
run fig_regimes          ../figs/fig1_regimes.pdf
run fig_sharp            $O/sharp_schroedinger.json ../figs/fig2_sharp.pdf
echo "RUN ALL DONE"
