# resolution-gap-husimi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25415853.svg)](https://doi.org/10.5281/zenodo.25415853)
[![verify](https://github.com/neginyan/resolution-gap-husimi/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/resolution-gap-husimi/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and stored outputs for the paper

> Taishi Namba, *The Fisher information of the Husimi function decides how closely Gaussian coarse-graining of quantum states can approach the maximal strain rate*, doi:[`10.5281/zenodo.25415853`](https://doi.org/10.5281/zenodo.25415853).

A quantum state is observed through a Gaussian blur of width σ in phase space, and its entropy production along a Hamiltonian flow with *d* degrees of freedom is compared with the maximal strain rate.
At the Husimi scale (the blur of minimum uncertainty, η = ħ/(2σ²) = 1) one quantity decides how close the two can come: the Fisher information *J* of the Husimi function, measured in units of σ⁻².
The paper proves that *J* = *d* for every pure state, that *J* > 1 forces a gap of order κ(*J* − 1)/(*J*σ) for every density operator, that this bound is attained up to O(σ), and that mixtures with *J* ≤ 1 can reach the classical laws.

The proofs are analytic and are in the paper. This repository contains

* the **interval-arithmetic bounds** of the constants of the remainder theorem, and their displayed values (upper bounds rounded up, ends of ranges of validity rounded down);
* the **numerical checks** of every inequality used in the proofs, from the Schrödinger equation and from closed forms, each run against deliberately wrong versions that the checks must detect;
* the **numerical observations** reported in the paper (the triangular-lattice floor above the cut, slopes at the cut, the sharpness construction at finite σ).

## How to run

```bash
pip install -r requirements.txt
python3 verify/verify_all.py            # about ten seconds
bash src/run_all.sh                     # full run, about forty minutes
```

`verify/verify_all.py` reruns the fast scripts (constants, the sharpness construction, the examples of the Wehrl-entropy bound, the sign of the Moyal term, the figures; outputs in `out/quick/`) and then checks the numerical results of the paper against the outputs, those of the quick run where it made them and the stored outputs of a full run in `out/` otherwise.
It prints `PASS` or `FAIL` for each item and the number of items that pass, and exits with code 0 only if all pass.
`python3 verify/verify_all.py --numbers` checks the stored outputs only (seconds); `--full` reruns everything first.
`src/run_all.sh` rewrites `out/` and `figs/` and ends with `RUN ALL DONE`.
The GitHub workflow `verify` runs the quick mode.

## Where the numbers of the paper come from

| Numbers in the paper | Script (output in `out/`) |
|---|---|
| Constants C_d, K_d, C_R (5.595, 17.347, 34.716; 99.14, 219.62, 376.93; 49.57, 109.81, 188.47), C_B ≤ 113.31, σ₀ ≥ 2.276×10⁻³, e₃, c_C, L′ | `constants_rigorous.py` (interval bounds), `constants_safe.py` (displayed values) |
| J = 1 for pure one-mode states, mixtures 0.97129 and 0.48860, Gaussian states in 2–4 modes (Theorem 1, Proposition A3) | `info_identity.py` |
| Third moment of the score: Fock states, random states, triangular lattice 3.1086 (Theorem 8) | `third_moment_search.py`, `third_moment_lattice.py` |
| Theorems 7 and 8 for density operators, power check with 0.9 R_a | `mixtures_check.py` |
| Two-point formula against the Schrödinger equation (Proposition 9) | `twopoint_general.py` |
| Coherent-state mixtures (Theorem 12), scaling below the cut (Theorem 13), sign of the Moyal term (Lemma E1) | `coherent_mixtures.py`, `coherent_scaling.py`, `general_scaling.py`, `moyal_sign.py` |
| Every step of the remainder theorem for mixtures (Theorem 10); infinite rank (Theorem C2) | `remainder_chain.py`, `infinite_rank.py` |
| Two-mode products: Theorem 3 and Corollary 4, slack of the unstable mode | `twomode_products.py`, `twomode_mode1_trend.py`, `twomode_small_hbar.py` |
| Sharpness (Proposition 5): exact Gaussian formulas, d = 3 staircase (Corollary 6), excess in the earlier two-mode examples | `sharp_gauss.py` |
| Sharpness from the Schrödinger equation (table of Appendix H) | `sharp_schroedinger.py` |
| Examples of the Wehrl-entropy bound (Theorem 11) | `thmB_examples.py` |
| Simple zeros (Theorem 17), the family with double zeros and α* = √2/3 (Proposition 16), slopes 1 − 𝓔 (Proposition 14) | `nearcut_simple.py`, `nearcut_family.py`, `nearcut_unsqueezed.py` |
| Triangular-lattice floor above the cut (Conjecture 19) | `lattice_floor.py` |
| Fig. 1, Fig. 2 | `fig_regimes.py`, `fig_sharp.py` |

Helper modules: `qdyn1d.py` (Schrödinger equation and Husimi functions of one mode), `husimi1d.py` (Husimi functions from Bargmann amplitudes), `torus_lll.py` (states on the phase-space torus).
Docstrings may name results by their names in the working notes (for example "Theorem R" for Theorem 10 or "Theorem 2′" for Theorem 3); the table above gives the numbering of the paper.

## Use of AI assistants

This work used AI assistants: Anthropic Claude, Google Gemini and OpenAI ChatGPT.
Their roles are described in the acknowledgments of the paper.

## License

MIT (see `LICENSE`).
