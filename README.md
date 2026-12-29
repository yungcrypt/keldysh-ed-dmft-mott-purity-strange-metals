# Co-Arising Rényi-2 Impurity Purity, Self-Dual Padé Resummation, and Real-Frequency Keldysh–ED DMFT of the Mott Transition and Strange-Metal Crossover

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

## Overview
This repository accompanies **Paper XVII**: *Co-Arising Rényi-2 Impurity Purity, Self-Dual Padé Resummation, and Real-Frequency Keldysh–ED Dynamical Mean-Field Theory of the Mott Transition and Strange-Metal Crossover*.

It implements two cross-verified, zero-sign-problem non-perturbative DMFT solvers on the Bethe-lattice Hubbard model ($D = 2t = 1$):
1. **Six-Site Exact Many-Body Diagonalization DMFT (`ED-DMFT`, 400-dim exact Fock space)** across both metallic and gapped insulating continuation branches plus finite-$T$ thermal Widom-line purity.
2. **Exact Real-Frequency Keldysh IPT-DMFT & Hole-Doped Kajueter–Kotliar Modified IPT** with zero analytic continuation error and exact Kubo–Greenwood DC resistivity.

## Key Verified Results (`36/36 PASS`)
- **Exact Rényi-2 Purity Identity:** Proves and verifies to `4.66e-15` that $\Phi_{\mathrm{pur}}(U) \equiv 4(\tfrac{1}{2} - \mathrm{Tr}(\hat{\rho}_{\mathrm{imp}}^2)) = 8d(1 - 2d) \equiv Z_{\mathrm{Gutzwiller}}$.
- **Co-Arising Quadratic Law ($Z_{\mathrm{ED}} \approx \Phi_{\mathrm{pur}}^2$):** Reduces quasiparticle weight RMSE **`6.2×`** vs. linear Gutzwiller (`0.1936 -> 0.0310`; e.g., `Z_ED = 0.1537` vs. `Phi_pur^2 = 0.1535` at `U = 2.4D`).
- **Mott Coexistence Window:** Resolves $[U_{c1}, U_{c2}] = [2.4, 3.1]D$ (Bulla 1999 NRG benchmark: $[2.39, 2.94]D$).
- **Self-Dual $[2/4]$ Padé Resummation:** Zero-parameter Bethe weak slope $c_1 = 0.08346$ (`0.09%` vs. ED) + exact strong-coupling virtual superexchange $D^2/(8U^2)$ (`5.4%` vs. ED at $U = 4.0D$) with one parameter ($b_2 = 0.0513$) achieves `RMSE(d) = 0.00756`, `RMSE(P_imp) = 0.01242`, and `RMSE(Z) = 0.02133` (**`10.7×`** better than Brinkman–Rice `0.22920`).
- **Half-Filled Bad Metal & Planckian Crossover:** Preserves Luttinger pinning $2/\pi$ (`0.48%`), spectral sum rule $U^2/4$ (`7.40e-05`), Fermi-liquid $\Gamma \propto T^2$ (`4.21×`), Planckian collapse $T_{\mathrm{Pl}} = 0.0751 \to 0.0274D$, and `223×` MIR bad-metal resistivity surge at $U = 2.2D$.
- **Hole-Doped Strange Metal ($U = 3.2D$, $\delta = 0.05\text{--}0.20$):** Melts the Mott insulator ($Z = 0.0761 \to 0.1857$) with sharply $T$-linear resilient-quasiparticle resistivity ($R^2 = 0.9976\text{--}0.9985$) whose slope climbs `9.6×` (`90.1 -> 861.5`) as $\delta \to 0$.

## Repository Structure
- `src/ed_dmft_solver.py`: 6-site exact diagonalization DMFT (metal, gapped insulator, and thermal Widom-line Rényi-2 purity).
- `src/self_dual_pade.py`: Exact Bethe weak-coupling slope $c_1$, strong-coupling superexchange $D^2/(8U^2)$, and Self-Dual `[0/2]`, `[1/3]`, `[2/4]` Padé resummation.
- `src/keldysh_ipt_dmft.py`: Real-frequency FFT Keldysh IPT-DMFT, exact Kubo–Greenwood conductivity, and Kajueter–Kotliar doped Mott solver.
- `scripts/run_all_tests.py`: Full **36/36** verification suite exporting JSON results to `results/`.
- `scripts/generate_figures.py`: Pure-Python vector PDF generator building `paper/fig1`–`fig4`.
- `paper/`: LaTeX manuscript (`main.tex`, `references.bib`), 4 vector PDF figures, and compiled PDF (`Paper17_Keldysh_ED_DMFT_Mott_Purity_Strange_Metals.pdf`).

## Reproducing All Results & Figures
```bash
python3 scripts/run_all_tests.py
python3 scripts/generate_figures.py
```
