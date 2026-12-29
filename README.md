# Co-Arising Rényi-2 Impurity and Cluster Purity, Self-Dual Padé Resummation, and Keldysh–ED DMFT of the 2D Mott Transition and Strange-Metal Crossover

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

## Overview
This repository accompanies **Paper XVII (v2)**: *Co-Arising Rényi-2 Impurity and Cluster Purity, Self-Dual Padé Resummation, and Keldysh–ED Dynamical Mean-Field Theory of the 2D Mott Transition and Strange-Metal Crossover*.

It implements three cross-verified, zero-sign-problem non-perturbative DMFT solvers across the Bethe and 2D square Hubbard lattices:
1. **Six-Site Exact Many-Body Diagonalization DMFT (`ED-DMFT`, 400-dim exact Fock space)** across metallic, gapped insulating, finite-$T$ thermal Widom-line, and 2D square-lattice (Van Hove DOS) branches.
2. **Eight-Site 2D `2×2` Plaquette Cluster DMFT (`ED-CDMFT`, 4,900-dim exact Fock space)** with exact fermionic-sign Schmidt SVD cluster purity $P_{2\times 2}$, nearest-neighbor Rényi-2 mutual information $I_2(0:1)$, short-range AF correlations, and exact $d_{x^2-y^2}$-wave vs. extended $s^*$-wave singlet pairing weights & static Lanczos susceptibilities.
3. **Exact Real-Frequency Keldysh IPT-DMFT & Hole-Doped Kajueter–Kotliar Modified IPT** with zero analytic continuation error and exact Kubo–Greenwood DC resistivity.

## Key Verified Results (`48/48 PASS`)
- **Exact Rényi-2 Purity Identity:** Proves and verifies to `4.66e-15` that $\Phi_1(U) \equiv 4(\tfrac{1}{2} - \mathrm{Tr}(\hat{\rho}_1^2)) = 8d(1 - 2d) \equiv Z_{\mathrm{Gutzwiller}}$.
- **Single-Site Co-Arising Square Law ($Z \approx \Phi_1^2$):** Reduces quasiparticle weight RMSE **`6.2×`** vs. linear Gutzwiller on the Bethe lattice (`0.1936 -> 0.0310`; `Z_ED = 0.1537` vs. `Phi_1^2 = 0.1535` at `U = 2.4D`) and **`3.4×`** on the 2D Van Hove square lattice (`0.2111 -> 0.0614`).
- **Mott Coexistence Window:** Resolves $[U_{c1}, U_{c2}] = [2.4, 3.1]D$ (Bulla 1999 NRG benchmark: $[2.39, 2.94]D$).
- **Self-Dual $[2/4]$ Padé Resummation:** Zero-parameter Bethe weak slope $c_1 = 0.08346$ (`0.09%` vs. ED) + exact strong-coupling virtual superexchange $D^2/(8U^2)$ (`5.4%` vs. ED at $U = 4.0D$) with one parameter ($b_2 = 0.0513$) achieves `RMSE(d) = 0.00756`, `RMSE(P_1) = 0.01242`, and `RMSE(Z) = 0.02133` (**`10.7×`** better than Brinkman–Rice `0.22920`).
- **2D `2×2` Plaquette ED-CDMFT & Zero-Parameter 2D Cluster-Co-Arising Law:** Short-range AF singlets ($\langle \hat{S}_0 \cdot \hat{S}_1 \rangle \to -0.477$) cut the 2D Mott crossover to $U/t \approx 6.0\text{--}6.5$ and break single-site $\Phi_1^2$ (`2.3–5.3×` overestimation at $U/t = 6.5\text{--}8.0$). Multiplying by the normalized plaquette bath-entanglement deficit $\Phi_{\mathrm{clus}} = (1 - P_{2\times 2})/(1 - P_{2\times 2}(0))$ yields $Z_{\mathrm{AN}} \approx \Phi_1^2 \cdot \Phi_{\mathrm{clus}}$ with `RMSE = 0.0276` (**`9.3×`** better than Gutzwiller, **`2.27×`** better than $\Phi_1^2$). Synchronized with the $I_2(0:1) = 0.9866$ mutual-information peak, $d_{x^2-y^2}$-wave singlet weight surges `3.17×` (`0.250 -> 0.792`), overtaking extended $s^*$-wave pairing at $U/t = 6.5$ with a resonant static susceptibility rebound ($\chi_d/\chi_{s^*} = 1.94$ at $U/t = 7.0$).
- **Half-Filled Bad Metal & Hole-Doped Strange Metal ($U = 3.2D$, $\delta = 0.05\text{--}0.20$):** Preserves Luttinger pinning $2/\pi$ (`0.48%`), spectral sum rule $U^2/4$ (`7.40e-05`), Fermi-liquid $\Gamma \propto T^2$ (`4.21×`), Planckian collapse $T_{\mathrm{Pl}} = 0.0751 \to 0.0274D$, `223×` MIR bad-metal surge at $U = 2.2D$, and doped resilient-QP $T$-linear resistivity ($R^2 = 0.9976\text{--}0.9985$, slope climbing `9.6×` as $\delta \to 0$).

## Repository Structure
- `src/ed_dmft_solver.py`: 6-site exact diagonalization DMFT (metal, gapped insulator, and thermal Widom-line Rényi-2 purity).
- `src/self_dual_pade.py`: Exact Bethe weak-coupling slope $c_1$, strong-coupling superexchange $D^2/(8U^2)$, and Self-Dual `[0/2]`, `[1/3]`, `[2/4]` Padé resummation.
- `src/keldysh_ipt_dmft.py`: Real-frequency FFT Keldysh IPT-DMFT, exact Kubo–Greenwood conductivity, and Kajueter–Kotliar doped Mott solver.
- `src/cdmft_2d_solver.py`: 2D square-lattice Van Hove single-site ED-DMFT + exact 8-site `2×2` plaquette 2D ED-CDMFT (4,900-dim Fock space), cluster purity $P_{2\times 2}$, $I_2(0:1)$, AF correlations, and exact $d_{x^2-y^2}$ vs. $s^*$-wave pairing diagnostics.
- `scripts/run_all_tests.py`: Full **48/48** verification suite exporting JSON results to `results/`.
- `scripts/generate_figures.py`: Pure-Python vector PDF generator building `paper/fig1`–`fig5`.
- `paper/`: LaTeX manuscript (`main.tex`, `references.bib`), 5 vector PDF figures, and compiled PDF (`Paper17_Keldysh_ED_DMFT_Mott_Purity_Strange_Metals.pdf`).

## Reproducing All Results & Figures
```bash
python3 scripts/run_all_tests.py
python3 scripts/generate_figures.py
```
