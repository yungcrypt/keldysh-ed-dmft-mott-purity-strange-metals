# Co-Arising Rényi-2 Impurity and Cluster Purity, Self-Dual Padé Resummation, and Keldysh–ED DMFT of the 2D Mott Transition and Strange-Metal Crossover

**Author:** Peyton Randolph Barrett (`p@eftc.us`) — *Independent Theoretical Physics Research*

## Overview
This repository accompanies **Paper XVII (v3)**: *Co-Arising Rényi-2 Impurity and Cluster Purity, Self-Dual Padé Resummation, and Keldysh–ED Dynamical Mean-Field Theory of the 2D Mott Transition and Strange-Metal Crossover*.

It implements four cross-verified, zero-sign-problem non-perturbative DMFT solvers across the Bethe and 2D square Hubbard lattices:
1. **Six-Site Exact Many-Body Diagonalization DMFT (`ED-DMFT`, 400-dim exact Fock space)** across metallic, gapped insulating, finite-$T$ thermal Widom-line, and 2D square-lattice (Van Hove DOS) branches.
2. **Eight-Site 2D `2×2` Plaquette Cluster DMFT (`ED-CDMFT`, $N_b = 4$, 4,900-dim exact Fock space)** with exact fermionic-sign Schmidt SVD cluster purity $P_{2\times 2}$, nearest-neighbor Rényi-2 mutual information $I_2(0:1)$, short-range AF correlations, and exact $d_{x^2-y^2}$-wave vs. extended $s^*$-wave singlet pairing weights & static Lanczos susceptibilities.
3. **Twelve-Site Bath-Converged 2D `2×2` Plaquette ED-CDMFT ($N_b = 8$, 853,776-dim exact Fock space) + Frustrated ($t'/t = -0.25$) & Grand-Canonical Hole-Doped ($U/t = 8$) CDMFT** with exact $256\times 256$ Slater-determinant momentum-resolved sector purities $P_K = \mathrm{Tr}(\hat{\rho}_K^2)$.
4. **Exact Real-Frequency Keldysh IPT-DMFT & Hole-Doped Kajueter–Kotliar Modified IPT** with zero analytic continuation error and exact Kubo–Greenwood DC resistivity.

## Key Verified Results (`62/62 PASS`)
- **Exact Rényi-2 Purity Identity:** Verifies to `4.66e-15` that $\Phi_1(U) \equiv 4(\tfrac{1}{2} - \mathrm{Tr}(\hat{\rho}_1^2)) = 8d(1 - 2d) \equiv Z_{\mathrm{Gutzwiller}}$.
- **Empirical Single-Site Co-Arising Square Law ($Z \approx \Phi_1^2$):** Reduces quasiparticle weight RMSE **`6.2×`** vs. linear Gutzwiller on the Bethe lattice (`0.1936 -> 0.0310`; `Z_ED = 0.1537` vs. `Phi_1^2 = 0.1535` at `U = 2.4D`) and **`3.4×`** on the 2D Van Hove square lattice (`0.2111 -> 0.0614`).
- **Mott Coexistence Window:** Resolves $[U_{c1}, U_{c2}] = [2.4, 3.1]D$ (Bulla 1999 NRG benchmark: $[2.39, 2.94]D$).
- **Self-Dual $[2/4]$ Padé Resummation:** Zero-parameter Bethe weak slope $c_1 = 0.08346$ (`0.09%` vs. ED) + exact strong-coupling virtual superexchange $D^2/(8U^2)$ (`5.4%` vs. ED at $U = 4.0D$) with one parameter ($b_2 = 0.0513$) achieves `RMSE(d) = 0.00756`, `RMSE(P_1) = 0.01242`, and `RMSE(Z) = 0.02133` (**`10.7×`** better than Brinkman–Rice `0.22920`).
- **2D `2×2` Plaquette ED-CDMFT ($N_b = 4$ vs. Bath-Converged 12-Site $N_b = 8$, 853,776-dim) & Frustrated/Doped Stress Tests:**
  - Minimal 8-site ($N_b=4$): $U_c \approx 6.0\text{--}6.5t$, $\Phi_1^2 \Phi_{\mathrm{clus}}$ achieves `RMSE = 0.0276` (`9.3×` vs. Gutzwiller), with resonant $d_{x^2-y^2}$ static susceptibility rebound ($\chi_d/\chi_{s^*} = 1.94$ at $7t$).
  - Exact 12-site ($N_b=8$): Sharpens Mott collapse to CT-QMC $U_c \approx 5.5t$, sharpens the mutual-information peak to $I_2(0:1) = 0.9988$ at $6.5t$, and preserves the $d_{x^2-y^2}$-wave singlet crossover right at $U/t = 5.5$ (`0.675 > 0.591`). Crucially, exact $U(1)$ symmetry-resolved decomposition ($S_2^{\mathrm{tot}} = S_2^{\mathrm{chg}} + S_2^{\mathrm{conf}}$) reveals that split Mott poles $\pm e_1$ with finite $v_1 \approx 0.22$ sustain virtual inter-sector charge fluctuations ($1 - P_{\mathrm{chg}}$), inflating unprojected $\Phi_1^2 \Phi_{\mathrm{tot}}$ (`RMSE = 0.1180`), while locking into a unique $S=0$ RVB singlet extinguishes intra-sector *configurational* entanglement ($1 - P_{\mathrm{conf}}^{(N_c=4)}: 0.545 \to 0.200 \to 0.009$). Projecting onto configurational entanglement rescues zero-parameter 2D scaling across **both** bath sizes: $\Phi_1^2 \cdot \Phi_{\mathrm{conf}}^{(N_c=4)}$ achieves `RMSE = 0.0159` (`16.2×` vs. Gutzwiller, 8-site) and `0.0596` (12-site), while $\Phi_1^2 \cdot (S_2^{\mathrm{conf}}/S_2^{\mathrm{conf}}(0))$ achieves `0.0337` (8-site) and `0.0515` (12-site; uniform `7.7×` vs. Gutzwiller).
  - Frustrated ($t'/t = -0.25$) & hole-doped ($U/t = 8$): Half-filling maintains `RMSE = 0.0396` (`6.0×` vs. Gutzwiller); doping resolves the first-order Mott-to-metal jump ($\delta: 0.006 \to 0.079$), nodal > antinodal coherence ($Z_{(\pi/2,\pi/2)} > Z_{(\pi,0)}$), and static purity overestimation at $\delta \gtrsim 0.14$.
- **Half-Filled Bad Metal & Hole-Doped Strange Metal ($U = 3.2D$, $\delta = 0.05\text{--}0.20$):** Preserves Luttinger pinning $2/\pi$ (`0.48%`), spectral sum rule $U^2/4$ (`7.40e-05`), Fermi-liquid $\Gamma \propto T^2$ (`4.21×`), Planckian collapse $T_{\mathrm{Pl}} = 0.0751 \to 0.0274D$, `223×` MIR bad-metal surge at $U = 2.2D$, and doped resilient-QP $T$-linear resistivity ($R^2 = 0.9976\text{--}0.9985$, slope climbing `9.6×` as $\delta \to 0$).

## Repository Structure
- `src/ed_dmft_solver.py`: 6-site exact diagonalization DMFT (metal, gapped insulator, and thermal Widom-line Rényi-2 purity).
- `src/self_dual_pade.py`: Exact Bethe weak-coupling slope $c_1$, strong-coupling superexchange $D^2/(8U^2)$, and Self-Dual `[0/2]`, `[1/3]`, `[2/4]` Padé resummation.
- `src/keldysh_ipt_dmft.py`: Real-frequency FFT Keldysh IPT-DMFT, exact Kubo–Greenwood conductivity, and Kajueter–Kotliar doped Mott solver.
- `src/cdmft_2d_solver.py`: 2D square-lattice Van Hove single-site ED-DMFT + exact 8-site ($N_b=4$) `2×2` plaquette 2D ED-CDMFT, cluster purity $P_{2\times 2}$, $I_2(0:1)$, AF correlations, and exact $d_{x^2-y^2}$ vs. $s^*$-wave pairing diagnostics.
- `src/cdmft_12site_and_doped.py`: Exact 12-site ($N_b=8$, 853,776-dim) ED-CDMFT convergence audit + frustrated ($t'/t = -0.25$) & grand-canonical hole-doped CDMFT + exact Slater-rotated momentum purity $P_K$.
- `scripts/run_all_tests.py`: Full **62/62** verification suite exporting JSON results to `results/`.
- `scripts/generate_figures.py`: Pure-Python vector PDF generator building `paper/fig1`–`fig6`.
- `paper/`: LaTeX manuscript (`main.tex`, `references.bib`), 6 vector PDF figures, and compiled PDF (`Paper17_Keldysh_ED_DMFT_Mott_Purity_Strange_Metals.pdf`).

## Reproducing All Results & Figures
```bash
python3 scripts/run_all_tests.py
python3 scripts/generate_figures.py
```
