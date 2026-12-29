#!/usr/bin/env python3
"""
Exact 2D Square-Lattice Single-Site ED-DMFT and 8-Site 2x2 Plaquette Cluster DMFT (ED-CDMFT)
=============================================================================================
Extends the Bethe-lattice Renyi-2 impurity-purity analysis beyond infinite coordination:
  1. Exact 2D square-lattice single-site ED-DMFT with Van Hove logarithmic DOS (D = 4t = 1).
  2. Exact 8-site (2x2 plaquette + 4-site symmetric bath) 2D Cluster DMFT (ED-CDMFT)
     in the exact 4,900-dimensional half-filled Fock space (N_up = 4, N_dn = 4), using
     matrix-free 2-GEMM Lanczos ground-state and Lehmann Green's-function solvers.
  3. Exact quantum-information and short-range correlation diagnostics:
       - Single-site Renyi-2 purity P_1 = Tr(rho_1^2) and deficit Phi_1 = 4(1/2 - P_1)
       - Exact 2x2 plaquette-to-bath Renyi-2 purity P_{2x2} = Tr(rho_{2x2}^2) via full
         fermionic-sign Schmidt SVD and normalized cluster deficit
         Phi_clus = (1 - P_{2x2}) / (1 - P_{2x2}(0)) with 1 - P_{2x2}(0) = 15/16
       - Nearest-neighbor 2-site Renyi-2 mutual information I_2(0:1) = 2 S_2(1) - S_2(0,1)
       - Exact nearest-neighbor & diagonal spin correlations <S_0 . S_1>, <S_0 . S_2>
       - Exact d_{x^2-y^2}-wave vs. extended s*-wave singlet pairing weight <Delta^dag Delta>
         and exact static pair-field susceptibilities chi_d, chi_{s*} via Lanczos in (3,3)/(5,5).
"""

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.optimize import minimize

from ed_dmft_solver import solve_aim_exact, fit_bath_ph_symmetric


# =============================================================================
# PART 1: Exact 2D Square-Lattice Single-Site ED-DMFT (Van Hove DOS, D = 4t = 1)
# =============================================================================

def build_2d_square_dispersion(nk: int = 48, t: float = 0.25) -> np.ndarray:
    """Exact 2D square-lattice dispersion eps(kx, ky) = -2t(cos kx + cos ky), half-bandwidth D = 4t = 1."""
    k = (2.0 * math.pi / nk) * np.arange(nk)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return (-2.0 * t * (np.cos(kx) + np.cos(ky))).ravel()


def run_2d_square_single_site_ed(Us=None, nk: int = 48, beta_eff: float = 100.0) -> dict:
    """Exact 6-site ED-DMFT on the half-filled 2D square lattice (Van Hove DOS, D = 4t = 1)."""
    if Us is None:
        Us = [0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 2.8, 3.0, 3.2, 3.6, 4.0]
    eps_k = build_2d_square_dispersion(nk=nk, t=0.25)
    wn = (2 * np.arange(80) + 1) * math.pi / beta_eff
    iw = 1j * wn

    x_b = np.array([0.28, 0.25, 0.22, 0.35, 0.85], dtype=np.float64)
    rows = []
    for U in Us:
        eps_b = np.array([0.0, abs(x_b[3]), -abs(x_b[3]), abs(x_b[4]), -abs(x_b[4])])
        V_b = np.array([x_b[0], x_b[1], x_b[1], x_b[2], x_b[2]])
        Delta_cur = None
        for it in range(40):
            sol = solve_aim_exact(U, eps_b, V_b, wn)
            G_imp = sol["G_iw"]
            Delta_fit = np.sum((V_b * V_b)[None, :] / (iw[:, None] - eps_b[None, :]), axis=1)
            Sigma_iw = iw - Delta_fit - 1.0 / G_imp
            G_loc = np.mean(1.0 / ((iw - Sigma_iw)[:, None] - eps_k[None, :]), axis=1)
            Delta_new = iw - Sigma_iw - 1.0 / G_loc
            Delta_cur = Delta_new if Delta_cur is None else (0.3 * Delta_cur + 0.7 * Delta_new)
            eps_new, V_new, x_new, _ = fit_bath_ph_symmetric(Delta_cur, wn, x_b)
            dx = float(np.max(np.abs(np.abs(x_new) - np.abs(x_b))))
            eps_b, V_b, x_b = eps_new, V_new, x_new
            if dx < 5e-5 and it >= 6:
                break
        sol = solve_aim_exact(U, eps_b, V_b, wn)
        Delta_b0 = np.sum((V_b * V_b) / (iw[0] - eps_b))
        sig0 = iw[0] - Delta_b0 - 1.0 / sol["G_iw"][0]
        sl = -float(np.imag(sig0)) / float(wn[0])
        if sl >= -1e-4:
            Z = 1.0 / (1.0 + max(0.0, sl))
        else:
            Z = 0.0
        phi = sol["phi_pur"]
        rows.append({
            "U_over_D": float(U),
            "U_over_t": float(4.0 * U),
            "Z_2D": float(Z),
            "d_occ": float(sol["double_occ"]),
            "P_imp": float(sol["purity_imp"]),
            "phi_1": float(phi),
            "phi_1_sq": float(phi * phi),
        })

    sub = [r for r in rows if 0.0 < r["U_over_D"] <= 3.2]
    rmse_gutz = math.sqrt(float(np.mean([(r["phi_1"] - r["Z_2D"]) ** 2 for r in sub])))
    rmse_sq = math.sqrt(float(np.mean([(r["phi_1_sq"] - r["Z_2D"]) ** 2 for r in sub])))
    return {
        "rows": rows,
        "rmse_gutzwiller": float(rmse_gutz),
        "rmse_phi_1_sq": float(rmse_sq),
        "error_reduction_factor": float(rmse_gutz / max(rmse_sq, 1e-12)),
    }


# =============================================================================
# PART 2: Exact 8-Site 2D 2x2 Plaquette Cluster DMFT (4,900-dim Exact Fock Space)
# =============================================================================

# Cluster-momentum orthogonal matrix U_K for 2x2 plaquette:
# Sites: 0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1)
# Momenta: K0=(0,0), Kx=(pi,0), Ky=(0,pi), Kpi=(pi,pi)
_UK = 0.5 * np.array([
    [1.0,  1.0,  1.0,  1.0],
    [1.0, -1.0,  1.0, -1.0],
    [1.0, -1.0, -1.0,  1.0],
    [1.0,  1.0, -1.0, -1.0],
], dtype=np.float64)

_T_PLAQUETTE_UNIT = np.array([
    [0, -1, 0, -1],
    [-1, 0, -1, 0],
    [0, -1, 0, -1],
    [-1, 0, -1, 0],
], dtype=np.float64)


def _build_fock_8site():
    """Precompute exact single-spin bitmasks and creation/annihilation matrices for L = 8 sites."""
    L = 8
    sectors = {}
    for n in (3, 4, 5):
        sts = [m for m in range(1 << L) if bin(m).count("1") == n]
        idx = {m: i for i, m in enumerate(sts)}
        occ_c = np.array([[(m >> s) & 1 for s in range(4)] for m in sts], dtype=np.float64)
        sectors[n] = (sts, idx, occ_c)
    cdag_4to5 = []
    c_4to3 = []
    sts4, _, _ = sectors[4]
    _, idx5, _ = sectors[5]
    _, idx3, _ = sectors[3]
    for site in range(4):
        M5 = np.zeros((len(idx5), len(sts4)), dtype=np.float64)
        M3 = np.zeros((len(idx3), len(sts4)), dtype=np.float64)
        bit = 1 << site
        lower_mask = bit - 1
        for j, st in enumerate(sts4):
            sgn = -1.0 if (bin(st & lower_mask).count("1") % 2 == 1) else 1.0
            if (st & bit) == 0:
                M5[idx5[st | bit], j] = sgn
            else:
                M3[idx3[st ^ bit], j] = sgn
        cdag_4to5.append(M5)
        c_4to3.append(M3)
    return sectors, cdag_4to5, c_4to3


_SEC8, _CDAG8, _C8 = _build_fock_8site()


def _build_onebody_8site(n_elec: int, H1_orb: np.ndarray) -> np.ndarray:
    """Exact single-spin many-body matrix in C(8, n_elec) sector for arbitrary 8x8 H1_orb."""
    sts, idx, _ = _SEC8[n_elec]
    dim = len(sts)
    H = np.zeros((dim, dim), dtype=np.float64)
    nz = [(i, j, H1_orb[i, j]) for i in range(8) for j in range(8) if i != j and abs(H1_orb[i, j]) > 1e-14]
    diag_e = np.diag(H1_orb)
    for col, st in enumerate(sts):
        dval = 0.0
        for s in range(8):
            if (st >> s) & 1:
                dval += diag_e[s]
        H[col, col] = dval
        for i, j, val in nz:
            if ((st >> j) & 1) and not ((st >> i) & 1):
                lo, hi = (i, j) if i < j else (j, i)
                between_mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                sgn = -1.0 if (bin(st & between_mask).count("1") % 2 == 1) else 1.0
                row = idx[st ^ (1 << j) ^ (1 << i)]
                H[row, col] += sgn * val
    return H


def _lanczos_tridiag(H_up: np.ndarray, H_dn: np.ndarray, U_diag_2d: np.ndarray,
                     v0_2d: np.ndarray, n_krylov: int = 55):
    """Matrix-free 2-GEMM Lanczos tridiagonalization returning (norm2, evals, weights)."""
    norm2 = float(np.sum(v0_2d * v0_2d))
    if norm2 < 1e-14:
        return 0.0, np.array([]), np.array([])
    q_prev = np.zeros_like(v0_2d)
    q = v0_2d / math.sqrt(norm2)
    alphas, betas = [], []
    beta = 0.0
    for k in range(n_krylov):
        w = (H_up @ q) + (q @ H_dn.T) + U_diag_2d * q
        if k > 0:
            w -= beta * q_prev
        alpha = float(np.sum(q * w))
        w -= alpha * q
        alphas.append(alpha)
        beta = math.sqrt(max(float(np.sum(w * w)), 0.0))
        if beta < 1e-12:
            break
        betas.append(beta)
        q_prev = q
        q = w / beta
    m = len(alphas)
    T = np.diag(alphas)
    if m > 1:
        b_arr = np.array(betas[: m - 1])
        T += np.diag(b_arr, 1) + np.diag(b_arr, -1)
    evals, evecs = np.linalg.eigh(T)
    wts = norm2 * (evecs[0, :] ** 2)
    return norm2, evals, wts


def _lanczos_gf_iw(H_up: np.ndarray, H_dn: np.ndarray, U_diag_2d: np.ndarray,
                   v0_2d: np.ndarray, E0: float, wn: np.ndarray, sign: float, n_krylov: int = 55) -> np.ndarray:
    """Exact Lanczos Lehmann Green's function on Matsubara frequencies."""
    norm2, evals, wts = _lanczos_tridiag(H_up, H_dn, U_diag_2d, v0_2d, n_krylov=n_krylov)
    if norm2 < 1e-14:
        return np.zeros(len(wn), dtype=np.complex128)
    dE = evals - E0
    return np.sum(wts[None, :] / (1j * wn[:, None] - sign * dE[None, :]), axis=1)


def _lanczos_static_susceptibility(H_up: np.ndarray, H_dn: np.ndarray, U_diag_2d: np.ndarray,
                                   v0_2d: np.ndarray, E0: float, eta_reg: float = 1e-3,
                                   n_krylov: int = 60) -> float:
    """
    Exact static zero-frequency pair susceptibility contribution:
      chi_part = sum_n |<n| O |Psi0>|^2 * (E_n - E_0) / ((E_n - E_0)^2 + eta_reg^2)
    """
    norm2, evals, wts = _lanczos_tridiag(H_up, H_dn, U_diag_2d, v0_2d, n_krylov=n_krylov)
    if norm2 < 1e-14:
        return 0.0
    dE = np.maximum(evals - E0, 1e-6)
    return float(np.sum(wts * dE / (dE * dE + eta_reg * eta_reg)))


def compute_plaquette_observables(psi_44: np.ndarray, H1_3: np.ndarray, H1_5: np.ndarray,
                                  U_33: np.ndarray, U_55: np.ndarray, E0: float) -> dict:
    """
    Computes exact quantum-information, AF spin, and d_{x^2-y^2} vs. s*-wave pairing diagnostics
    from the exact 4,900-dim ground-state wavefunction psi_44 (70, 70):
      1. Single-site double occupancy d, purity P_1, and deficit Phi_1 = 4(1/2 - P_1)
      2. Exact 2x2 plaquette-to-bath purity P_{2x2} = Tr(rho_{2x2}^2) via fermionic-sign Schmidt SVD
         and normalized cluster deficit Phi_clus = (1 - P_{2x2}) / (15/16)
      3. Nearest-neighbor 2-site Renyi-2 mutual information I_2(0:1) = 2*S_2(1) - S_2(0,1)
      4. Exact spin correlations <S_0 . S_1> (NN) and <S_0 . S_2> (diagonal)
      5. Exact d_{x^2-y^2}-wave and extended s*-wave singlet pairing weights
         P_d = <Delta_d^dag Delta_d>, P_{s*} = <Delta_{s*}^dag Delta_{s*}>,
         plus static pair-field susceptibilities chi_d, chi_{s*} in the exact (3,3) & (5,5) sectors!
    """
    sts4, _, occ4 = _SEC8[4]
    prob = psi_44 * psi_44

    # 1. Single-site double occupancy & Renyi-2 purity
    n0 = occ4[:, 0]
    d_occ = float(np.sum(prob * np.outer(n0, n0)))
    P_1 = 0.5 - 2.0 * d_occ * (1.0 - 2.0 * d_occ)
    S2_1 = -math.log(max(P_1, 1e-12))
    phi_1 = 4.0 * (0.5 - P_1)

    # 2. Exact 2x2 plaquette purity P_{2x2} = Tr(rho_{2x2}^2) via fermionic-sign Schmidt SVD
    M_cb = np.zeros((256, 256), dtype=np.float64)
    c_bits = np.array([st & 0xF for st in sts4], dtype=np.int64)
    b_bits = np.array([st >> 4 for st in sts4], dtype=np.int64)
    n_b_cnt = np.array([bin(b).count("1") for b in b_bits], dtype=np.int64)
    n_c_cnt = np.array([bin(c).count("1") for c in c_bits], dtype=np.int64)
    for iu in range(70):
        cu, bu, nbu = c_bits[iu], b_bits[iu], n_b_cnt[iu]
        for idn in range(70):
            amp = psi_44[iu, idn]
            if abs(amp) > 1e-15:
                sgn = -1.0 if ((nbu * n_c_cnt[idn]) % 2 == 1) else 1.0
                M_cb[cu * 16 + c_bits[idn], bu * 16 + b_bits[idn]] += sgn * amp
    sv_cb = np.linalg.svd(M_cb, compute_uv=False)
    eigs_cb = sv_cb * sv_cb
    P_cluster = float(np.sum(eigs_cb * eigs_cb))
    S2_cluster = -math.log(max(P_cluster, 1e-12))
    phi_clus = (1.0 - P_cluster) / (15.0 / 16.0)

    # 2b. Exact U(1) symmetry-resolved charge vs. configurational decomposition of rho_{2x2}
    rho_2x2 = M_cb @ M_cb.T
    diag_r = np.diag(rho_2x2)
    c_all_r = np.arange(256)
    nc_r = np.array([bin(int(x >> 4)).count("1") + bin(int(x & 0xF)).count("1") for x in c_all_r], dtype=np.int32)
    p_nc_r = np.zeros(9, dtype=np.float64)
    P_conf_r = np.ones(9, dtype=np.float64)
    for n_val in range(9):
        msk = np.where(nc_r == n_val)[0]
        pn = float(np.sum(diag_r[msk]))
        p_nc_r[n_val] = pn
        if pn > 1e-12:
            sub_r = rho_2x2[np.ix_(msk, msk)] / pn
            P_conf_r[n_val] = float(np.sum(sub_r * sub_r))
    P_chg = float(np.sum(p_nc_r * p_nc_r))
    S2_chg = -math.log(max(P_chg, 1e-12))
    S2_conf = S2_cluster - S2_chg
    P_conf_Nc4 = float(P_conf_r[4])
    sym_decomp_err = abs(P_cluster - float(np.sum((p_nc_r * p_nc_r) * P_conf_r)))

    # 3. Nearest-neighbor 2-site reduced density matrix rho_{01} -> I_2(0:1)
    rest_map = {}
    M_01_cols = []
    for iu in range(70):
        su = sts4[iu]
        a_u = su & 0x3
        r_u = su >> 2
        nru = bin(r_u).count("1")
        for idn in range(70):
            amp = psi_44[iu, idn]
            if abs(amp) > 1e-14:
                sd = sts4[idn]
                a_d = sd & 0x3
                r_d = sd >> 2
                nad = bin(a_d).count("1")
                sgn = -1.0 if ((nru * nad) % 2 == 1) else 1.0
                rk = (r_u << 6) | r_d
                col_i = rest_map.get(rk)
                if col_i is None:
                    col_i = len(rest_map)
                    rest_map[rk] = col_i
                    M_01_cols.append(np.zeros(16, dtype=np.float64))
                M_01_cols[col_i][a_u * 4 + a_d] += sgn * amp
    M_01 = np.column_stack(M_01_cols)
    rho_01 = M_01 @ M_01.T
    P_01 = float(np.sum(rho_01 * rho_01))
    S2_01 = -math.log(max(P_01, 1e-12))
    I2_01 = 2.0 * S2_1 - S2_01

    # 4. Exact SU(2)-symmetric spin correlations <S_0 . S_1> and <S_0 . S_2>
    sz0 = 0.5 * (occ4[:, 0][:, None] - occ4[:, 0][None, :])
    sz1 = 0.5 * (occ4[:, 1][:, None] - occ4[:, 1][None, :])
    sz2 = 0.5 * (occ4[:, 2][:, None] - occ4[:, 2][None, :])
    s0s1_af = float(3.0 * np.sum(prob * sz0 * sz1))
    s0s2_diag = float(3.0 * np.sum(prob * sz0 * sz2))

    # 5. Exact d_{x^2-y^2}-wave vs. extended s*-wave singlet pairing operators on the 2x2 plaquette
    # Bond singlet annihilation: Delta_{ij} = (c_{i,up} c_{j,dn} + c_{j,up} c_{i,dn}) / sqrt(2)
    # In spin-up-left x spin-dn-right basis on N_up=4 (even): Delta_{ij}|Psi0> -> (C_i Psi C_j^T + C_j Psi C_i^T)/sqrt(2)
    def bond_ann(i, j):
        return (1.0 / math.sqrt(2.0)) * (_C8[i] @ psi_44 @ _C8[j].T + _C8[j] @ psi_44 @ _C8[i].T)

    def bond_cre(i, j):
        return (1.0 / math.sqrt(2.0)) * (_CDAG8[i] @ psi_44 @ _CDAG8[j].T + _CDAG8[j] @ psi_44 @ _CDAG8[i].T)

    b01_a, b23_a, b12_a, b30_a = bond_ann(0, 1), bond_ann(2, 3), bond_ann(1, 2), bond_ann(3, 0)
    b01_c, b23_c, b12_c, b30_c = bond_cre(0, 1), bond_cre(2, 3), bond_cre(1, 2), bond_cre(3, 0)

    v_d_ann = 0.5 * (b01_a + b23_a - b12_a - b30_a)
    v_s_ann = 0.5 * (b01_a + b23_a + b12_a + b30_a)
    v_d_cre = 0.5 * (b01_c + b23_c - b12_c - b30_c)
    v_s_cre = 0.5 * (b01_c + b23_c + b12_c + b30_c)

    pair_d_weight = float(np.sum(v_d_ann * v_d_ann))
    pair_s_weight = float(np.sum(v_s_ann * v_s_ann))

    # Exact static pair susceptibilities chi_d, chi_{s*} = <Delta^dag (H-E0)^-1 Delta> + <Delta (H-E0)^-1 Delta^dag>
    chi_d = (
        _lanczos_static_susceptibility(H1_3, H1_3, U_33, v_d_ann, E0)
        + _lanczos_static_susceptibility(H1_5, H1_5, U_55, v_d_cre, E0)
    )
    chi_s = (
        _lanczos_static_susceptibility(H1_3, H1_3, U_33, v_s_ann, E0)
        + _lanczos_static_susceptibility(H1_5, H1_5, U_55, v_s_cre, E0)
    )

    return {
        "d_occ": d_occ,
        "P_1": P_1,
        "phi_1": phi_1,
        "phi_1_sq": phi_1 * phi_1,
        "P_cluster": P_cluster,
        "one_minus_P_cluster": 1.0 - P_cluster,
        "phi_clus": phi_clus,
        "phi_cluster_coarising": (phi_1 * phi_1) * phi_clus,
        "S2_cluster": S2_cluster,
        "P_chg": P_chg,
        "one_minus_P_chg": 1.0 - P_chg,
        "S2_chg": S2_chg,
        "S2_conf": S2_conf,
        "P_conf_Nc4": P_conf_Nc4,
        "one_minus_P_conf_Nc4": 1.0 - P_conf_Nc4,
        "sym_decomp_err": sym_decomp_err,
        "I2_01": I2_01,
        "S0_dot_S1": s0s1_af,
        "S0_dot_S2": s0s2_diag,
        "pair_d_weight": pair_d_weight,
        "pair_s_weight": pair_s_weight,
        "pair_d_to_s_ratio": float(pair_d_weight / max(pair_s_weight, 1e-12)),
        "chi_d": float(chi_d),
        "chi_s": float(chi_s),
        "chi_d_to_s_ratio": float(chi_d / max(chi_s, 1e-12)),
    }


def solve_cdmft_8site(U: float, t: float = 0.25, beta_eff: float = 50.0,
                      x_init=None, max_iter: int = 24, mix: float = 0.65):
    """Exact 8-site (2x2 plaquette + 4-site symmetric bath) 2D CDMFT on the square lattice (D = 4t = 1)."""
    n_mats = 50
    wn = (2 * np.arange(n_mats) + 1) * math.pi / beta_eff
    iw = 1j * wn

    nk = 16
    ks = (math.pi / nk) * (np.arange(nk) + 0.5) - 0.5 * math.pi
    t_lat_list = []
    for kx in ks:
        ex = np.exp(-2j * kx)
        for ky in ks:
            ey = np.exp(-2j * ky)
            M = -t * np.array([
                [0, 1 + ex, 0, 1 + ey],
                [1 + np.conj(ex), 0, 1 + ey, 0],
                [0, 1 + np.conj(ey), 0, 1 + np.conj(ex)],
                [1 + np.conj(ey), 0, 1 + ex, 0],
            ], dtype=np.complex128)
            t_lat_list.append(M)
    t_lat_arr = np.array(t_lat_list)
    t_c = t * _T_PLAQUETTE_UNIT
    eps_c_K = np.diag(_UK.T @ t_c @ _UK)

    x_b = np.array([0.45, 0.35, 0.35]) if x_init is None else np.array(x_init, dtype=np.float64).copy()

    occ4 = _SEC8[4][2]
    occ5 = _SEC8[5][2]
    occ3 = _SEC8[3][2]
    U_44 = U * ((occ4 - 0.5) @ (occ4 - 0.5).T)
    U_54 = U * ((occ5 - 0.5) @ (occ4 - 0.5).T)
    U_34 = U * ((occ3 - 0.5) @ (occ4 - 0.5).T)
    U_33 = U * ((occ3 - 0.5) @ (occ3 - 0.5).T)
    U_55 = U * ((occ5 - 0.5) @ (occ5 - 0.5).T)

    weights = 1.0 / (wn + 0.3)
    Delta_K_cur = None

    for it in range(max_iter):
        e0, v0, v1 = abs(x_b[0]), abs(x_b[1]), abs(x_b[2])
        H1_orb = np.zeros((8, 8), dtype=np.float64)
        H1_orb[:4, :4] = t_c
        H1_orb[4:, 4:] = _UK @ np.diag([-e0, 0.0, 0.0, e0]) @ _UK.T
        V_mat = _UK @ np.diag([v0, v1, v1, v0]) @ _UK.T
        H1_orb[:4, 4:] = V_mat
        H1_orb[4:, :4] = V_mat.T

        H1_4 = _build_onebody_8site(4, H1_orb)
        H1_5 = _build_onebody_8site(5, H1_orb)
        H1_3 = _build_onebody_8site(3, H1_orb)

        def mv(vec):
            P = vec.reshape(70, 70)
            return ((H1_4 @ P) + (P @ H1_4.T) + U_44 * P).ravel()

        op = LinearOperator((4900, 4900), matvec=mv, dtype=np.float64)
        evals, evecs = eigsh(op, k=1, which="SA", tol=1e-9, maxiter=400)
        E0 = float(evals[0])
        psi0 = evecs[:, 0].reshape(70, 70)

        GK = np.zeros((n_mats, 4), dtype=np.complex128)
        for k_idx in (0, 1):
            u_vec = _UK[:, k_idx]
            v_p = sum(u_vec[s] * (_CDAG8[s] @ psi0) for s in range(4))
            v_h = sum(u_vec[s] * (_C8[s] @ psi0) for s in range(4))
            gp = _lanczos_gf_iw(H1_5, H1_4, U_54, v_p, E0, wn, sign=+1.0)
            gh = _lanczos_gf_iw(H1_3, H1_4, U_34, v_h, E0, wn, sign=-1.0)
            GK[:, k_idx] = gp + gh
        GK[:, 2] = GK[:, 1]
        GK[:, 3] = -np.conj(GK[:, 0])

        Delta_K_fit = np.column_stack([
            (v0 * v0) / (iw + e0),
            (v1 * v1) / iw,
            (v1 * v1) / iw,
            (v0 * v0) / (iw - e0),
        ])
        Sigma_K = iw[:, None] - eps_c_K[None, :] - Delta_K_fit - 1.0 / GK

        G_loc_K = np.zeros((n_mats, 4), dtype=np.complex128)
        for iw_i in range(n_mats):
            Sig_r = (_UK * Sigma_K[iw_i][None, :]) @ _UK.T
            M_inv = np.linalg.inv(iw[iw_i] * np.eye(4)[None, :, :] - t_lat_arr - Sig_r[None, :, :])
            G_loc_r = np.mean(M_inv, axis=0)
            G_loc_K[iw_i] = np.diag(_UK.T @ G_loc_r @ _UK)

        Delta_K_new = iw[:, None] - eps_c_K[None, :] - Sigma_K - 1.0 / G_loc_K
        Delta_K_cur = Delta_K_new if Delta_K_cur is None else ((1.0 - mix) * Delta_K_cur + mix * Delta_K_new)

        def fit_loss(x):
            ce0, cv0, cv1 = abs(x[0]), x[1], x[2]
            d0 = (cv0 * cv0) / (iw + ce0) - Delta_K_cur[:, 0]
            d1 = (cv1 * cv1) / iw - Delta_K_cur[:, 1]
            return float(np.sum(weights * (np.abs(d0) ** 2 + np.abs(d1) ** 2)))

        res = minimize(fit_loss, x_b, method="BFGS", options={"gtol": 1e-7, "maxiter": 150})
        x_new = np.abs(res.x)
        dx = float(np.max(np.abs(x_new - x_b)))
        x_b = x_new
        if dx < 5e-4 and it >= 5:
            break

    # Clean numerical guard for U -> 0 where Im Sigma_K ~ +-1e-15 noise
    sl_an = -float(np.imag(Sigma_K[0, 1])) / float(wn[0])
    Z_AN = 1.0 / (1.0 + max(0.0, sl_an)) if sl_an > -1e-4 else 0.0
    sl_00 = -float(np.imag(Sigma_K[0, 0])) / float(wn[0])
    Z_00 = 1.0 / (1.0 + max(0.0, sl_00)) if sl_00 > -1e-4 else 0.0

    obs = compute_plaquette_observables(psi0, H1_3, H1_5, U_33, U_55, E0)
    obs.update({
        "U_over_D": float(U),
        "U_over_t": float(U / t),
        "Z_AN": float(Z_AN),
        "Z_00": float(Z_00),
        "e0": float(x_b[0]),
        "v0": float(x_b[1]),
        "v1": float(x_b[2]),
        "iters": it + 1,
    })
    return obs, x_b


def run_2d_cdmft_audit() -> dict:
    """Full 2D square-lattice single-site ED-DMFT + 8-site 2x2 plaquette ED-CDMFT audit."""
    t0 = time.time()
    sq = run_2d_square_single_site_ed()

    t = 0.25
    Us_t = [0.0, 2.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 10.0, 12.0]
    cdmft_rows = []
    xb = None
    for ut in Us_t:
        obs, xb = solve_cdmft_8site(ut * t, t=t, x_init=xb)
        cdmft_rows.append(obs)

    # Normalize symmetry-resolved configurational purity & entropy by U=0 reference
    ref0 = cdmft_rows[0]
    for r in cdmft_rows:
        r["phi_conf4"] = r["one_minus_P_conf_Nc4"] / ref0["one_minus_P_conf_Nc4"]
        r["phi_S2conf"] = r["S2_conf"] / ref0["S2_conf"]
        r["phi1_sq_phi_conf4"] = r["phi_1_sq"] * r["phi_conf4"]
        r["phi1_sq_phi_S2conf"] = r["phi_1_sq"] * r["phi_S2conf"]

    # Compare scaling laws across U/t in [2, 12]
    sub = [r for r in cdmft_rows if r["U_over_t"] > 0.0]
    rmse_gutz = math.sqrt(float(np.mean([(r["phi_1"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_clus_only = math.sqrt(float(np.mean([(r["phi_clus"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_phi1_sq = math.sqrt(float(np.mean([(r["phi_1_sq"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_cluster_coarising = math.sqrt(float(np.mean([(r["phi_cluster_coarising"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_conf4 = math.sqrt(float(np.mean([(r["phi1_sq_phi_conf4"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_s2conf = math.sqrt(float(np.mean([(r["phi1_sq_phi_S2conf"] - r["Z_AN"]) ** 2 for r in sub])))

    return {
        "square_2d_single_site": sq,
        "cdmft_2x2_plaquette": {
            "rows": cdmft_rows,
            "rmse_gutzwiller": float(rmse_gutz),
            "rmse_cluster_only": float(rmse_clus_only),
            "rmse_single_site_phi1_sq": float(rmse_phi1_sq),
            "rmse_2d_cluster_coarising": float(rmse_cluster_coarising),
            "rmse_phi1_sq_phi_conf4": float(rmse_conf4),
            "rmse_phi1_sq_phi_S2conf": float(rmse_s2conf),
            "gain_vs_gutzwiller": float(rmse_gutz / max(rmse_cluster_coarising, 1e-12)),
            "gain_vs_single_site_sq": float(rmse_phi1_sq / max(rmse_cluster_coarising, 1e-12)),
            "gain_conf4_vs_gutzwiller": float(rmse_gutz / max(rmse_conf4, 1e-12)),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    out = run_2d_cdmft_audit()
    print("=== 2D Square Single-Site ED-DMFT ===")
    print(f"  RMSE: Gutz={out['square_2d_single_site']['rmse_gutzwiller']:.4f} vs Phi1^2={out['square_2d_single_site']['rmse_phi_1_sq']:.4f} "
          f"({out['square_2d_single_site']['error_reduction_factor']:.1f}x)")
    print("\n=== 8-Site 2x2 Plaquette 2D ED-CDMFT ===")
    for r in out["cdmft_2x2_plaquette"]["rows"]:
        print(f"  U/t={r['U_over_t']:4.1f} | Z_AN={r['Z_AN']:.4f} | Phi1^2={r['phi_1_sq']:.4f} | "
              f"Phi1^2*Phi_c={r['phi_cluster_coarising']:.4f} | 1-Pc={r['one_minus_P_cluster']:.4f} | "
              f"I2={r['I2_01']:.4f} | <S0.S1>={r['S0_dot_S1']:.4f} | "
              f"Pd={r['pair_d_weight']:.4f} Ps={r['pair_s_weight']:.4f} | chi_d={r['chi_d']:.3f} chi_s={r['chi_s']:.3f}")
    c = out["cdmft_2x2_plaquette"]
    print(f"\n  RMSE(Z_AN): Gutz={c['rmse_gutzwiller']:.4f} | ClusOnly={c['rmse_cluster_only']:.4f} | "
          f"Phi1^2={c['rmse_single_site_phi1_sq']:.4f} | Phi1^2*Phi_clus={c['rmse_2d_cluster_coarising']:.4f} "
          f"({c['gain_vs_gutzwiller']:.1f}x vs Gutz, {c['gain_vs_single_site_sq']:.2f}x vs Phi1^2) in {out['elapsed_sec']}s")
