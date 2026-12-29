#!/usr/bin/env python3
"""
Exact 12-Site (Nb=8) 2D 2x2 Plaquette ED-CDMFT Convergence & Frustrated/Doped Cuprate Stress Tests
==================================================================================================
Provides three rigorous non-perturbative stress tests beyond minimal half-filled 8-site ED-CDMFT:
  1. Exact 12-site (2x2 plaquette + Nb = 8 symmetric bath, 853,776-dim exact half-filled Fock space)
     ED-CDMFT using sparse-dense matrix-free Lanczos, allowing two symmetric antinodal poles +-e_1
     with finite coupling v_1 across the Mott gap.
  2. Frustrated cuprate (t'/t = -0.25) half-filled & grand-canonical finite-T hole-doped (U/t = 8,
     delta = 0.006 -> 0.293) 8-site 2D ED-CDMFT across particle-number sectors (N_up, N_dn) in {2,3,4}^2.
  3. Exact 256x256 Slater-determinant cluster-momentum rotation of rho_{2x2} into {K_0, K_x, K_y, K_pi},
     yielding momentum-resolved orbital purities P_K and antinodal vs. nodal-diagonal subspace purities
     P_AN = Tr(rho_{Kx,Ky}^2) and P_ND = Tr(rho_{K0,Kpi}^2) alongside periodized nodal Z_{(pi/2,pi/2)}.
"""

import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.optimize import minimize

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


# =============================================================================
# PART A: Exact 12-Site (2x2 Plaquette + Nb = 8 Bath, 853,776-dim) ED-CDMFT
# =============================================================================

def _build_fock_12site():
    """Precompute exact single-spin Fock sectors n = 5, 6, 7 for L = 12 and fast CSR stencils."""
    L = 12
    sectors = {}
    for n in (5, 6, 7):
        sts = np.array([m for m in range(1 << L) if bin(m).count("1") == n], dtype=np.int32)
        idx = {int(m): i for i, m in enumerate(sts)}
        occ_all = np.array([[(int(m) >> s) & 1 for s in range(L)] for m in sts], dtype=np.float64)
        sectors[n] = (sts, idx, occ_all)

    sts6, _, _ = sectors[6]
    _, idx7, _ = sectors[7]
    _, idx5, _ = sectors[5]
    cdag_6to7, c_6to5 = [], []
    for s in range(4):
        bit = 1 << s
        lmask = bit - 1
        r7, c7, d7 = [], [], []
        r5, c5, d5 = [], [], []
        for j, st in enumerate(sts6):
            st_i = int(st)
            sgn = -1.0 if (bin(st_i & lmask).count("1") & 1) else 1.0
            if (st_i & bit) == 0:
                r7.append(idx7[st_i | bit])
                c7.append(j)
                d7.append(sgn)
            else:
                r5.append(idx5[st_i ^ bit])
                c5.append(j)
                d5.append(sgn)
        cdag_6to7.append(csr_matrix((d7, (r7, c7)), shape=(len(idx7), len(sts6))))
        c_6to5.append(csr_matrix((d5, (r5, c5)), shape=(len(idx5), len(sts6))))

    active_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            active_pairs.append((i, j))
    for off in (4, 8):
        for i in range(off, off + 4):
            for j in range(i + 1, off + 4):
                active_pairs.append((i, j))
    for i in range(4):
        for j in range(4, 12):
            active_pairs.append((i, j))

    hop_stencils = {n: {} for n in (5, 6, 7)}
    for n in (5, 6, 7):
        sts, idx, _ = sectors[n]
        for i, j in active_pairs:
            bi, bj = 1 << i, 1 << j
            bmask = ((1 << j) - 1) ^ ((1 << (i + 1)) - 1)
            rows, cols, sgns = [], [], []
            for col, st in enumerate(sts):
                st_i = int(st)
                if ((st_i & bj) != 0) and ((st_i & bi) == 0):
                    sgn = -1.0 if (bin(st_i & bmask).count("1") & 1) else 1.0
                    row = idx[st_i ^ bj ^ bi]
                    rows.extend([row, col])
                    cols.extend([col, row])
                    sgns.extend([sgn, sgn])
            hop_stencils[n][(i, j)] = (
                np.array(rows, dtype=np.int32),
                np.array(cols, dtype=np.int32),
                np.array(sgns, dtype=np.float64),
            )

    c_bits = sts6 & 0xF
    b_bits = sts6 >> 4
    n_c = np.array([bin(int(x)).count("1") for x in c_bits], dtype=np.int32)
    cb_groups = {}
    for nc in range(5):
        idxs = np.where(n_c == nc)[0]
        c_vals = np.unique(c_bits[idxs])
        b_vals = np.unique(b_bits[idxs])
        c_map = {int(v): k for k, v in enumerate(c_vals)}
        b_map = {int(v): k for k, v in enumerate(b_vals)}
        mat_idx = np.full((len(c_vals), len(b_vals)), -1, dtype=np.int32)
        for st_idx in idxs:
            mat_idx[c_map[int(c_bits[st_idx])], b_map[int(b_bits[st_idx])]] = st_idx
        cb_groups[nc] = (c_vals, b_vals, mat_idx)

    return sectors, cdag_6to7, c_6to5, hop_stencils, cb_groups


def _assemble_H1_csr(n_elec: int, H1_orb: np.ndarray, sectors, hop_stencils) -> csr_matrix:
    sts, _, occ_all = sectors[n_elec]
    dim = len(sts)
    rows_list = [np.arange(dim, dtype=np.int32)]
    cols_list = [np.arange(dim, dtype=np.int32)]
    data_list = [occ_all @ np.diag(H1_orb)]
    for (i, j), (r, c, s) in hop_stencils[n_elec].items():
        val = H1_orb[i, j]
        if abs(val) > 1e-14 and len(r) > 0:
            rows_list.append(r)
            cols_list.append(c)
            data_list.append(val * s)
    return csr_matrix((np.concatenate(data_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
                      shape=(dim, dim))


def _lanczos_gf_iw_sparse(H_up: csr_matrix, H_dn_T: csr_matrix, U_diag_2d: np.ndarray,
                          v0_2d: np.ndarray, E0: float, wn: np.ndarray, sign: float, n_krylov: int = 50):
    norm2 = float(np.sum(v0_2d * v0_2d))
    if norm2 < 1e-14:
        return np.zeros(len(wn), dtype=np.complex128)
    q_prev = np.zeros_like(v0_2d)
    q = v0_2d / math.sqrt(norm2)
    alphas, betas = [], []
    beta = 0.0
    for k in range(n_krylov):
        w = H_up.dot(q) + H_dn_T.dot(q.T).T + U_diag_2d * q
        if k > 0:
            w -= beta * q_prev
        alpha = float(np.sum(q * w))
        w -= alpha * q
        alphas.append(alpha)
        beta = math.sqrt(max(float(np.sum(w * w)), 0.0))
        if beta < 1e-11:
            break
        betas.append(beta)
        q_prev = q
        q = w / beta
    m = len(alphas)
    T = np.diag(alphas)
    if m > 1:
        b = np.array(betas[: m - 1])
        T += np.diag(b, 1) + np.diag(b, -1)
    evals, evecs = np.linalg.eigh(T)
    wts = norm2 * (evecs[0, :] ** 2)
    return np.sum(wts[None, :] / (1j * wn[:, None] - sign * (evals - E0)[None, :]), axis=1)


def _compute_12site_observables(psi_66: np.ndarray, sectors, cb_groups, c_6to5) -> dict:
    _, _, occ6 = sectors[6]
    prob = psi_66 * psi_66

    n0 = occ6[:, 0]
    d_occ = float(np.sum(prob * np.outer(n0, n0)))
    P_1 = 0.5 - 2.0 * d_occ * (1.0 - 2.0 * d_occ)
    S2_1 = -math.log(max(P_1, 1e-12))
    phi_1 = 4.0 * (0.5 - P_1)

    rho_2x2 = np.zeros((256, 256), dtype=np.float64)
    for ncu in range(5):
        c_u_vals, b_u_vals, idx_u = cb_groups[ncu]
        nu_c, nu_b = len(c_u_vals), len(b_u_vals)
        for ncd in range(5):
            c_d_vals, b_d_vals, idx_d = cb_groups[ncd]
            nd_c, nd_b = len(c_d_vals), len(b_d_vals)
            sub = psi_66[idx_u.ravel(), :][:, idx_d.ravel()].reshape(nu_c, nu_b, nd_c, nd_b)
            M = sub.transpose(0, 2, 1, 3).reshape(nu_c * nd_c, nu_b * nd_b)
            c_keys = (c_u_vals[:, None] * 16 + c_d_vals[None, :]).ravel()
            rho_2x2[np.ix_(c_keys, c_keys)] = M @ M.T

    tr_check = float(np.trace(rho_2x2))
    P_cluster = float(np.sum(rho_2x2 * rho_2x2))
    S2_cluster = -math.log(max(P_cluster, 1e-12))

    # Exact U(1) symmetry-resolved decomposition: charge-number (S2_chg) vs configurational (S2_conf, Nc=4)
    diag_r = np.diag(rho_2x2)
    c_all = np.arange(256)
    cu_all, cd_all = c_all >> 4, c_all & 0xF
    nc_all = np.array([bin(int(x)).count("1") for x in cu_all], dtype=np.int32) + np.array([bin(int(x)).count("1") for x in cd_all], dtype=np.int32)
    p_nc = np.zeros(9, dtype=np.float64)
    P_conf_nc = np.ones(9, dtype=np.float64)
    for n_val in range(9):
        msk = np.where(nc_all == n_val)[0]
        pn = float(np.sum(diag_r[msk]))
        p_nc[n_val] = pn
        if pn > 1e-12:
            sub_r = rho_2x2[np.ix_(msk, msk)] / pn
            P_conf_nc[n_val] = float(np.sum(sub_r * sub_r))
    P_chg = float(np.sum(p_nc * p_nc))
    S2_chg = -math.log(max(P_chg, 1e-12))
    S2_conf = S2_cluster - S2_chg
    P_conf_Nc4 = float(P_conf_nc[4])
    sym_decomp_err = abs(P_cluster - float(np.sum((p_nc * p_nc) * P_conf_nc)))

    # Trace sites (2,3) out of rho_{2x2} with exact fermionic crossing sign -> 2-site rho_{01} -> I_2(0:1)
    n23_u = np.array([bin(int(x >> 2)).count("1") for x in cu_all])
    n01_d = np.array([bin(int(x & 3)).count("1") for x in cd_all])
    sgn_256 = np.where((n23_u * n01_d) % 2 == 1, -1.0, 1.0)
    rho_signed = rho_2x2 * np.outer(sgn_256, sgn_256)
    a_idx = ((cu_all & 3) << 2) | (cd_all & 3)
    r_idx = ((cu_all >> 2) << 2) | (cd_all >> 2)
    rho_01 = np.zeros((16, 16), dtype=np.float64)
    for r in range(16):
        mask = np.where(r_idx == r)[0]
        m_ord = mask[np.argsort(a_idx[mask])]
        rho_01 += rho_signed[np.ix_(m_ord, m_ord)]
    S2_01 = -math.log(max(float(np.sum(rho_01 * rho_01)), 1e-12))
    I2_01 = 2.0 * S2_1 - S2_01

    sz0 = 0.5 * (occ6[:, 0][:, None] - occ6[:, 0][None, :])
    sz1 = 0.5 * (occ6[:, 1][:, None] - occ6[:, 1][None, :])
    s0s1 = float(3.0 * np.sum(prob * sz0 * sz1))

    def bond_ann(i, j):
        t1 = c_6to5[j].dot(c_6to5[i].dot(psi_66).T).T
        t2 = c_6to5[i].dot(c_6to5[j].dot(psi_66).T).T
        return (1.0 / math.sqrt(2.0)) * (t1 + t2)

    b01, b23, b12, b30 = bond_ann(0, 1), bond_ann(2, 3), bond_ann(1, 2), bond_ann(3, 0)
    vd = 0.5 * (b01 + b23 - b12 - b30)
    vs = 0.5 * (b01 + b23 + b12 + b30)

    return {
        "d_occ": d_occ,
        "P_1": P_1,
        "phi_1": phi_1,
        "phi_1_sq": phi_1 * phi_1,
        "P_cluster": P_cluster,
        "one_minus_P_cluster": 1.0 - P_cluster,
        "S2_cluster": S2_cluster,
        "P_chg": P_chg,
        "one_minus_P_chg": 1.0 - P_chg,
        "S2_chg": S2_chg,
        "S2_conf": S2_conf,
        "P_conf_Nc4": P_conf_Nc4,
        "one_minus_P_conf_Nc4": 1.0 - P_conf_Nc4,
        "p_Nc4": float(p_nc[4]),
        "sym_decomp_err": sym_decomp_err,
        "rho_2x2_trace": tr_check,
        "I2_01": I2_01,
        "S0_dot_S1": s0s1,
        "pair_d_weight": float(np.sum(vd * vd)),
        "pair_s_weight": float(np.sum(vs * vs)),
    }


def run_12site_cdmft_sweep(Us_t=None) -> dict:
    """Run exact 12-site (2x2 plaquette + Nb = 8 bath) half-filled 2D ED-CDMFT convergence sweep."""
    if Us_t is None:
        Us_t = [0.0, 2.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 10.0]
    sectors, cdag_6to7, c_6to5, hop_stencils, cb_groups = _build_fock_12site()
    t = 0.25
    beta_eff = 50.0
    n_mats = 50
    wn = (2 * np.arange(n_mats) + 1) * math.pi / beta_eff
    iw = 1j * wn

    nk = 16
    ks = (math.pi / nk) * (np.arange(nk) + 0.5) - 0.5 * math.pi
    t_lat_arr = np.array([
        -t * np.array([
            [0, 1 + np.exp(-2j * kx), 0, 1 + np.exp(-2j * ky)],
            [1 + np.exp(2j * kx), 0, 1 + np.exp(-2j * ky), 0],
            [0, 1 + np.exp(2j * ky), 0, 1 + np.exp(2j * kx)],
            [1 + np.exp(2j * ky), 0, 1 + np.exp(-2j * kx), 0],
        ], dtype=np.complex128)
        for kx in ks for ky in ks
    ])
    t_c = t * _T_PLAQUETTE_UNIT
    eps_c_K = np.diag(_UK.T @ t_c @ _UK)

    occ6 = sectors[6][2][:, :4]
    occ7 = sectors[7][2][:, :4]
    occ5 = sectors[5][2][:, :4]
    weights = 1.0 / (wn + 0.3)

    x_b = np.array([-0.65, 0.25, 0.28, 0.22, 0.20, 0.26], dtype=np.float64)
    rng_init = np.random.default_rng(42)
    psi_cur = None
    rows = []

    for ut in Us_t:
        U = ut * t
        U_66 = U * ((occ6 - 0.5) @ (occ6 - 0.5).T)
        U_76 = U * ((occ7 - 0.5) @ (occ6 - 0.5).T)
        U_56 = U * ((occ5 - 0.5) @ (occ6 - 0.5).T)
        Delta_K_cur = None

        for it in range(14):
            e0a, e0b, v0a, v0b, e1, v1 = x_b[0], x_b[1], abs(x_b[2]), abs(x_b[3]), abs(x_b[4]), abs(x_b[5])
            H1_orb = np.zeros((12, 12), dtype=np.float64)
            H1_orb[:4, :4] = t_c
            H1_orb[4:8, 4:8] = _UK @ np.diag([e0a, +e1, +e1, -e0a]) @ _UK.T
            H1_orb[8:12, 8:12] = _UK @ np.diag([e0b, -e1, -e1, -e0b]) @ _UK.T
            VA = _UK @ np.diag([v0a, v1, v1, v0a]) @ _UK.T
            VB = _UK @ np.diag([v0b, v1, v1, v0b]) @ _UK.T
            H1_orb[:4, 4:8] = VA
            H1_orb[4:8, :4] = VA.T
            H1_orb[:4, 8:12] = VB
            H1_orb[8:12, :4] = VB.T

            H1_6 = _assemble_H1_csr(6, H1_orb, sectors, hop_stencils)
            H1_7 = _assemble_H1_csr(7, H1_orb, sectors, hop_stencils)
            H1_5 = _assemble_H1_csr(5, H1_orb, sectors, hop_stencils)
            H1_6_T = H1_6.T.tocsr()

            dim6 = H1_6.shape[0]
            def mv(vec):
                P = vec.reshape(dim6, dim6)
                return (H1_6.dot(P) + H1_6_T.dot(P.T).T + U_66 * P).ravel()

            op = LinearOperator((dim6 * dim6, dim6 * dim6), matvec=mv, dtype=np.float64)
            v0_arg = rng_init.standard_normal(dim6 * dim6) if psi_cur is None else psi_cur.ravel()
            evals, evecs = eigsh(op, k=1, which="SA", v0=v0_arg, tol=1e-7, maxiter=250)
            E0 = float(evals[0])
            psi0 = evecs[:, 0].reshape(dim6, dim6)
            psi_cur = psi0

            GK = np.zeros((n_mats, 4), dtype=np.complex128)
            for k_idx in (0, 1):
                u_vec = _UK[:, k_idx]
                v_p = sum(u_vec[s] * cdag_6to7[s].dot(psi0) for s in range(4))
                v_h = sum(u_vec[s] * c_6to5[s].dot(psi0) for s in range(4))
                GK[:, k_idx] = (
                    _lanczos_gf_iw_sparse(H1_7, H1_6_T, U_76, v_p, E0, wn, sign=+1.0)
                    + _lanczos_gf_iw_sparse(H1_5, H1_6_T, U_56, v_h, E0, wn, sign=-1.0)
                )
            GK[:, 2] = GK[:, 1]
            GK[:, 3] = -np.conj(GK[:, 0])

            Delta_K_fit = np.column_stack([
                (v0a * v0a) / (iw - e0a) + (v0b * v0b) / (iw - e0b),
                (v1 * v1) / (iw - e1) + (v1 * v1) / (iw + e1),
                (v1 * v1) / (iw - e1) + (v1 * v1) / (iw + e1),
                (v0a * v0a) / (iw + e0a) + (v0b * v0b) / (iw + e0b),
            ])
            Sigma_K = iw[:, None] - eps_c_K[None, :] - Delta_K_fit - 1.0 / GK

            G_loc_K = np.zeros((n_mats, 4), dtype=np.complex128)
            for iw_i in range(n_mats):
                Sig_r = (_UK * Sigma_K[iw_i][None, :]) @ _UK.T
                M_inv = np.linalg.inv(iw[iw_i] * np.eye(4)[None, :, :] - t_lat_arr - Sig_r[None, :, :])
                G_loc_K[iw_i] = np.diag(_UK.T @ np.mean(M_inv, axis=0) @ _UK)

            Delta_K_new = iw[:, None] - eps_c_K[None, :] - Sigma_K - 1.0 / G_loc_K
            Delta_K_cur = Delta_K_new if Delta_K_cur is None else (0.35 * Delta_K_cur + 0.65 * Delta_K_new)

            def loss_k0(p):
                d0 = (p[2] ** 2) / (iw - p[0]) + (p[3] ** 2) / (iw - p[1]) - Delta_K_cur[:, 0]
                return float(np.sum(weights * (np.abs(d0) ** 2)))

            def loss_k1(p):
                ce1, cv1 = abs(p[0]), p[1]
                d1 = (cv1 ** 2) / (iw - ce1) + (cv1 ** 2) / (iw + ce1) - Delta_K_cur[:, 1]
                return float(np.sum(weights * (np.abs(d1) ** 2)))

            r0 = minimize(loss_k0, x_b[:4], method="BFGS", options={"gtol": 1e-7, "maxiter": 120})
            r1 = minimize(loss_k1, x_b[4:], method="BFGS", options={"gtol": 1e-7, "maxiter": 120})
            x_new = np.array([r0.x[0], r0.x[1], abs(r0.x[2]), abs(r0.x[3]), abs(r1.x[0]), abs(r1.x[1])])
            dx = float(np.max(np.abs(x_new - x_b)))
            x_b = x_new
            if dx < 1e-3 and it >= 4:
                break

        sl_an = -float(np.imag(Sigma_K[0, 1])) / float(wn[0])
        Z_AN = 1.0 / (1.0 + max(0.0, sl_an)) if sl_an > -1e-4 else 0.0
        sl_00 = -float(np.imag(Sigma_K[0, 0])) / float(wn[0])
        Z_00 = 1.0 / (1.0 + max(0.0, sl_00)) if sl_00 > -1e-4 else 0.0

        obs = _compute_12site_observables(psi0, sectors, cb_groups, c_6to5)
        obs.update({
            "U_over_D": float(U),
            "U_over_t": float(ut),
            "Z_AN": float(Z_AN),
            "Z_00": float(Z_00),
            "e1": float(x_b[4]),
            "v1": float(x_b[5]),
            "iters": it + 1,
        })
        rows.append(obs)

    def0 = rows[0]["one_minus_P_cluster"]
    def_conf0 = rows[0]["one_minus_P_conf_Nc4"]
    s2conf0 = rows[0]["S2_conf"]
    for r in rows:
        r["phi_clus"] = r["one_minus_P_cluster"] / def0
        r["phi_cluster_coarising"] = r["phi_1_sq"] * r["phi_clus"]
        r["phi_cluster_sq"] = r["phi_1_sq"] * (r["phi_clus"] ** 2)
        r["phi_conf4"] = r["one_minus_P_conf_Nc4"] / def_conf0
        r["phi_S2conf"] = r["S2_conf"] / s2conf0
        r["phi1_sq_phi_conf4"] = r["phi_1_sq"] * r["phi_conf4"]
        r["phi1_sq_phi_S2conf"] = r["phi_1_sq"] * r["phi_S2conf"]

    sub = [r for r in rows if r["U_over_t"] > 0.0]
    rmse_gutz = math.sqrt(float(np.mean([(r["phi_1"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_p1sq = math.sqrt(float(np.mean([(r["phi_1_sq"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_cc = math.sqrt(float(np.mean([(r["phi_cluster_coarising"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_cc2 = math.sqrt(float(np.mean([(r["phi_cluster_sq"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_conf4 = math.sqrt(float(np.mean([(r["phi1_sq_phi_conf4"] - r["Z_AN"]) ** 2 for r in sub])))
    rmse_s2conf = math.sqrt(float(np.mean([(r["phi1_sq_phi_S2conf"] - r["Z_AN"]) ** 2 for r in sub])))

    return {
        "rows": rows,
        "one_minus_P_cluster_U0": float(def0),
        "one_minus_P_conf_Nc4_U0": float(def_conf0),
        "S2_conf_U0": float(s2conf0),
        "rmse_gutzwiller": float(rmse_gutz),
        "rmse_phi1_sq": float(rmse_p1sq),
        "rmse_phi1_sq_phi_clus": float(rmse_cc),
        "rmse_phi1_sq_phi_clus_sq": float(rmse_cc2),
        "rmse_phi1_sq_phi_conf4": float(rmse_conf4),
        "rmse_phi1_sq_phi_S2conf": float(rmse_s2conf),
    }


# =============================================================================
# PART B: Frustrated (t' = -0.25t) Half-Filling, Grand-Canonical Hole Doping,
#         and Exact Momentum-Resolved Sector Purity P_K = Tr(rho_K^2)
# =============================================================================

def _build_4orb_manybody_rotation(U4: np.ndarray) -> np.ndarray:
    W = np.zeros((16, 16), dtype=np.float64)
    for m_k in range(16):
        orbs_k = [b for b in range(4) if (m_k >> b) & 1]
        nk = len(orbs_k)
        for m_r in range(16):
            orbs_r = [b for b in range(4) if (m_r >> b) & 1]
            if len(orbs_r) != nk:
                continue
            W[m_r, m_k] = 1.0 if nk == 0 else float(np.linalg.det(U4[np.ix_(orbs_r, orbs_k)]))
    return W


_W_FULL_4ORB = np.kron(_build_4orb_manybody_rotation(_UK), _build_4orb_manybody_rotation(_UK))


def _build_fock_8site_all():
    L = 8
    sectors = {}
    for n in range(L + 1):
        sts = np.array([m for m in range(1 << L) if bin(m).count("1") == n], dtype=np.int32)
        idx = {int(m): i for i, m in enumerate(sts)}
        occ_all = np.array([[(int(m) >> s) & 1 for s in range(L)] for m in sts], dtype=np.float64)
        sectors[n] = (sts, idx, occ_all)
    cdag, cann = {}, {}
    for n in range(L):
        sts_n, _, _ = sectors[n]
        _, idx_p, _ = sectors[n + 1]
        for s in range(4):
            M = np.zeros((len(idx_p), len(sts_n)), dtype=np.float64)
            bit = 1 << s
            lmask = bit - 1
            for j, st in enumerate(sts_n):
                st_i = int(st)
                if (st_i & bit) == 0:
                    sgn = -1.0 if (bin(st_i & lmask).count("1") & 1) else 1.0
                    M[idx_p[st_i | bit], j] = sgn
            cdag[(n, s)] = M
            cann[(n + 1, s)] = M.T
    return sectors, cdag, cann


_SEC8_ALL, _CDAG8_ALL, _CANN8_ALL = _build_fock_8site_all()


def _build_onebody_8_gen(n_elec: int, H1_orb: np.ndarray) -> np.ndarray:
    sts, idx, occ_all = _SEC8_ALL[n_elec]
    H = np.diag(occ_all @ np.diag(H1_orb))
    nz = [(i, j, H1_orb[i, j]) for i in range(8) for j in range(8) if i != j and abs(H1_orb[i, j]) > 1e-14]
    for col, st in enumerate(sts):
        st_i = int(st)
        for i, j, val in nz:
            if ((st_i >> j) & 1) and not ((st_i >> i) & 1):
                lo, hi = (i, j) if i < j else (j, i)
                bmask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                sgn = -1.0 if (bin(st_i & bmask).count("1") & 1) else 1.0
                H[idx[st_i ^ (1 << j) ^ (1 << i)], col] += sgn * val
    return H


def _lanczos_gf_8_gen(H_up, H_dn, U_diag, v0, E0, wn, sign, n_krylov=48):
    norm2 = float(np.sum(v0 * v0))
    if norm2 < 1e-14:
        return np.zeros(len(wn), dtype=np.complex128)
    q_prev = np.zeros_like(v0)
    q = v0 / math.sqrt(norm2)
    alphas, betas = [], []
    beta = 0.0
    for k in range(n_krylov):
        w = (H_up @ q) + (q @ H_dn.T) + U_diag * q
        if k > 0:
            w -= beta * q_prev
        alpha = float(np.sum(q * w))
        w -= alpha * q
        alphas.append(alpha)
        beta = math.sqrt(max(float(np.sum(w * w)), 0.0))
        if beta < 1e-11:
            break
        betas.append(beta)
        q_prev = q
        q = w / beta
    m = len(alphas)
    T = np.diag(alphas)
    if m > 1:
        b = np.array(betas[: m - 1])
        T += np.diag(b, 1) + np.diag(b, -1)
    evals, evecs = np.linalg.eigh(T)
    wts = norm2 * (evecs[0, :] ** 2)
    return np.sum(wts[None, :] / (1j * wn[:, None] - sign * (evals - E0)[None, :]), axis=1)


def _build_lattice_t_k(t: float, tp: float, nk: int = 16):
    ks = (math.pi / nk) * (np.arange(nk) + 0.5) - 0.5 * math.pi
    t_lat = []
    for kx in ks:
        ex, exc = np.exp(-2j * kx), np.exp(2j * kx)
        for ky in ks:
            ey, eyc = np.exp(-2j * ky), np.exp(2j * ky)
            d02 = (1.0 + ex) * (1.0 + ey)
            d13 = (1.0 + exc) * (1.0 + ey)
            t_lat.append(np.array([
                [0.0,               -t * (1 + ex),  -tp * d02,          -t * (1 + ey)],
                [-t * (1 + exc),    0.0,            -t * (1 + ey),      -tp * d13],
                [-tp * np.conj(d02),-t * (1 + eyc), 0.0,                -t * (1 + exc)],
                [-t * (1 + eyc),    -tp * np.conj(d13), -t * (1 + ex),  0.0],
            ], dtype=np.complex128))
    t_c = np.array([
        [0.0, -t, -tp, -t],
        [-t, 0.0, -t, -tp],
        [-tp, -t, 0.0, -t],
        [-t, -tp, -t, 0.0],
    ], dtype=np.float64)
    return np.array(t_lat), t_c


def _extract_general_observables(states_weights) -> dict:
    rho_2x2 = np.zeros((256, 256), dtype=np.float64)
    n_up_avg = 0.0
    d_occ = 0.0
    s0s1 = 0.0

    for nu, nd, psi, w in states_weights:
        if w < 1e-10:
            continue
        sts_u, _, occ_u = _SEC8_ALL[nu]
        sts_d, _, occ_d = _SEC8_ALL[nd]
        prob = psi * psi
        n0u, n0d = occ_u[:, 0], occ_d[:, 0]
        n_up_avg += w * float(np.sum(prob * n0u[:, None]))
        d_occ += w * float(np.sum(prob * np.outer(n0u, n0d)))
        sz0 = 0.5 * (occ_u[:, 0][:, None] - occ_d[:, 0][None, :])
        sz1 = 0.5 * (occ_u[:, 1][:, None] - occ_d[:, 1][None, :])
        s0s1 += w * float(3.0 * np.sum(prob * sz0 * sz1))

        M_cb = np.zeros((256, 256), dtype=np.float64)
        cu_arr, bu_arr = sts_u & 0xF, sts_u >> 4
        cd_arr, bd_arr = sts_d & 0xF, sts_d >> 4
        nbu_arr = np.array([bin(int(x)).count("1") for x in bu_arr])
        ncd_arr = np.array([bin(int(x)).count("1") for x in cd_arr])
        for iu in range(len(sts_u)):
            cu, bu, nbu = int(cu_arr[iu]), int(bu_arr[iu]), int(nbu_arr[iu])
            row_psi = psi[iu]
            for idn in np.where(np.abs(row_psi) > 1e-14)[0]:
                sgn = -1.0 if ((nbu * int(ncd_arr[idn])) & 1) else 1.0
                M_cb[cu * 16 + int(cd_arr[idn]), bu * 16 + int(bd_arr[idn])] += sgn * row_psi[idn]
        rho_2x2 += w * (M_cb @ M_cb.T)

    p_dd = d_occ
    p_up = max(n_up_avg - d_occ, 0.0)
    p_00 = max(1.0 - 2.0 * n_up_avg + d_occ, 0.0)
    P_1 = p_00 ** 2 + 2.0 * (p_up ** 2) + p_dd ** 2
    delta = 1.0 - 2.0 * n_up_avg
    g_t = ((math.sqrt(max(d_occ, 0.0)) + math.sqrt(max(p_00, 0.0))) ** 2) * p_up / max(n_up_avg * (1.0 - n_up_avg), 1e-12)

    P_cluster = float(np.sum(rho_2x2 * rho_2x2))
    rho_K = _W_FULL_4ORB.T @ rho_2x2 @ _W_FULL_4ORB
    unitary_err = abs(P_cluster - float(np.sum(rho_K * rho_K)))

    def trace_subset(keep_bits):
        rest_bits = [b for b in range(4) if b not in keep_bits]
        nk_b = len(keep_bits)
        dim_a, dim_r = 1 << (2 * nk_b), 1 << (2 * (4 - nk_b))
        def perm_sign(mask):
            order = keep_bits + rest_bits
            pos = {b: p for p, b in enumerate(order)}
            occ = [b for b in range(4) if (mask >> b) & 1]
            inv = sum(1 for a_i in range(len(occ)) for b_i in range(a_i + 1, len(occ)) if pos[occ[a_i]] > pos[occ[b_i]])
            return -1.0 if (inv & 1) else 1.0
        a_idx = np.zeros(256, dtype=np.int32)
        r_idx = np.zeros(256, dtype=np.int32)
        sgn = np.ones(256, dtype=np.float64)
        for c in range(256):
            ku, kd = c >> 4, c & 0xF
            au = sum(((ku >> b) & 1) << i for i, b in enumerate(keep_bits))
            ad = sum(((kd >> b) & 1) << i for i, b in enumerate(keep_bits))
            ru = sum(((ku >> b) & 1) << i for i, b in enumerate(rest_bits))
            rd = sum(((kd >> b) & 1) << i for i, b in enumerate(rest_bits))
            sc = -1.0 if ((bin(ru).count("1") * bin(ad).count("1")) & 1) else 1.0
            sgn[c] = perm_sign(ku) * perm_sign(kd) * sc
            a_idx[c] = (au << nk_b) | ad
            r_idx[c] = (ru << (4 - nk_b)) | rd
        rho_s = rho_K * np.outer(sgn, sgn)
        rho_sub = np.zeros((dim_a, dim_a), dtype=np.float64)
        for r in range(dim_r):
            mask = np.where(r_idx == r)[0]
            ord_m = mask[np.argsort(a_idx[mask])]
            rho_sub += rho_s[np.ix_(ord_m, ord_m)]
        return float(np.sum(rho_sub * rho_sub))

    return {
        "n_tot": float(2.0 * n_up_avg),
        "delta": float(delta),
        "d_occ": float(d_occ),
        "P_1": float(P_1),
        "g_t": float(g_t),
        "g_t_sq": float(g_t * g_t),
        "P_cluster": float(P_cluster),
        "one_minus_P_cluster": float(1.0 - P_cluster),
        "k_rotation_purity_err": float(unitary_err),
        "S0_dot_S1": float(s0s1),
        "P_K0": trace_subset([0]),
        "P_Kx": trace_subset([1]),
        "P_Kpi": trace_subset([3]),
        "P_sub_AN": trace_subset([1, 2]),
        "P_sub_ND": trace_subset([0, 3]),
    }


def _solve_cdmft_8_general(U: float, mu: float, t: float, tp: float, beta: float = 50.0,
                           x_init=None, sectors_to_use=None, max_iter: int = 18):
    n_mats = 48
    wn = (2 * np.arange(n_mats) + 1) * math.pi / beta
    iw = 1j * wn
    t_lat_arr, t_c = _build_lattice_t_k(t=t, tp=tp, nk=16)
    eps_c_K = np.diag(_UK.T @ t_c @ _UK)
    x_b = np.array([-0.55, 0.05, 0.55, 0.35, 0.35, 0.35]) if x_init is None else np.array(x_init, dtype=np.float64).copy()
    if sectors_to_use is None:
        sectors_to_use = [(4, 4), (4, 3), (3, 4), (3, 3), (3, 2), (2, 3), (2, 2)]
    weights_fit = 1.0 / (wn + 0.3)
    Delta_K_cur = None

    for it in range(max_iter):
        e0, e1, e3, v0, v1, v3 = x_b[0], x_b[1], x_b[2], abs(x_b[3]), abs(x_b[4]), abs(x_b[5])
        H1_orb = np.zeros((8, 8), dtype=np.float64)
        H1_orb[:4, :4] = t_c - mu * np.eye(4)
        H1_orb[4:, 4:] = _UK @ np.diag([e0, e1, e1, e3]) @ _UK.T
        V_mat = _UK @ np.diag([v0, v1, v1, v3]) @ _UK.T
        H1_orb[:4, 4:] = V_mat
        H1_orb[4:, :4] = V_mat.T
        H1_cache = {n: _build_onebody_8_gen(n, H1_orb) for n in range(1, 6)}

        cand, E_min = [], 1e30
        rng_loc = np.random.default_rng(42)
        for nu, nd in sectors_to_use:
            Hu, Hd = H1_cache[nu], H1_cache[nd]
            du, dd = Hu.shape[0], Hd.shape[0]
            Um = U * (_SEC8_ALL[nu][2][:, :4] @ _SEC8_ALL[nd][2][:, :4].T)
            def mv(vec, _Hu=Hu, _Hd=Hd, _Um=Um, r=du, c=dd):
                P = vec.reshape(r, c)
                return ((_Hu @ P) + (P @ _Hd.T) + _Um * P).ravel()
            evs, evecs = eigsh(LinearOperator((du * dd, du * dd), matvec=mv, dtype=np.float64),
                               k=min(2, du * dd - 2), which="SA", v0=rng_loc.standard_normal(du * dd), tol=1e-7, maxiter=250)
            for m_i, e_val in enumerate(evs):
                e_f = float(e_val)
                E_min = min(E_min, e_f)
                cand.append((nu, nd, e_f, evecs[:, m_i].reshape(du, dd)))

        Z_part = sum(math.exp(-beta * (e - E_min)) for (_, _, e, _) in cand if beta * (e - E_min) < 35.0)
        active = [(nu, nd, e, psi, math.exp(-beta * (e - E_min)) / Z_part)
                  for (nu, nd, e, psi) in cand if beta * (e - E_min) < 35.0 and math.exp(-beta * (e - E_min)) / Z_part > 1e-6]

        GK = np.zeros((n_mats, 4), dtype=np.complex128)
        for nu, nd, E0, psi, w in active:
            Hd = H1_cache[nd]
            occ_d = _SEC8_ALL[nd][2][:, :4]
            Hp = H1_cache[nu + 1] if nu + 1 <= 5 else None
            Hh = H1_cache[nu - 1] if nu - 1 >= 1 else None
            Up = U * (_SEC8_ALL[nu + 1][2][:, :4] @ occ_d.T) if Hp is not None else None
            Uh = U * (_SEC8_ALL[nu - 1][2][:, :4] @ occ_d.T) if Hh is not None else None
            for k_idx in (0, 1, 3):
                u_vec = _UK[:, k_idx]
                g_tot = np.zeros(n_mats, dtype=np.complex128)
                if Hp is not None:
                    v_p = sum(u_vec[s] * (_CDAG8_ALL[(nu, s)] @ psi) for s in range(4))
                    g_tot += _lanczos_gf_8_gen(Hp, Hd, Up, v_p, E0, wn, sign=+1.0)
                if Hh is not None:
                    v_h = sum(u_vec[s] * (_CANN8_ALL[(nu, s)] @ psi) for s in range(4))
                    g_tot += _lanczos_gf_8_gen(Hh, Hd, Uh, v_h, E0, wn, sign=-1.0)
                GK[:, k_idx] += w * g_tot
        GK[:, 2] = GK[:, 1]

        Delta_K_fit = np.column_stack([
            (v0 ** 2) / (iw - e0), (v1 ** 2) / (iw - e1), (v1 ** 2) / (iw - e1), (v3 ** 2) / (iw - e3)
        ])
        Sigma_K = iw[:, None] + mu - eps_c_K[None, :] - Delta_K_fit - 1.0 / GK

        G_loc_K = np.zeros((n_mats, 4), dtype=np.complex128)
        for iw_i in range(n_mats):
            Sig_r = (_UK * Sigma_K[iw_i][None, :]) @ _UK.T
            M_inv = np.linalg.inv((iw[iw_i] + mu) * np.eye(4)[None, :, :] - t_lat_arr - Sig_r[None, :, :])
            G_loc_K[iw_i] = np.diag(_UK.T @ np.mean(M_inv, axis=0) @ _UK)

        Delta_K_new = iw[:, None] + mu - eps_c_K[None, :] - Sigma_K - 1.0 / G_loc_K
        Delta_K_cur = Delta_K_new if Delta_K_cur is None else (0.4 * Delta_K_cur + 0.6 * Delta_K_new)

        x_new = np.zeros(6, dtype=np.float64)
        for slot, k_idx in enumerate([0, 1, 3]):
            def loss_k(p, ki=k_idx):
                diff = (p[1] ** 2) / (iw - p[0]) - Delta_K_cur[:, ki]
                return float(np.sum(weights_fit * (np.abs(diff) ** 2)))
            r = minimize(loss_k, [x_b[slot], x_b[slot + 3]], method="BFGS", options={"gtol": 1e-7, "maxiter": 100})
            x_new[slot], x_new[slot + 3] = r.x[0], abs(r.x[1])
        dx = float(np.max(np.abs(x_new - x_b)))
        x_b = x_new
        if dx < 1e-3 and it >= 5:
            break

    def z_sig(col):
        sl = -float(np.imag(col[0])) / float(wn[0])
        return 1.0 / (1.0 + max(0.0, sl)) if sl > -1e-4 else 0.0

    Sig_r0 = (_UK * Sigma_K[0][None, :]) @ _UK.T
    ph_N = np.array([1.0, 1j, -1.0, 1j])
    sig_N0 = 0.25 * complex(np.conj(ph_N) @ Sig_r0 @ ph_N)
    sl_N = -float(np.imag(sig_N0)) / float(wn[0])
    Z_nodal = 1.0 / (1.0 + max(0.0, sl_N)) if sl_N > -1e-4 else 0.0

    obs = _extract_general_observables([(nu, nd, psi, w) for (nu, nd, _, psi, w) in active])
    obs.update({
        "U_over_t": float(U / t),
        "tp_over_t": float(tp / t),
        "mu": float(mu),
        "Z_K0": float(z_sig(Sigma_K[:, 0])),
        "Z_AN": float(z_sig(Sigma_K[:, 1])),
        "Z_Kpi": float(z_sig(Sigma_K[:, 3])),
        "Z_nodal_per": float(Z_nodal),
    })
    return obs, x_b


def run_frustrated_and_doped_audit() -> dict:
    """Frustrated cuprate (t'/t = -0.25) half-filling + hole-doped (U/t = 8) + momentum-resolved P_K audit."""
    t, tp = 0.25, -0.0625

    # Half-filling frustrated sweep
    rows_hf, xb = [], None
    for ut in [0.0, 4.0, 6.0, 6.5, 7.0, 8.0, 10.0]:
        U = ut * t
        mu = 0.5 * U - 0.05 if ut <= 4 else 0.5 * U - 0.02
        for _ in range(5):
            obs, xb = _solve_cdmft_8_general(U, mu, t=t, tp=tp, x_init=xb,
                                             sectors_to_use=[(4, 4), (4, 3), (3, 4), (3, 3)], max_iter=16)
            err = obs["n_tot"] - 1.0
            if abs(err) < 0.015:
                break
            mu -= 0.6 * err * max(0.3, U / 4.0)
        rows_hf.append(obs)

    def0_tp = rows_hf[0]["one_minus_P_cluster"]
    for r in rows_hf:
        r["phi_clus"] = r["one_minus_P_cluster"] / def0_tp
        r["gt_sq_phi_clus"] = r["g_t_sq"] * r["phi_clus"]

    sub_hf = [r for r in rows_hf if r["U_over_t"] > 0]
    rmse_hf_gutz = math.sqrt(float(np.mean([(r["g_t"] - r["Z_AN"]) ** 2 for r in sub_hf])))
    rmse_hf_sq = math.sqrt(float(np.mean([(r["g_t_sq"] - r["Z_AN"]) ** 2 for r in sub_hf])))
    rmse_hf_cc = math.sqrt(float(np.mean([(r["gt_sq_phi_clus"] - r["Z_AN"]) ** 2 for r in sub_hf])))

    # Hole-doped frustrated sweep at U/t = 8.0
    rows_doped, xb_d = [], None
    for mu in [0.95, 0.70, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05]:
        obs, xb_d = _solve_cdmft_8_general(8.0 * t, mu, t=t, tp=tp, x_init=xb_d,
                                           sectors_to_use=[(4, 4), (4, 3), (3, 4), (3, 3), (3, 2), (2, 3), (2, 2)],
                                           max_iter=18)
        obs["phi_clus"] = obs["one_minus_P_cluster"] / def0_tp
        obs["gt_sq_phi_clus"] = obs["g_t_sq"] * obs["phi_clus"]
        rows_doped.append(obs)

    return {
        "frustrated_half_filling": {
            "rows": rows_hf,
            "one_minus_P_cluster_U0": float(def0_tp),
            "rmse_gutz": float(rmse_hf_gutz),
            "rmse_gt_sq": float(rmse_hf_sq),
            "rmse_gt_sq_phi_clus": float(rmse_hf_cc),
        },
        "frustrated_hole_doped_U8t": rows_doped,
    }


def run_12site_and_doped_full_audit() -> dict:
    t0 = time.time()
    c12 = run_12site_cdmft_sweep()
    fd = run_frustrated_and_doped_audit()
    return {
        "cdmft_12site_Nb8": c12,
        "frustrated_and_doped": fd,
        "elapsed_sec": round(time.time() - t0, 2),
    }


if __name__ == "__main__":
    out = run_12site_and_doped_full_audit()
    print(f"12-site RMSE(Z_AN): Gutz={out['cdmft_12site_Nb8']['rmse_gutzwiller']:.4f}, "
          f"Phi1^2={out['cdmft_12site_Nb8']['rmse_phi1_sq']:.4f}, "
          f"Phi1^2*Phi_c={out['cdmft_12site_Nb8']['rmse_phi1_sq_phi_clus']:.4f} in {out['elapsed_sec']}s")
