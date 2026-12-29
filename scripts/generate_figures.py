#!/usr/bin/env python3
"""
Pure-Python Vector PDF Figure Generator for Paper XVII v3
=========================================================
Builds 6 crisp, publication-grade two-panel vector PDF figures directly from
verified JSON results in results/.
"""

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = REPO / "paper"
OUT.mkdir(parents=True, exist_ok=True)


class VectorPDF:
    def __init__(self, width=540.0, height=232.0):
        self.w = float(width)
        self.h = float(height)
        self.cmds = []

    @staticmethod
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=0.6):
        self.cmds.append("q")
        if fill is not None:
            self.cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            self.cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} re {op}")
        self.cmds.append("Q")

    def line(self, x1, y1, x2, y2, color=(0, 0, 0), lw=0.8, dash=None):
        self.cmds.append("q")
        self.cmds.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w")
        if dash:
            self.cmds.append(f"[{' '.join(str(d) for d in dash)}] 0 d")
        self.cmds.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
        self.cmds.append("Q")

    def polyline(self, pts, color=(0, 0, 0), lw=1.4, dash=None):
        if len(pts) < 2:
            return
        self.cmds.append("q")
        self.cmds.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} RG {lw:.2f} w 1 j 1 J")
        if dash:
            self.cmds.append(f"[{' '.join(str(d) for d in dash)}] 0 d")
        x0, y0 = pts[0]
        seg = [f"{x0:.2f} {y0:.2f} m"] + [f"{x:.2f} {y:.2f} l" for x, y in pts[1:]]
        self.cmds.append(" ".join(seg) + " S")
        self.cmds.append("Q")

    def circle(self, cx, cy, r=2.2, fill=(0, 0, 0), stroke=None, lw=0.6):
        k = 0.55228475 * r
        self.cmds.append("q")
        if fill is not None:
            self.cmds.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            self.cmds.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {lw:.2f} w")
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(
            f"{cx+r:.2f} {cy:.2f} m "
            f"{cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} c "
            f"{cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} c "
            f"{cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} c "
            f"{cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} c {op}"
        )
        self.cmds.append("Q")

    def text(self, x, y, s, size=8.0, bold=False, color=(0.1, 0.1, 0.1), align="left", rotate=0.0):
        font = "/F2" if bold else "/F1"
        est_w = len(s) * size * 0.50
        dx = 0.0 if align == "left" else (-0.5 * est_w if align == "center" else -est_w)
        self.cmds.append("q")
        self.cmds.append(f"{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} rg")
        if abs(rotate) > 1e-3:
            rad = math.radians(rotate)
            c, sn = math.cos(rad), math.sin(rad)
            self.cmds.append(f"1 0 0 1 {x:.2f} {y:.2f} cm {c:.4f} {sn:.4f} {-sn:.4f} {c:.4f} 0 0 cm")
            self.cmds.append(f"BT {font} {size:.2f} Tf {dx:.2f} 0 Td ({self._esc(s)}) Tj ET")
        else:
            self.cmds.append(f"BT {font} {size:.2f} Tf {x+dx:.2f} {y:.2f} Td ({self._esc(s)}) Tj ET")
        self.cmds.append("Q")

    def save(self, path: Path):
        stream = "\n".join(self.cmds).encode("latin-1")
        objs = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            (f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
             f"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >> endobj\n").encode("latin-1"),
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
            f"6 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
        ]
        body = bytearray(b"%PDF-1.4\n")
        offsets = []
        for obj in objs:
            offsets.append(len(body))
            body.extend(obj)
        xref_pos = len(body)
        body.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets:
            body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        body.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
        path.write_bytes(bytes(body))


C_NAVY = (0.12, 0.27, 0.55)
C_TEAL = (0.05, 0.52, 0.48)
C_RED = (0.78, 0.20, 0.18)
C_ORANGE = (0.85, 0.48, 0.08)
C_PURPLE = (0.48, 0.25, 0.65)
C_GRAY = (0.45, 0.48, 0.52)
C_GRID = (0.88, 0.90, 0.92)


def draw_panel_box(pdf: VectorPDF, x0, y0, pw, ph, title, xlabel, ylabel):
    pdf.rect(x0, y0, pw, ph, fill=(0.99, 0.99, 0.995), stroke=(0.25, 0.25, 0.25), lw=0.7)
    pdf.text(x0 + pw * 0.5, y0 + ph + 7.5, title, size=8.5, bold=True, align="center")
    pdf.text(x0 + pw * 0.5, y0 - 23.0, xlabel, size=7.8, align="center")
    pdf.text(x0 - 30.0, y0 + ph * 0.5, ylabel, size=7.8, align="center", rotate=90.0)


def make_fig1(ed, sd):
    """Fig 1: (a) Exact ED-DMFT Z(U) vs Phi_pur^2 & Gutzwiller + Coexistence; (b) d(U) & P_imp(U) + Self-Dual Pade."""
    pdf = VectorPDF(540, 232)

    # Panel A: Quasiparticle weight Z(U)
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) ED-DMFT Mott Transition & Co-Arising Purity^2",
                   "Interaction U / D", "Quasiparticle Weight Z")

    mx = lambda u: x0 + (u / 4.0) * pw
    my = lambda v: y0 + (max(min(v, 1.05), 0.0) / 1.05) * ph
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [0, 1, 2, 3, 4]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.1, align="center")

    # Shade Bulla NRG coexistence [2.39, 2.94]
    bx1, bx2 = mx(2.39), mx(2.94)
    pdf.rect(bx1, y0, bx2 - bx1, ph, fill=(0.94, 0.96, 1.0), stroke=None)
    pdf.text(0.5 * (bx1 + bx2), y0 + ph - 11, "NRG", size=6.0, color=C_NAVY, align="center")

    mb = ed["metal_branch"]
    ib = ed["insulator_branch"]
    # Gutzwiller linear Phi_pur
    pdf.polyline([(mx(r["U"]), my(r["phi_pur"])) for r in mb], color=C_GRAY, lw=1.2, dash=[3, 2])
    # Brinkman-Rice Z_BR
    p24 = sd["pade_2_4_ph_one_param"]
    br = sd["brinkman_rice_ref"]
    pdf.polyline([(mx(u), my(z)) for u, z in zip(p24["U_grid"], br["Z_pred"])], color=C_ORANGE, lw=1.1, dash=[2, 2])
    # Co-Arising Square Phi_pur^2
    pdf.polyline([(mx(r["U"]), my(r["phi_pur_sq"])) for r in mb], color=C_TEAL, lw=1.5)
    # Exact ED-DMFT metal branch
    pts_m = [(mx(r["U"]), my(r["Z"])) for r in mb]
    pdf.polyline(pts_m, color=C_NAVY, lw=1.5)
    for px, py in pts_m:
        pdf.circle(px, py, r=1.9, fill=C_NAVY)
    # Gapped insulating branch (where gapped, Z < 0.02)
    pts_i = [(mx(r["U"]), my(r["Z"])) for r in ib if r["U"] >= ed["ed_spinodals"]["Uc1_ed"]]
    pdf.polyline(pts_i, color=C_RED, lw=1.5)
    for px, py in pts_i:
        pdf.circle(px, py, r=1.7, fill=C_RED)

    lx, ly = x0 + 5, y0 + 6
    pdf.rect(lx, ly, 114, 58, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("Exact ED-DMFT (metal)", C_NAVY, None),
        ("Co-Arising Phi_pur^2", C_TEAL, None),
        ("Gapped Insulator (ED)", C_RED, None),
        ("Gutzwiller Phi_pur", C_GRAY, [3, 2]),
        ("Brinkman-Rice Z_BR", C_ORANGE, [2, 2]),
    ]):
        yy = ly + 50 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 17, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 20, yy, lab, size=6.0)

    # Panel B: Double occupancy d(U) & Renyi-2 Purity P_imp(U) + Self-Dual [2/4] Pade
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Double Occupancy, Purity & Self-Dual Pade",
                   "Interaction U / D", "d(U) and Impurity Purity P_imp")

    mx1 = lambda u: x1 + (u / 4.0) * pw1
    my1 = lambda v: y1 + (max(min(v, 0.52), 0.0) / 0.52) * ph1
    for yv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [0, 1, 2, 3, 4]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv}", size=7.1, align="center")

    # P_imp = 0.5 Mott ceiling
    pdf.line(x1, my1(0.5), x1 + pw1, my1(0.5), color=C_GRAY, lw=0.7, dash=[3, 2])
    # Exact ED P_imp(U) and Self-Dual [2/4] P_pred
    pdf.polyline([(mx1(u), my1(p)) for u, p in zip(p24["U_grid"], p24["P_pred"])], color=C_PURPLE, lw=1.4, dash=[3, 2])
    for r in mb:
        pdf.circle(mx1(r["U"]), my1(r["purity_imp"]), r=2.0, fill=C_PURPLE)
    # Exact ED d(U) and Self-Dual [2/4] d_pred
    pdf.polyline([(mx1(u), my1(d)) for u, d in zip(p24["U_grid"], p24["d_pred"])], color=C_NAVY, lw=1.4)
    for r in mb:
        pdf.circle(mx1(r["U"]), my1(r["double_occ"]), r=2.0, fill=C_NAVY)
    # Strong-coupling superexchange D^2/(8 U^2) for U >= 1.6
    us_sc = [1.6 + 0.1 * k for k in range(25)]
    pdf.polyline([(mx1(u), my1(1.0 / (8.0 * u * u))) for u in us_sc], color=C_RED, lw=1.2, dash=[2, 2])

    lx2, ly2 = x1 + 6, y1 + 42
    pdf.rect(lx2, ly2, 118, 46, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("P_imp ED + Self-Dual [2/4]", C_PURPLE, [3, 2]),
        ("d(U) ED + Self-Dual [2/4]", C_NAVY, None),
        ("Superexchange D^2/(8U^2)", C_RED, [2, 2]),
    ]):
        yy = ly2 + 34 - idx * 12.0
        pdf.line(lx2 + 4, yy + 2, lx2 + 17, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx2 + 20, yy, lab, size=6.0)

    pdf.save(OUT / "fig1_mott_coexistence_and_purity.pdf")


def make_fig2(ipt, ed):
    """Fig 2: (a) Real-frequency Keldysh spectral function A(w); (b) Thermal ED-DMFT Renyi-2 purity across Widom line."""
    pdf = VectorPDF(540, 232)

    # Panel A: Spectral functions A(w)
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) Keldysh IPT-DMFT Spectral Function A(w)",
                   "Frequency w / D", "Spectral Density A(w)")

    ws = ipt["spectra_w_grid"]
    snaps = ipt["half_filled_spectra"]
    mx = lambda w: x0 + ((w + 4.0) / 8.0) * pw
    my = lambda v: y0 + (max(min(v, 0.72), 0.0) / 0.72) * ph

    for yv in [0.0, 0.2, 0.4, 0.6]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [-4, -2, 0, 2, 4]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.1, align="center")

    # Luttinger pinning line 2/pi = 0.6366
    pdf.line(x0, my(2.0 / math.pi), x0 + pw, my(2.0 / math.pi), color=C_GRAY, lw=0.8, dash=[3, 2])
    pdf.text(x0 + 4, my(2.0 / math.pi) + 3.0, "Luttinger 2/pi", size=6.1, color=C_GRAY)

    for key, col, dash in [
        ("U=0.0", C_GRAY, [3, 2]),
        ("U=2.2", C_TEAL, None),
        ("U=2.8", C_NAVY, None),
        ("U=3.5", C_RED, None),
    ]:
        pts = [(mx(w), my(a)) for w, a in zip(ws, snaps[key]) if -4.0 <= w <= 4.0]
        pdf.polyline(pts, color=col, lw=1.35, dash=dash)

    lx, ly = x0 + pw - 74, y0 + ph - 50
    pdf.rect(lx, ly, 70, 46, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("U = 0.0 D", C_GRAY, [3, 2]),
        ("U = 2.2 D", C_TEAL, None),
        ("U = 2.8 D", C_NAVY, None),
        ("U = 3.5 D (gap)", C_RED, None),
    ]):
        yy = ly + 37 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 19, yy, lab, size=6.0)

    # Panel B: Thermal ED-DMFT Renyi-2 purity P_imp(U, T) across T
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Thermal ED-DMFT Impurity Purity P_imp(U, T)",
                   "Temperature T / D", "Renyi-2 Impurity Purity P_imp")

    tw = ed["thermal_widom_purity"]
    ymin1, ymax1 = 0.30, 0.50
    mx1 = lambda t: x1 + (t / 0.26) * pw1
    my1 = lambda v: y1 + (max(min(v, ymax1), ymin1) - ymin1) / (ymax1 - ymin1) * ph1

    for yv in [0.30, 0.35, 0.40, 0.45, 0.50]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.2f}", size=6.9, align="right")
    for xv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv:.2f}", size=6.9, align="center")

    for key, col in [("U=1.8", C_TEAL), ("U=2.4", C_NAVY), ("U=2.8", C_ORANGE), ("U=3.4", C_RED)]:
        rows = tw[key]
        pts = [(mx1(r["T"]), my1(r["purity_imp"])) for r in rows]
        pdf.polyline(pts, color=col, lw=1.45)
        for px, py in pts:
            pdf.circle(px, py, r=2.1, fill=col)

    lx2, ly2 = x1 + pw1 - 74, y1 + 6
    pdf.rect(lx2, ly2, 70, 46, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col) in enumerate([
        ("U = 1.8 D", C_TEAL),
        ("U = 2.4 D", C_NAVY),
        ("U = 2.8 D", C_ORANGE),
        ("U = 3.4 D", C_RED),
    ]):
        yy = ly2 + 37 - idx * 10.5
        pdf.line(lx2 + 4, yy + 2, lx2 + 16, yy + 2, color=col, lw=1.3)
        pdf.text(lx2 + 19, yy, lab, size=6.0)

    pdf.save(OUT / "fig2_keldysh_spectra_and_widom.pdf")


def make_fig3(ipt):
    """Fig 3: (a) Bad-metal DC resistivity log10(rho_DC(T)); (b) Planckian ratio Gamma_qp / T."""
    pdf = VectorPDF(540, 232)
    bm = ipt["bad_metal_curves"]

    # Panel A: log10(rho_DC) vs T
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) Mott-Ioffe-Regel Bad-Metal Resistivity",
                   "Temperature T / D", "log10(DC Resistivity rho_DC)")

    ymin, ymax = -1.5, 2.5
    mx = lambda t: x0 + (t / 0.30) * pw
    my = lambda v: y0 + (max(min(v, ymax), ymin) - ymin) / (ymax - ymin) * ph

    for yv in [-1, 0, 1, 2]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv}", size=7.0, align="right")
    for xv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv:.2f}", size=6.9, align="center")

    for key, col in [("U=1.5", C_TEAL), ("U=2.0", C_NAVY), ("U=2.2", C_ORANGE), ("U=2.5", C_RED)]:
        rows = bm[key]
        pts = [(mx(r["T"]), my(math.log10(max(r["rho_dc"], 1e-4)))) for r in rows]
        pdf.polyline(pts, color=col, lw=1.45)
        for px, py in pts:
            pdf.circle(px, py, r=1.9, fill=col)

    lx, ly = x0 + pw - 68, y0 + 6
    pdf.rect(lx, ly, 64, 46, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col) in enumerate([("U=1.5D", C_TEAL), ("U=2.0D", C_NAVY), ("U=2.2D", C_ORANGE), ("U=2.5D", C_RED)]):
        yy = ly + 37 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 16, yy + 2, color=col, lw=1.3)
        pdf.text(lx + 19, yy, lab, size=6.1)

    # Panel B: log10(Gamma_qp / T) vs T showing exact Planckian crossing Gamma/T = 1 (log10 = 0)
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Planckian Dissipation Crossing (Gamma / T)",
                   "Temperature T / D", "log10(Gamma_qp / T)")

    ymin1, ymax1 = -1.6, 1.8
    mx1 = lambda t: x1 + (t / 0.30) * pw1
    my1 = lambda v: y1 + (max(min(v, ymax1), ymin1) - ymin1) / (ymax1 - ymin1) * ph1

    for yv in [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.1f}", size=6.8, align="right")
    for xv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv:.2f}", size=6.9, align="center")

    # Exact Planckian line Gamma/T = 1
    pdf.line(x1, my1(0.0), x1 + pw1, my1(0.0), color=(0.1, 0.1, 0.1), lw=1.0, dash=[4, 2])
    pdf.text(x1 + pw1 - 4, my1(0.0) + 3.5, "Planckian Gamma = k_B T", size=6.2, bold=True, align="right")

    for key, col in [("U=1.5", C_TEAL), ("U=2.0", C_NAVY), ("U=2.2", C_ORANGE), ("U=2.5", C_RED)]:
        rows = bm[key]
        pts = [(mx1(r["T"]), my1(math.log10(max(r["gamma_over_T"], 1e-4)))) for r in rows]
        pdf.polyline(pts, color=col, lw=1.45)
        for px, py in pts:
            pdf.circle(px, py, r=1.9, fill=col)

    pdf.save(OUT / "fig3_bad_metal_and_planckian.pdf")


def make_fig4(ipt):
    """Fig 4: Hole-doped Mott insulator (U=3.2D) resilient quasiparticle spectra + T-linear strange-metal resistivity."""
    pdf = VectorPDF(540, 232)
    dm = ipt["doped_mott_U3.2"]
    ws = ipt["spectra_w_grid"]

    # Panel A: Doped spectral functions at T=0.015
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) Hole-Doped Mott Spectra (U=3.2D, T=0.015)",
                   "Frequency w / D", "Spectral Density A(w)")

    mx = lambda w: x0 + ((w + 3.0) / 7.5) * pw
    my = lambda v: y0 + (max(min(v, 0.72), 0.0) / 0.72) * ph
    for yv in [0.0, 0.2, 0.4, 0.6]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [-2, 0, 2, 4]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.1, align="center")
    pdf.line(mx(0.0), y0, mx(0.0), y0 + ph, color=C_GRAY, lw=0.7, dash=[3, 2])

    for key, col in [("delta=0.05", C_RED), ("delta=0.10", C_ORANGE), ("delta=0.15", C_NAVY), ("delta=0.20", C_TEAL)]:
        pts = [(mx(w), my(a)) for w, a in zip(ws, dm["spectra_T0.015"][key]) if -3.0 <= w <= 4.5]
        pdf.polyline(pts, color=col, lw=1.35)

    lx, ly = x0 + pw - 74, y0 + ph - 50
    pdf.rect(lx, ly, 70, 46, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col) in enumerate([
        ("delta = 0.05", C_RED),
        ("delta = 0.10", C_ORANGE),
        ("delta = 0.15", C_NAVY),
        ("delta = 0.20", C_TEAL),
    ]):
        yy = ly + 37 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 16, yy + 2, color=col, lw=1.3)
        pdf.text(lx + 19, yy, lab, size=6.0)

    # Panel B: Doped strange-metal T-linear resistivity rho_DC(delta, T)
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Doped Strange-Metal T-Linear Resistivity",
                   "Temperature T / D", "DC Resistivity rho_DC(delta, T)")

    curves = dm["curves"]
    lin = dm["linearity_summary"]
    ymax_r = max(r["rho_dc"] for r in curves["delta=0.05"]) * 1.12
    mx1 = lambda t: x1 + (t / 0.27) * pw1
    my1 = lambda v: y1 + (max(min(v, ymax_r), 0.0) / ymax_r) * ph1

    step_y = max(round(ymax_r / 4.0, 0), 1.0)
    for k in range(5):
        yv = k * step_y
        if yv <= ymax_r:
            yy = my1(yv)
            pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
            pdf.text(x1 - 4, yy - 2.5, f"{yv:.0f}", size=6.9, align="right")
    for xv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv:.2f}", size=6.9, align="center")

    for key, col in [("delta=0.05", C_RED), ("delta=0.10", C_ORANGE), ("delta=0.15", C_NAVY), ("delta=0.20", C_TEAL)]:
        rows = curves[key]
        pts = [(mx1(r["T"]), my1(r["rho_dc"])) for r in rows]
        pdf.polyline(pts, color=col, lw=1.45)
        for px, py in pts:
            pdf.circle(px, py, r=2.0, fill=col)

    lx2, ly2 = x1 + 6, y1 + ph1 - 50
    pdf.rect(lx2, ly2, 108, 46, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (key, col) in enumerate([("delta=0.05", C_RED), ("delta=0.10", C_ORANGE), ("delta=0.15", C_NAVY), ("delta=0.20", C_TEAL)]):
        yy = ly2 + 37 - idx * 10.5
        r2 = lin[key]["T_linear_R2"]
        pdf.line(lx2 + 4, yy + 2, lx2 + 16, yy + 2, color=col, lw=1.3)
        pdf.text(lx2 + 19, yy, f"{key} (R^2={r2:.3f})", size=5.9)

    pdf.save(OUT / "fig4_doped_mott_strange_metal.pdf")


def make_fig5(c2d):
    """Fig 5: (a) 2D 2x2 Plaquette ED-CDMFT Z_AN vs Phi_1^2 & 2D Cluster-Co-Arising Phi_1^2*Phi_clus;
              (b) Plaquette deficit 1-P_{2x2}, mutual info I_2(0:1), AF -<S0.S1>, and d-wave vs s* pairing."""
    pdf = VectorPDF(540, 232)
    sq_rows = c2d["square_2d_single_site"]["rows"]
    cd_rows = c2d["cdmft_2x2_plaquette"]["rows"]

    # Panel A: Z_AN(U/t) vs single-site Phi_1^2 vs 2D Cluster-Co-Arising Phi_1^2 * Phi_clus
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) 2D 2x2 CDMFT Z_AN & Cluster-Co-Arising Law",
                   "Interaction U / t  (D = 4t)", "Quasiparticle Weight Z")

    mx = lambda ut: x0 + (min(ut, 12.0) / 12.0) * pw
    my = lambda v: y0 + (max(min(v, 1.05), 0.0) / 1.05) * ph
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [0, 2, 4, 6, 8, 10, 12]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.0, align="center")

    # Shade 2D CDMFT Mott crossover window U/t in [6.0, 7.0]
    cx1, cx2 = mx(6.0), mx(7.0)
    pdf.rect(cx1, y0, cx2 - cx1, ph, fill=(1.0, 0.95, 0.94), stroke=None)
    pdf.text(0.5 * (cx1 + cx2), y0 + ph - 11, "Uc", size=6.2, bold=True, color=C_RED, align="center")

    # 2D square single-site ED-DMFT Z_2D (clipped to U/t <= 12)
    pts_sq = [(mx(r["U_over_t"]), my(r["Z_2D"])) for r in sq_rows if r["U_over_t"] <= 12.01]
    pdf.polyline(pts_sq, color=C_GRAY, lw=1.15, dash=[3, 2])
    # Single-site Phi_1^2 on CDMFT data (shows 2.3-5.3x breakdown at 6.5-8t!)
    pts_p1sq = [(mx(r["U_over_t"]), my(r["phi_1_sq"])) for r in cd_rows]
    pdf.polyline(pts_p1sq, color=C_ORANGE, lw=1.35, dash=[2, 2])
    # Zero-parameter 2D Cluster-Co-Arising law Phi_1^2 * Phi_clus
    pts_cc = [(mx(r["U_over_t"]), my(r["phi_cluster_coarising"])) for r in cd_rows]
    pdf.polyline(pts_cc, color=C_TEAL, lw=1.55)
    # Exact 2x2 CDMFT antinodal Z_AN
    pts_zan = [(mx(r["U_over_t"]), my(r["Z_AN"])) for r in cd_rows]
    pdf.polyline(pts_zan, color=C_NAVY, lw=1.5)
    for px, py in pts_zan:
        pdf.circle(px, py, r=2.0, fill=C_NAVY)

    lx, ly = x0 + pw - 118, y0 + ph - 52
    pdf.rect(lx, ly, 114, 48, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("2x2 CDMFT Z_AN (exact)", C_NAVY, None),
        ("2D Phi_1^2 * Phi_clus", C_TEAL, None),
        ("Single-site Phi_1^2", C_ORANGE, [2, 2]),
        ("2D Single-Site Z_2D", C_GRAY, [3, 2]),
    ]):
        yy = ly + 39 - idx * 10.5
        pdf.line(lx + 4, yy + 2, lx + 17, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 20, yy, lab, size=5.9)

    # Panel B: Plaquette entanglement 1-P_{2x2}, Mutual Info I_2(0:1), d-wave P_d vs s*-wave P_s*, AF -<S0.S1>
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Plaquette Purity, Mutual Info & d-Wave Pairing",
                   "Interaction U / t  (D = 4t)", "Correlation / Entanglement Metric")

    mx1 = lambda ut: x1 + (min(ut, 12.0) / 12.0) * pw1
    my1 = lambda v: y1 + (max(min(v, 1.05), 0.0) / 1.05) * ph1
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [0, 2, 4, 6, 8, 10, 12]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv}", size=7.0, align="center")

    pdf.rect(mx1(6.0), y1, mx1(7.0) - mx1(6.0), ph1, fill=(1.0, 0.95, 0.94), stroke=None)

    # 1 - P_{2x2} (plaquette bath entanglement deficit)
    pts_pc = [(mx1(r["U_over_t"]), my1(r["one_minus_P_cluster"])) for r in cd_rows]
    pdf.polyline(pts_pc, color=C_NAVY, lw=1.45)
    for px, py in pts_pc:
        pdf.circle(px, py, r=1.8, fill=C_NAVY)
    # I_2(0:1) nearest-neighbor mutual information
    pts_i2 = [(mx1(r["U_over_t"]), my1(r["I2_01"])) for r in cd_rows]
    pdf.polyline(pts_i2, color=C_PURPLE, lw=1.45)
    for px, py in pts_i2:
        pdf.circle(px, py, r=1.8, fill=C_PURPLE)
    # d_{x^2-y^2}-wave singlet weight P_d
    pts_pd = [(mx1(r["U_over_t"]), my1(r["pair_d_weight"])) for r in cd_rows]
    pdf.polyline(pts_pd, color=C_RED, lw=1.45)
    for px, py in pts_pd:
        pdf.circle(px, py, r=1.8, fill=C_RED)
    # Extended s*-wave singlet weight P_{s*}
    pts_ps = [(mx1(r["U_over_t"]), my1(r["pair_s_weight"])) for r in cd_rows]
    pdf.polyline(pts_ps, color=C_GRAY, lw=1.15, dash=[3, 2])
    # Nearest-neighbor AF correlation -<S_0 . S_1>
    pts_af = [(mx1(r["U_over_t"]), my1(-r["S0_dot_S1"])) for r in cd_rows]
    pdf.polyline(pts_af, color=C_TEAL, lw=1.35)

    lx2, ly2 = x1 + 5, y1 + 5
    pdf.rect(lx2, ly2, 102, 57, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("1 - P_{2x2} (bath)", C_NAVY, None),
        ("Mutual info I_2(0:1)", C_PURPLE, None),
        ("d-wave singlet P_d", C_RED, None),
        ("s*-wave singlet P_s*", C_GRAY, [3, 2]),
        ("AF -<S_0 . S_1>", C_TEAL, None),
    ]):
        yy = ly2 + 49 - idx * 10.5
        pdf.line(lx2 + 4, yy + 2, lx2 + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx2 + 19, yy, lab, size=5.8)

    pdf.save(OUT / "fig5_2d_cdmft_cluster_purity.pdf")


def make_fig6(c2d, c12d):
    """Fig 6: (a) 12-Site (Nb=8) vs 8-Site (Nb=4) Bath-Convergence Stress Test;
              (b) Frustrated Doped Cuprate (U/t=8, t'=-0.25t) Nodal/Antinodal Split & High-Doping Upper Bound."""
    pdf = VectorPDF(540, 232)
    r8 = c2d["cdmft_2x2_plaquette"]["rows"]
    r12 = c12d["cdmft_12site_Nb8"]["rows"]
    rdop = c12d["frustrated_and_doped"]["frustrated_hole_doped_U8t"]

    # Panel A: 12-site (Nb=8) Symmetry-Resolved Charge vs Configurational Rescue
    x0, y0, pw, ph = 46, 36, 212, 168
    draw_panel_box(pdf, x0, y0, pw, ph, "(a) 12-Site (Nb=8) Symmetry-Resolved Rescue",
                   "Interaction U / t  (D = 4t)", "Z_AN & Symmetry-Resolved Purity")

    mx = lambda ut: x0 + (min(ut, 10.0) / 10.0) * pw
    my = lambda v: y0 + (max(min(v, 1.05), 0.0) / 1.05) * ph
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        yy = my(yv)
        pdf.line(x0, yy, x0 + pw, yy, color=C_GRID, lw=0.5)
        pdf.text(x0 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [0, 2, 4, 6, 8, 10]:
        xx = mx(xv)
        pdf.line(xx, y0, xx, y0 + ph, color=C_GRID, lw=0.5)
        pdf.text(xx, y0 - 11, f"{xv}", size=7.0, align="center")

    # Shade 12-site Mott transition U/t in [5.0, 5.8]
    pdf.rect(mx(5.0), y0, mx(5.8) - mx(5.0), ph, fill=(1.0, 0.95, 0.94), stroke=None)
    pdf.text(mx(5.4), y0 + ph - 11, "Uc~5.5t", size=5.8, bold=True, color=C_RED, align="center")

    # Virtual charge-transfer deficit 1 - P_chg (lingers across Mott gap!)
    pts_pchg = [(mx(r["U_over_t"]), my(r["one_minus_P_chg"])) for r in r12]
    pdf.polyline(pts_pchg, color=C_PURPLE, lw=1.2, dash=[3, 2])
    # Fixed-(Nc=4) configurational deficit 1 - P_conf(Nc=4) (collapses via RVB singlet!)
    pts_pconf = [(mx(r["U_over_t"]), my(r["one_minus_P_conf_Nc4"])) for r in r12]
    pdf.polyline(pts_pconf, color=C_GRAY, lw=1.2, dash=[2, 2])
    # Total purity bound Phi1^2 * Phi_tot (inflated by virtual charge!)
    pts_b12 = [(mx(r["U_over_t"]), my(r["phi_cluster_coarising"])) for r in r12]
    pdf.polyline(pts_b12, color=C_ORANGE, lw=1.35, dash=[2, 2])
    # Rescued symmetry-resolved configurational scaling Phi1^2 * S2_conf/S2_0
    pts_s2c = [(mx(r["U_over_t"]), my(r["phi1_sq_phi_S2conf"])) for r in r12]
    pdf.polyline(pts_s2c, color=C_TEAL, lw=1.55)
    # 12-site exact Z_AN
    pts_z12 = [(mx(r["U_over_t"]), my(r["Z_AN"])) for r in r12]
    pdf.polyline(pts_z12, color=C_NAVY, lw=1.55)
    for px, py in pts_z12:
        pdf.circle(px, py, r=1.9, fill=C_NAVY)

    lx, ly = x0 + pw - 114, y0 + ph - 60
    pdf.rect(lx, ly, 110, 56, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("12-site Z_AN (exact)", C_NAVY, None),
        ("Phi1^2 * S2_conf/S2_0", C_TEAL, None),
        ("Total Phi1^2*Phi_tot", C_ORANGE, [2, 2]),
        ("Charge 1 - P_chg", C_PURPLE, [3, 2]),
        ("Config 1 - P_conf(4)", C_GRAY, [2, 2]),
    ]):
        yy = ly + 48 - idx * 10.2
        pdf.line(lx + 4, yy + 2, lx + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx + 19, yy, lab, size=5.7)

    # Panel B: Frustrated hole-doped cuprate (U/t=8, t'=-0.25t) vs doping delta
    x1, y1, pw1, ph1 = 308, 36, 214, 168
    draw_panel_box(pdf, x1, y1, pw1, ph1, "(b) Frustrated Doped Cuprate (U=8t, t'=-0.25t)",
                   "Hole Doping delta = 1 - n", "Z_K and Static Bound vs. delta")

    mx1 = lambda d: x1 + (min(max(d, 0.0), 0.32) / 0.32) * pw1
    my1 = lambda v: y1 + (max(min(v, 0.55), 0.0) / 0.55) * ph1
    for yv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        yy = my1(yv)
        pdf.line(x1, yy, x1 + pw1, yy, color=C_GRID, lw=0.5)
        pdf.text(x1 - 4, yy - 2.5, f"{yv:.1f}", size=7.0, align="right")
    for xv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        xx = mx1(xv)
        pdf.line(xx, y1, xx, y1 + ph1, color=C_GRID, lw=0.5)
        pdf.text(xx, y1 - 11, f"{xv:.2f}", size=6.7, align="center")

    # Shade first-order Mott-to-metal jump delta in [0.01, 0.078]
    pdf.rect(mx1(0.01), y1, mx1(0.078) - mx1(0.01), ph1, fill=(0.94, 0.96, 1.0), stroke=None)
    pdf.text(mx1(0.044), y1 + ph1 - 11, "1st-ord", size=5.6, color=C_NAVY, align="center")

    # Plot metallic doped branch (delta > 0.05) plus anchor Mott point (mu=0.95)
    pts_rows = [rdop[0]] + [r for r in rdop if r["delta"] > 0.05]
    for key, col, dash in [
        ("Z_AN", C_NAVY, None),
        ("Z_nodal_per", C_TEAL, None),
        ("Z_K0", C_PURPLE, [3, 2]),
        ("gt_sq_phi_clus", C_ORANGE, [2, 2]),
    ]:
        pts = [(mx1(r["delta"]), my1(r[key])) for r in pts_rows]
        pdf.polyline(pts, color=col, lw=1.45, dash=dash)
        for px, py in pts:
            pdf.circle(px, py, r=2.0, fill=col)

    lx2, ly2 = x1 + pw1 - 108, y1 + 5
    pdf.rect(lx2, ly2, 104, 48, fill=(1, 1, 1), stroke=(0.75, 0.75, 0.75), lw=0.4)
    for idx, (lab, col, dash) in enumerate([
        ("Antinodal Z_(pi,0)", C_NAVY, None),
        ("Nodal Z_(pi/2,pi/2)", C_TEAL, None),
        ("Bonding Z_(0,0)", C_PURPLE, [3, 2]),
        ("Static g_t^2 * Phi_c", C_ORANGE, [2, 2]),
    ]):
        yy = ly2 + 39 - idx * 10.5
        pdf.line(lx2 + 4, yy + 2, lx2 + 16, yy + 2, color=col, lw=1.3, dash=dash)
        pdf.text(lx2 + 19, yy, lab, size=5.8)

    pdf.save(OUT / "fig6_12site_and_doped_stress_test.pdf")


def main():
    ed = json.loads((RES / "ed_dmft_audit.json").read_text())
    sd = json.loads((RES / "self_dual_pade_audit.json").read_text())
    ipt = json.loads((RES / "keldysh_ipt_audit.json").read_text())
    c2d = json.loads((RES / "cdmft_2d_audit.json").read_text())
    c12d = json.loads((RES / "cdmft_12site_and_doped_audit.json").read_text())

    make_fig1(ed, sd)
    make_fig2(ipt, ed)
    make_fig3(ipt)
    make_fig4(ipt)
    make_fig5(c2d)
    make_fig6(c2d, c12d)
    for fn in [
        "fig1_mott_coexistence_and_purity.pdf",
        "fig2_keldysh_spectra_and_widom.pdf",
        "fig3_bad_metal_and_planckian.pdf",
        "fig4_doped_mott_strange_metal.pdf",
        "fig5_2d_cdmft_cluster_purity.pdf",
        "fig6_12site_and_doped_stress_test.pdf",
    ]:
        p = OUT / fn
        print(f"Generated {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
