"""
plot_gamma_pole_placement.py

Pole placement of the insulin feedback (IFB) gain gamma for faster-acting
insulin aspart.

Closed-loop plasma insulin response to the PID output (Loutseiko et al. 2011,
Appendix Eq. A9), with insulin normalised to clearance:

    Ip(s)/PID(s) = (1+gamma)*a1*a2 / (s^2 + (a1+a2)*s + (1+gamma)*a1*a2)

Critical gain (Eq. A12), above which the poles become complex:

    gamma_CR = (a1+a2)^2 / (4*a1*a2) - 1

Rate constants: 1/alpha1 = 30.0 min, 1/alpha2 = 91.5 min, fitted to the
faster-aspart profile of Heise et al. (2015) (see plot_alpha_validation.py).
Chosen gain: gamma = 0.35 (~gamma_CR). gamma = 0.5 (Loutseiko's reference
value) is shown for comparison.

Panels
  A  closed-loop poles as gamma increases (root locus)
  B  predicted plasma insulin after a unit step in PID output
  C  insulin delivery ID = (1+gamma)*PID - gamma*Ip  (Loutseiko Eq. 2)

Usage
    python plot_gamma_pole_placement.py [--out-dir DIR]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INV_ALPHA = (30.0, 91.5)            # 1/alpha1, 1/alpha2 [min], faster aspart (this work)
GAMMAS = (0.0, 0.35, 0.5)           # no IFB, chosen, Loutseiko's reference value
LABELS = {0.0: "γ = 0 (no IFB)", 0.35: "γ = 0.35 (chosen, ≈ γ_CR)",
          0.5: "γ = 0.5 (Loutseiko's value)"}

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COLORS = {0.0: "#2a78d6", 0.35: "#1baf7a", 0.5: "#eb6834"}
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:                    # running inside Jupyter / interactive console
    SCRIPT_DIR = Path.cwd()


def poles(gamma, a1, a2):
    """Roots of s^2 + (a1+a2)s + (1+gamma)a1a2 (denominator of Eq. A9)."""
    return np.roots([1.0, a1 + a2, (1.0 + gamma) * a1 * a2])


def damping(gamma, a1, a2):
    return (a1 + a2) / (2.0 * np.sqrt((1.0 + gamma) * a1 * a2))


def step_response(gamma, a1, a2, t_end=400.0, dt=0.02):
    """Unit step in PID output through Loutseiko Eq. 2 and the two-compartment
    model (Eqs. A1-A2, normalised). Returns t, plasma insulin, delivery."""
    t = np.arange(0.0, t_end + dt, dt)
    isc = ip = 0.0
    Ip = np.empty_like(t)
    ID = np.empty_like(t)
    for k in range(len(t)):
        u = (1.0 + gamma) * 1.0 - gamma * ip
        Ip[k], ID[k] = ip, u
        isc += dt * a1 * (u - isc)       # forward Euler, dt << 1/alpha
        ip += dt * a2 * (isc - ip)
    return t, Ip, ID


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR,
                        help=f"directory for plots (default: {SCRIPT_DIR})")
    args, _ = parser.parse_known_args(argv)   # ignore extra Jupyter/IDE arguments
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    a1, a2 = 1.0 / INV_ALPHA[0], 1.0 / INV_ALPHA[1]
    g_cr = (a1 + a2) ** 2 / (4.0 * a1 * a2) - 1.0
    re_lim = -(a1 + a2) / 2.0

    # ---- numbers for the text --------------------------------------------
    print(f"1/alpha1 = {INV_ALPHA[0]} min, 1/alpha2 = {INV_ALPHA[1]} min")
    print(f"gamma_CR (Eq. A12) = {g_cr:.3f}")
    stats = {}
    for g in GAMMAS:
        t, Ip, ID = step_response(g, a1, a2)
        t_half = t[np.argmax(Ip >= 0.5)]
        overshoot = 100.0 * max(Ip.max() - 1.0, 0.0)
        z = damping(g, a1, a2)
        stats[g] = (t, Ip, ID, t_half, overshoot)
        p = poles(g, a1, a2)
        print(f"gamma = {g:4.2f}: zeta = {z:.3f}, T1/2 = {t_half:.0f} min, "
              f"overshoot = {overshoot:.2f} %, peak delivery = {ID.max():.2f} x PID, "
              f"poles = {np.round(p * 1e3, 2)} 1e-3/min")

    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7})
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.3))
    k = 1e3                                  # pole axes in 1e-3 1/min

    # ---- A: root locus ---------------------------------------------------
    A = ax[0]
    for gs in (np.linspace(0, g_cr, 200), np.linspace(g_cr, 1.0, 300)):
        R = np.array([np.sort_complex(poles(g, a1, a2)) for g in gs])
        for j in range(2):
            A.plot(R[:, j].real * k, R[:, j].imag * k, color=INK2, lw=1.5, zorder=1)
    A.axvline(re_lim * k, color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=0)
    A.scatter(re_lim * k, 0, s=55, marker="D", color=INK, edgecolor=SURFACE,
              linewidth=1.5, zorder=4)
    A.annotate(f"γ_CR = {g_cr:.3f}\n(double pole, Eq. A12)", (re_lim * k, 0),
               (re_lim * k + 2.5, 5.5), fontsize=8.5, color=INK,
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    for g in GAMMAS:
        for p in poles(g, a1, a2):
            A.scatter(p.real * k, p.imag * k, s=60, color=COLORS[g], edgecolor=SURFACE,
                      linewidth=1.8, zorder=3)
    A.annotate(f"−α₁ (1/{INV_ALPHA[0]:.0f})", (-a1 * k, 0), (-a1 * k - 2.5, -3.5),
               fontsize=8.5, color=INK2)
    A.annotate(f"−α₂ (1/{INV_ALPHA[1]:.1f})", (-a2 * k, 0), (-a2 * k - 3.0, -3.5),
               fontsize=8.5, color=INK2)
    A.text(re_lim * k + 0.5, -14.5,
           f"Re = −(α₁+α₂)/2\n(τ ≈ {-1 / re_lim:.0f} min)", fontsize=8.5, color=INK2)
    A.set_xlim(-38, -6)
    A.set_ylim(-16, 16)
    A.set_xlabel("Real part  [10⁻³ min⁻¹]")
    A.set_ylabel("Imaginary part  [10⁻³ min⁻¹]")
    A.set_title("A   Closed-loop poles as γ increases", loc="left", fontweight="bold",
                color=INK)

    # ---- B: plasma insulin -----------------------------------------------
    B = ax[1]
    for g in GAMMAS:
        t, Ip, ID, t_half, ov = stats[g]
        B.plot(t, Ip, color=COLORS[g], lw=2.0,
               label=f"{LABELS[g]}: T½ ≈ {t_half:.0f} min")
        B.scatter(t_half, 0.5, s=30, color=COLORS[g], edgecolor=SURFACE, linewidth=1.2,
                  zorder=3)
    B.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    B.axhline(0.5, color=INK2, lw=0.6, ls=(0, (1, 3)))
    B.set_xlim(0, 400)
    B.set_ylim(0, 1.12)
    B.set_xlabel("Time after step in PID(n)  [min]")
    B.set_ylabel("Predicted plasma insulin  Î_P / ΔPID")
    B.set_title("B   Plasma insulin response", loc="left", fontweight="bold", color=INK)
    B.legend(frameon=False, loc="lower right", fontsize=8.5)

    # ---- C: insulin delivery ---------------------------------------------
    C = ax[2]
    for g in GAMMAS:
        t, Ip, ID, t_half, ov = stats[g]
        C.plot(t, ID, color=COLORS[g], lw=2.0,
               label=f"{LABELS[g]}: peak {ID.max():.2f} × PID")
    C.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 3)))
    C.text(395, 1.02, "PID request", ha="right", fontsize=8.5, color=INK2)
    C.set_xlim(0, 400)
    C.set_ylim(0.9, 1.6)
    C.set_xlabel("Time after step in PID(n)  [min]")
    C.set_ylabel("Insulin delivery  ID / ΔPID")
    C.set_title("C   Insulin delivery", loc="left", fontweight="bold", color=INK)
    C.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.text(0.01, 0.01,
             f"Model: Loutseiko et al. (2011), Eqs. 2, A9, A12, with 1/α₁ = {INV_ALPHA[0]} min "
             f"and 1/α₂ = {INV_ALPHA[1]} min (faster aspart, fitted to Heise et al. 2015). ",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"gamma_pole_placement.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.out_dir / 'gamma_pole_placement.png'} and "
          f"{args.out_dir / 'gamma_pole_placement.pdf'}")


if __name__ == "__main__":
    main()