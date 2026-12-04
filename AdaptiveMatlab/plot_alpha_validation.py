"""
plot_alpha_validation.py

Validation of the pharmacokinetic (PK) rate constants alpha1, alpha2 used in
the insulin feedback (IFB).

Model (Loutseiko et al. 2011, Appendix Eqs. A1-A2 and A4): two first-order
compartments in series with rate constants alpha1, alpha2 [1/min], NO dead
time. Bolus response:
    C(t) = A * a1*a2/(a1 - a2) * (exp(-a2*t) - exp(-a1*t))
Loutseiko et al. report the reciprocals 1/alpha1 = 50 min, 1/alpha2 = 70 min
(p. 1349); values are given the same way here.

For comparison only, panel A also shows the same model with a dead time td
(C evaluated at t - td). The dead time is NOT part of Loutseiko's model and
is not used in the IFB implementation. td is estimated by fitting alpha1,
alpha2 and td freely; the dashed curve then uses Loutseiko's alpha1, alpha2
with td held at that value (only the amplitude fitted).

Data: mean free insulin aspart profiles digitised from Heise et al. (2015),
Fig. 1A (approximate). Baseline fixed at 0 (aspart-specific assay, T1D).
Only points >= CUTOFF pmol/L are used in the fits (start and tail
excluded), since the assay's lower limit of quantification (LLOQ) is
20 pmol/L and the mean curves level off at about 14 pmol/L.

Panel A (insulin aspart): Loutseiko's model as published, 1/alpha = 50/70 min
        (only the amplitude A fitted), and the same alpha with the fitted dead time.
Panel B (faster aspart):  Loutseiko's model with alpha1, alpha2 fitted (this
        work), compared with 1/alpha = 50/70 min (only A fitted).
Bottom: residuals of the solid model curves.

Usage
    python plot_alpha_validation.py
Needs heise2015_fig1a_aspart.csv and heise2015_fig1a_faster_aspart.csv.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

CUTOFF = 25.0        # pmol/L, lowest concentration used in the fits
LLOQ = 20.0          # pmol/L, Heise et al. 2015
T_END = 420
LOUTSEIKO = (50.0, 70.0)   # 1/alpha1, 1/alpha2 [min], Loutseiko et al. 2011, p. 1349

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DATA_COLOR = "#52514e"
MAIN_COLOR = "#2a78d6"       # Loutseiko's model (solid)
ALT_COLOR = "#eb6834"        # comparison (dashed)
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:                      # running inside Jupyter / interactive console
    SCRIPT_DIR = Path.cwd()


def load(path):
    d = np.loadtxt(path, delimiter=",", comments="#", skiprows=2)
    return d[:, 0], d[:, 1]


def model(t, A, inv_a1, inv_a2, td=0.0):
    """Two-compartment bolus response (Loutseiko Eq. A4).
    inv_a1, inv_a2 = 1/alpha1, 1/alpha2 [min]; td = 0 is Loutseiko's model."""
    s = np.maximum(t - td, 0.0)
    a1, a2 = 1.0 / inv_a1, 1.0 / inv_a2
    if abs(a1 - a2) < 1e-9:
        a2 = a1 * 1.0001
    return A * a1 * a2 / (a1 - a2) * (np.exp(-a2 * s) - np.exp(-a1 * s))


def fit(t, c, inv_alpha=None, fit_td=False, td_fixed=0.0):
    """Least-squares fit on points >= CUTOFF.

    inv_alpha=None : alpha1, alpha2 fitted freely; otherwise fixed to
                     inv_alpha = (1/alpha1, 1/alpha2) [min].
    fit_td=True    : dead time fitted; otherwise held at td_fixed
                     (td_fixed = 0 gives Loutseiko's model).
    The fit is parametrised in 1/alpha [min] for numerical conditioning.
    """
    m = c >= CUTOFF
    T, C = t[m], c[m]

    def unpack(q):
        A = q[0]
        i1, i2 = (q[1], q[2]) if inv_alpha is None else inv_alpha
        td = q[-1] if fit_td else td_fixed
        return A, i1, i2, td

    x0 = [4e4] + ([35.0, 80.0] if inv_alpha is None else []) + ([3.0] if fit_td else [])
    lo = [0] + ([1, 1] if inv_alpha is None else []) + ([0] if fit_td else [])
    hi = [1e7] + ([400, 400] if inv_alpha is None else []) + ([30] if fit_td else [])
    r = least_squares(lambda q: model(T, *unpack(q)) - C, x0, bounds=(lo, hi))
    A, i1, i2, td = unpack(r.x)
    i1, i2 = sorted((i1, i2))                    # alpha1 = faster rate (smaller 1/alpha)
    return dict(A=A, inv_a1=i1, inv_a2=i2, a1=1 / i1, a2=1 / i2, td=td,
                rmse=np.sqrt(np.mean(r.fun ** 2)))


def fmt_inv(r):
    return f"1/α₁, 1/α₂ = {r['inv_a1']:.1f} / {r['inv_a2']:.1f} min"


def draw_data(ax, t, c):
    used = c >= CUTOFF
    ax.plot(t[used], c[used], color=DATA_COLOR, lw=0, marker="o", ms=2.2,
            label="Heise et al. (2015), mean (digitised)")
    ax.plot(t[~used], c[~used], color="#b4b3ad", lw=0, marker="o", ms=2.2,
            label=f"not used in fit (< {CUTOFF:.0f} pmol/L)")
    ax.axhline(LLOQ, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(T_END - 3, LLOQ + 4, "LLOQ 20 pmol/L", ha="right", fontsize=8, color=INK2)


def find_data_dir(preferred):
    """Directory holding both CSVs: --data-dir if given, else the script's
    folder, else the current working directory."""
    names = ("heise2015_fig1a_aspart.csv", "heise2015_fig1a_faster_aspart.csv")
    for d in ([preferred] if preferred else [SCRIPT_DIR, Path.cwd()]):
        if all((d / n).is_file() for n in names):
            return d
    looked = preferred if preferred else f"{SCRIPT_DIR} and {Path.cwd()}"
    raise FileNotFoundError(f"Could not find {names[0]} and {names[1]} in {looked}. "
                            "Put them next to the script or pass --data-dir.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR,
                        help=f"directory for plots (default: {SCRIPT_DIR})")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="directory containing the input CSVs "
                             "(default: script folder, then current folder)")
    # parse_known_args: ignore extra arguments added by Jupyter/IDEs (e.g. -f kernel.json)
    args, _ = parser.parse_known_args(argv)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = find_data_dir(args.data_dir)
    print(f"Reading data from {data_dir}")

    ta, ca = load(data_dir / "heise2015_fig1a_aspart.csv")
    tf, cf = load(data_dir / "heise2015_fig1a_faster_aspart.csv")

    # Loutseiko's model as published (no dead time)
    a_lout = fit(ta, ca, inv_alpha=LOUTSEIKO)          # aspart, alpha fixed
    a_free = fit(ta, ca)                                # aspart, alpha free
    f_free = fit(tf, cf)                                # faster aspart, alpha free (this work)
    f_lout = fit(tf, cf, inv_alpha=LOUTSEIKO)          # faster aspart, alpha fixed
    # comparison only: dead time (not in Loutseiko's model)
    td_est = fit(ta, ca, fit_td=True)                         # step 1: alpha and td free
    a_td = fit(ta, ca, inv_alpha=LOUTSEIKO, td_fixed=td_est["td"])  # step 2: alpha 50/70, td fixed

    print("Loutseiko's model (no dead time):")
    for name, r in [("aspart, alpha fixed", a_lout), ("aspart, alpha free", a_free),
                    ("faster aspart, alpha free", f_free),
                    ("faster aspart, alpha fixed", f_lout)]:
        print(f"  {name:27s} 1/alpha = {r['inv_a1']:5.1f}/{r['inv_a2']:5.1f} min  "
              f"alpha = {r['a1']:.4f}/{r['a2']:.4f} 1/min  RMSE = {r['rmse']:5.1f} pmol/L")
    print("Dead time (comparison only):")
    print(f"  step 1, alpha and td free: 1/alpha = {td_est['inv_a1']:.1f}/{td_est['inv_a2']:.1f} min  "
          f"alpha = {td_est['a1']:.4f}/{td_est['a2']:.4f} 1/min  td = {td_est['td']:.1f} min  "
          f"RMSE = {td_est['rmse']:.1f} pmol/L")
    print(f"  step 2, alpha fixed at Loutseiko, td = {a_td['td']:.1f} min fixed: "
          f"RMSE = {a_td['rmse']:.1f} pmol/L")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7})
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 6.6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    tt = np.linspace(0, T_END, 1000)

    # ---- A: insulin aspart -----------------------------------------------
    A = ax[0, 0]
    draw_data(A, ta, ca)
    A.plot(tt, model(tt, a_lout["A"], *LOUTSEIKO), color=MAIN_COLOR, lw=2.2,
           label=f"Loutseiko's model, {fmt_inv(a_lout)}, RMSE {a_lout['rmse']:.1f}")
    A.plot(tt, model(tt, a_td["A"], a_td["inv_a1"], a_td["inv_a2"], a_td["td"]),
           color=ALT_COLOR, lw=1.8, ls=(0, (5, 3)),
           label=f"{fmt_inv(a_td)} + dead time {a_td['td']:.1f} min\n"
                 f"(dead time added, this work), RMSE {a_td['rmse']:.1f}")
    A.set_title("A   Insulin aspart: Loutseiko's rate constants", loc="left",
                fontweight="bold", color=INK)
    A.text(0.98, 0.50,
           f"Fitted freely, α and dead time:\n{fmt_inv(td_est)}, dead time {td_est['td']:.1f} min, "
           f"RMSE {td_est['rmse']:.1f}\n"
           f"Fitted freely, α only (no dead time):\n{fmt_inv(a_free)}, RMSE {a_free['rmse']:.1f}",
           transform=A.transAxes, ha="right", fontsize=8.5, color=INK, linespacing=1.4)

    # ---- B: faster aspart ------------------------------------------------
    B = ax[0, 1]
    draw_data(B, tf, cf)
    B.plot(tt, model(tt, f_free["A"], f_free["inv_a1"], f_free["inv_a2"]), color=MAIN_COLOR,
           lw=2.2,
           label=f"Loutseiko's model, α fitted (this work):\n"
                 f"{fmt_inv(f_free)}, RMSE {f_free['rmse']:.1f}")
    B.plot(tt, model(tt, f_lout["A"], *LOUTSEIKO), color=ALT_COLOR, lw=1.8, ls=(0, (5, 3)),
           label=f"Loutseiko's model, {fmt_inv(f_lout)}, RMSE {f_lout['rmse']:.1f}")
    B.set_title("B   Faster aspart: new rate constants", loc="left", fontweight="bold",
                color=INK)

    for a in (A, B):
        a.set_ylabel("Free insulin aspart [pmol/L]")
        a.set_ylim(0, 380)
        a.legend(frameon=False, loc="upper right", fontsize=8.5)

    # ---- residuals of the solid curves -----------------------------------
    for a, (t, c, r) in zip((ax[1, 0], ax[1, 1]), [(ta, ca, a_lout), (tf, cf, f_free)]):
        m = c >= CUTOFF
        res = c[m] - model(t[m], r["A"], r["inv_a1"], r["inv_a2"])
        a.axhline(0, color=INK2, lw=0.8)
        a.plot(t[m], res, color=MAIN_COLOR, lw=0, marker="o", ms=2)
        a.set_ylim(-90, 40)
        a.set_ylabel("Residual\n[pmol/L]")
        a.set_xlabel("Time after injection [min]")
        a.set_xlim(0, T_END)
        a.set_xticks(range(0, T_END + 1, 60))

    fig.text(0.01, 0.01,
             "Data: Heise et al. (2015), Fig. 1A, mean free insulin aspart, 52 adults with T1D, "
             "0.2 U/kg, digitised (approximate).\n"
             "Model: two-compartment PK without dead time (Loutseiko et al. 2011, Eqs. A1-A2, A4); "
             "baseline 0, least squares on points ≥ 25 pmol/L. RMSE in pmol/L. "
             "Residuals: solid curves. Own analysis.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"alpha_validation.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.out_dir / 'alpha_validation.png'} and "
          f"{args.out_dir / 'alpha_validation.pdf'}")


if __name__ == "__main__":
    main()