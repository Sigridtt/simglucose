"""
plot_insulin_pk.py

Left:  normalised plasma insulin response to a 1 U bolus for all 30
       simglucose virtual patients, coloured by group.
Right: median (and interquartile range) of the 30 simglucose responses,
       compared with the mean free insulin aspart profiles of faster-acting
       insulin aspart and insulin aspart from Heise et al. (2015), Fig. 1A
       (digitised; approximate). Parts of the Heise curves below the
       assay's lower limit of quantification (20 pmol/L) are dashed.

All curves are normalised to their own peak, since simglucose gives the
increment for 1 U while Heise et al. used 0.2 U/kg.

Usage
    python plot_insulin_pk.py
    python plot_insulin_pk.py --params vpatient_params.csv --out insulin_pk_comparison

Needs insulin_pk.py in the same folder, and the two digitised
files heise2015_fig1a_faster_aspart.csv and heise2015_fig1a_aspart.csv.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import insulin_pk as pk

LLOQ = 20.0          # pmol/L, Heise et al. 2015, Assessments: Pharmacokinetics
T_END = 420          # min, length of Heise Fig. 1A

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GROUP_COLOR = {"adult": "#2a78d6", "adolescent": "#eb6834", "child": "#1baf7a"}
GROUP_LABEL = {"adult": "Adults", "adolescent": "Adolescents", "child": "Children"}
MEDIAN_COLOR = INK
FIASP_COLOR = "#6250d6"
ASPART_COLOR = "#e34948"


def load_heise(path):
    d = np.loadtxt(path, delimiter=",", comments="#", skiprows=2)
    return d[:, 0], d[:, 1]


def plot_with_lloq(ax, t, c, color, label):
    """Solid where c >= LLOQ, dashed where below; normalised to the peak."""
    y = c / c.max()
    below = c < LLOQ
    ax.plot(t, np.where(below, np.nan, y), color=color, lw=2.2, label=label)
    # dashed segments below LLOQ, joined to the solid part
    yb = np.where(below | np.roll(below, 1) | np.roll(below, -1), y, np.nan)
    ax.plot(t, yb, color=color, lw=1.4, ls=(0, (3, 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=Path, default=None,
                    help="vpatient_params.csv (default: from installed simglucose)")
    ap.add_argument("--heise-fiasp", type=Path, default=Path("heise2015_fig1a_faster_aspart.csv"))
    ap.add_argument("--heise-aspart", type=Path, default=Path("heise2015_fig1a_aspart.csv"))
    ap.add_argument("--out", default="insulin_pk_comparison", help="output name without extension")
    args = ap.parse_args()

    patients = pk.load_patients(args.params or pk.default_params_path())

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7})
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)

    # ---- left: all virtual patients --------------------------------------
    Y = []
    for group in ("adult", "adolescent", "child"):
        first = True
        for p in patients:
            if not p["Name"].startswith(group):
                continue
            t, I = pk.bolus_response(p, t_end=T_END)
            y = I / I.max()
            Y.append(y)
            axL.plot(t, y, color=GROUP_COLOR[group], lw=1.1, alpha=0.85,
                     label=f"{GROUP_LABEL[group]} (n = 10)" if first else None)
            first = False
    Y = np.array(Y)
    axL.set_title("A   simglucose virtual patients, 1 U bolus", loc="left",
                  fontweight="bold", color=INK)
    axL.set_xlabel("Time after bolus [min]")
    axL.set_ylabel("Plasma insulin (normalised to peak)")
    axL.legend(frameon=False, loc="upper right")

    # ---- right: median vs Heise et al. 2015 ------------------------------
    med = np.median(Y, axis=0)
    q25, q75 = np.percentile(Y, [25, 75], axis=0)
    axR.fill_between(t, q25, q75, color=INK2, alpha=0.15, lw=0,
                     label="simglucose interquartile range")
    tf, cf = load_heise(args.heise_fiasp)
    ta, ca = load_heise(args.heise_aspart)
    peak = lambda tt, yy: tt[int(np.argmax(yy))]

    axR.plot(t, med, color=MEDIAN_COLOR, lw=2.4,
             label=f"simglucose median (n = {len(Y)}), peak {peak(t, med):.0f} min")
    plot_with_lloq(axR, tf, cf, FIASP_COLOR,
                   f"Faster aspart, Heise et al. (2015), peak {peak(tf, cf):.0f} min")
    plot_with_lloq(axR, ta, ca, ASPART_COLOR,
                   f"Insulin aspart, Heise et al. (2015), peak {peak(ta, ca):.0f} min")

    axR.set_title("B   Median of simglucose vs. measured aspart profiles", loc="left",
                  fontweight="bold", color=INK)
    axR.set_xlabel("Time after bolus / injection [min]")
    axR.legend(frameon=False, loc="upper right", fontsize=9)

    for ax in (axL, axR):
        ax.set_xlim(0, T_END)
        ax.set_xticks(range(0, T_END + 1, 60))
        ax.set_ylim(0, 1.12)

    fig.text(0.01, 0.01,
             "Heise et al. (2015), Fig. 1A: mean free insulin aspart, 52 adults with T1D, 0.2 U/kg; "
             "digitised (approximate). Dashed: below LLOQ (20 pmol/L). Peak = time of maximum of each curve. "
             "simglucose v0.2.11 patient parameters, own simulation.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, facecolor="white")
    print(f"Saved {args.out}.png and {args.out}.pdf")


if __name__ == "__main__":
    main()