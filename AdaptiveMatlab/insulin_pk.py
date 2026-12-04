"""
simglucose_insulin_pk.py

Plasma insulin response of every simglucose virtual patient to a 1 U
subcutaneous bolus, and fitted pharmacokinetic (PK) parameters.

The insulin subsystem of the UVA/Padova model in simglucose
(simglucose/patient/t1dpatient.py, states x[5], x[9], x[10], x[11]) is
linear and independent of glucose, so the bolus response is a property of
the patient parameters alone and does not depend on the controller, basal
rate or meals (superposition).

    dIsc1/dt = u - (ka1 + kd) * Isc1                       (x[10])
    dIsc2/dt = kd * Isc1 - ka2 * Isc2                      (x[11])
    dIp/dt   = -(m2 + m4) * Ip + m1 * Il + ka1*Isc1 + ka2*Isc2   (x[5])
    dIl/dt   = -(m1 + m30) * Il + m2 * Ip                  (x[9])
    plasma insulin concentration I = Ip / Vi  [pmol/L]

Insulin input conversion as in simglucose: U -> pmol/kg via * 6000 / BW.

For each patient the script reports
  - Tmax and Cmax of plasma insulin (increment above basal)
  - mean residence time (MRT)
  - tau1, tau2 of the two-compartment IFB model (Loutseiko et al. 2011,
    Eq. A4) fitted by least squares to the normalised response
  - tmaxI of the Hovorka insulin model (S1 -> S2 -> I, elimination ke)
    fitted by least squares to the normalised response, ke fixed

Usage
    python simglucose_insulin_pk.py                      # uses installed simglucose
    python simglucose_insulin_pk.py --params vpatient_params.csv --ke 0.138 --plot

Requires numpy, scipy (and matplotlib for --plot).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares


# ----------------------------------------------------------------------
# parameter file
# ----------------------------------------------------------------------
def default_params_path():
    """Path to vpatient_params.csv inside the installed simglucose package."""
    import importlib.util
    spec = importlib.util.find_spec("simglucose")
    if spec is None or spec.origin is None:
        raise FileNotFoundError(
            "simglucose is not installed; pass --params <path to vpatient_params.csv>")
    return Path(spec.origin).parent / "params" / "vpatient_params.csv"


def load_patients(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    patients = []
    for r in rows:
        p = {k: float(v) for k, v in r.items() if k != "Name"}
        p["Name"] = r["Name"]
        patients.append(p)
    return patients


# ----------------------------------------------------------------------
# simglucose insulin subsystem
# ----------------------------------------------------------------------
def bolus_response(p, dose_U=1.0, t_end=480, dt=1.0):
    """Increment in plasma insulin I = Ip/Vi [pmol/L] after a bolus at t = 0.

    States: [Isc1, Isc2, Ip, Il] in pmol/kg. The bolus enters Isc1 as an
    initial condition (dose_U * 6000 / BW pmol/kg), i.e. an impulse.
    """
    A = np.array([
        [-(p["ka1"] + p["kd"]), 0.0, 0.0, 0.0],
        [p["kd"], -p["ka2"], 0.0, 0.0],
        [p["ka1"], p["ka2"], -(p["m2"] + p["m4"]), p["m1"]],
        [0.0, 0.0, p["m2"], -(p["m1"] + p["m30"])],
    ])
    t = np.arange(0.0, t_end + dt, dt)
    Phi = expm(A * dt)                       # exact discretisation of the linear ODE
    x = np.array([dose_U * 6000.0 / p["BW"], 0.0, 0.0, 0.0])
    Ip = np.empty_like(t)
    for i in range(len(t)):
        Ip[i] = x[2]
        x = Phi @ x
    return t, Ip / p["Vi"]


# ----------------------------------------------------------------------
# model shapes for fitting
# ----------------------------------------------------------------------
def two_compartment(t, tau1, tau2):
    """Impulse response of alpha1*alpha2 / ((s+alpha1)(s+alpha2)), unit area."""
    a1, a2 = 1.0 / tau1, 1.0 / tau2
    if abs(a1 - a2) < 1e-9:
        return a1 * a1 * t * np.exp(-a1 * t)
    return a1 * a2 / (a1 - a2) * (np.exp(-a2 * t) - np.exp(-a1 * t))


def hovorka_insulin(t, tmaxI, ke):
    """Plasma insulin after a bolus in the Hovorka model (S1 -> S2 -> I),
    up to a constant factor. a = 1/tmaxI, b = ke - a."""
    a = 1.0 / tmaxI
    b = ke - a
    if abs(b) < 1e-9:
        return a * a * t * t / 2 * np.exp(-a * t)
    return a * a * (np.exp(-a * t) * (t / b - 1 / b ** 2) + np.exp(-ke * t) / b ** 2)


def fit_two_compartment(t, y):
    res = least_squares(lambda q: q[0] * two_compartment(t, q[1], q[2]) - y,
                        x0=[60.0, 30.0, 80.0], bounds=([0, 1, 1], [1e6, 600, 600]))
    tau1, tau2 = sorted(res.x[1:3])
    return tau1, tau2, np.sqrt(np.mean(res.fun ** 2))


def fit_tmaxI(t, y, ke):
    res = least_squares(lambda q: q[0] * hovorka_insulin(t, q[1], ke) - y,
                        x0=[60.0, 40.0], bounds=([0, 5], [1e6, 300]))
    return res.x[1], np.sqrt(np.mean(res.fun ** 2))


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", type=Path, default=None,
                    help="vpatient_params.csv (default: from installed simglucose)")
    ap.add_argument("--ke", type=float, default=0.138,
                    help="Hovorka insulin elimination rate [1/min] (default 0.138)")
    ap.add_argument("--dose", type=float, default=1.0, help="bolus size [U]")
    ap.add_argument("--out", type=Path, default=Path("simglucose_insulin_pk.csv"))
    ap.add_argument("--plot", action="store_true", help="plot normalised responses")
    args = ap.parse_args()

    patients = load_patients(args.params or default_params_path())
    results, curves = [], {}

    for p in patients:
        t, I = bolus_response(p, dose_U=args.dose)
        y = I / I.max()                                  # normalised for shape fits
        tmax = t[np.argmax(I)]
        mrt = np.trapezoid(t * I, t) / np.trapezoid(I, t)
        tau1, tau2, rmse2 = fit_two_compartment(t, y)
        tmaxI, rmseH = fit_tmaxI(t, y, args.ke)
        results.append(dict(patient=p["Name"], Tmax_min=tmax, Cmax_pmolL=I.max(),
                            MRT_min=mrt, tau1_min=tau1, tau2_min=tau2,
                            rmse_2comp=rmse2, tmaxI_min=tmaxI, rmse_hovorka=rmseH))
        curves[p["Name"]] = (t, y)

    # table per patient
    hdr = (f"{'patient':16s}{'Tmax':>6s}{'Cmax':>8s}{'MRT':>6s}{'tau1':>7s}"
           f"{'tau2':>7s}{'tmaxI':>7s}{'rmse2':>8s}{'rmseH':>8s}")
    print(hdr)
    for r in results:
        print(f"{r['patient']:16s}{r['Tmax_min']:6.0f}{r['Cmax_pmolL']:8.1f}{r['MRT_min']:6.0f}"
              f"{r['tau1_min']:7.1f}{r['tau2_min']:7.1f}{r['tmaxI_min']:7.1f}"
              f"{r['rmse_2comp']:8.3f}{r['rmse_hovorka']:8.3f}")

    # summary per group
    print(f"\nMedians (ke = {args.ke} 1/min for tmaxI)")
    for group in ("adult", "adolescent", "child"):
        g = [r for r in results if r["patient"].startswith(group)]
        if not g:
            continue
        med = lambda k: np.median([r[k] for r in g])
        rng = lambda k: (min(r[k] for r in g), max(r[k] for r in g))
        print(f"{group:11s} n={len(g):2d}  Tmax {med('Tmax_min'):.0f} min "
              f"(range {rng('Tmax_min')[0]:.0f}-{rng('Tmax_min')[1]:.0f}), "
              f"tau1/tau2 {med('tau1_min'):.1f}/{med('tau2_min'):.1f} min, "
              f"tmaxI {med('tmaxI_min'):.1f} min "
              f"(range {rng('tmaxI_min')[0]:.1f}-{rng('tmaxI_min')[1]:.1f})")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nPer-patient results written to {args.out}")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        for k, group in enumerate(("adult", "adolescent", "child")):
            for name, (t, y) in curves.items():
                if name.startswith(group):
                    ax[k].plot(t, y, lw=1.2)
            ax[k].set_title(f"{group}s")
            ax[k].set_xlabel("Time after 1 U bolus [min]")
            ax[k].set_xlim(0, 480)
        ax[0].set_ylabel("Plasma insulin increment / peak")
        fig.tight_layout()
        fig.savefig("simglucose_insulin_pk.png", dpi=200)
        print("Plot written to simglucose_insulin_pk.png")


if __name__ == "__main__":
    main()