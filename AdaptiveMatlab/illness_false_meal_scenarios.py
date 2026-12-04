"""Illness scenario with and without a false meal (announced, not eaten), for the
simglucose basal-bolus controller and the 780G controller with and without
the midnight ISF adaptation.

    python AdaptiveMatlab/illness_false_meal_scenarios.py                    # both scenarios, all cases
    python AdaptiveMatlab/illness_false_meal_scenarios.py --scenarios base   # one scenario
    python AdaptiveMatlab/illness_false_meal_scenarios.py --patients adult#001 --cases illness_BB
    python AdaptiveMatlab/illness_false_meal_scenarios.py --plot-only        # figures and CSVs from saved runs
    python AdaptiveMatlab/illness_false_meal_scenarios.py --controller-repo C:/path/AdaptiveControllerMatLab

SCENARIOS (same illness, meals, seed and patient as ISF_adaptation_validation.py)
  base        illness as in ISF_adaptation_validation.py (IllnessScenario, mode
              sensitivity: s(t) multiplies Vmx and kp3), every meal announced as eaten
  false_meal_once   scenario 1: the same, plus one false meal: FALSE_MEAL_G g announced at
                    FALSE_MEAL_HOUR (19:00, 1 h after dinner) on the first illness day (7),
                    but not eaten
  false_meal_3days  scenario 2: the same false meal on each of the first three illness
                    days (7, 8, 9), not on the fourth (10)
  The days per scenario are in FALSE_MEAL_SCENARIOS
  (simglucose/simulation/false_info_scenario.py). T1DSimEnv passes the announced carbs
  to the controllers as info["meal"].

CASES (per scenario and patient; file suffixes as in ISF_adaptation_validation.py)
  illness           780G, ISF adapted at midnight
  illness_no_adapt  780G, ISF not updated
  illness_BB        simglucose BBController (no ISF)

OUTPUT (in --out-dir/<scenario>/lambda_<lambda>/)
  <patient>/                         CSVs as ISF_adaptation_validation.py, plus
  <patient>/<patient>_<scenario>.png 1) BG of the three cases (no CGM), illness marked
                                     2) true s(t) vs relative adapted ISF
                                     3) table of TIR, TBR, TAR and mean Risk before,
                                        during and after the illness
  metrics_<scenario>_all_patients.csv  the same metrics (plus TBR<54, TAR>250, LBGI,
                                     HBGI) for every patient, case and period
Metrics follow the International Consensus on Time in Range (Battelino et al.,
Diabetes Care 2019): TIR 70-180, TBR <70 (<54), TAR >180 (>250) mg/dL. Risk is
simglucose's risk index (LBGI + HBGI, Kovatchev et al.), averaged over the period.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ISF_adaptation_validation import (ALL_PATIENTS, CASES, DAYS, ILLNESS_END_DAY, ILLNESS_START_DAY,
                                       ISF_COLUMNS, MEALS, RAMP_FRACTION, REDUCTION, SEED,
                                       SIMGLUCOSE_ROOT, SPD, START, controller_source, state_array,
                                       true_factor)
from ISF_adaptation_plot import isf_tracking, load, period_rows

# ================================================================ SELECTION
#PATIENTS = ALL_PATIENTS
PATIENTS = ["adult#001"]
# PATIENTS = ["child#001", "adolescent#001", "adult#001"]
SCENARIOS_TO_RUN = ["false_meal_cgm"] #"base", "false_meal_once", ,"false_meal_3days"
CASES_TO_RUN = ["illness", "illness_no_adapt", "illness_BB"]
LAMBDA_DAY = 0.3                       # cfg.ISFLambdaDay, as the last full illness run
FALSE_MEAL_HOUR = 19.0                 # hour of day, between lunch (12) and dinner (18)
FALSE_MEAL_G = 45.0                    # g announced, not eaten
FALSE_MEAL_SCENARIOS = {               # scenario: days with a false meal (0 = first day of the run)
    "false_meal_once": [ILLNESS_START_DAY],                            # 1: first illness day (7)
    "false_meal_3days": [ILLNESS_START_DAY + d for d in range(3)],     # 2: first 3 illness days (7, 8, 9)
}
FALSE_MEAL_RULES = {                   # scenario: false meals entered when the patient sees a high CGM
    "false_meal_cgm": dict(            # 3: "fake carbs" to get more insulin when high
        cgm_min=200.0,                 # mg/dL; CGM at or above this ...
        high_for_h=2.0,                #   ... without a break for at least this long
        days=(ILLNESS_START_DAY, ILLNESS_END_DAY),   # [from, to) day; the illness days (7-10)
        awake=(7.0, 23.0),             # hours of day the patient checks the CGM
        after_meal_h=2.0,              # at least this long after the last eaten meal
        between_h=3.0,                 # at least this long after the previous false meal
    ),
}
TABLE_FONTSIZE = 11                    # text size of the metrics table
ILLNESS_COLOUR, ILLNESS_ALPHA = "tab:red", 0.08   # illness shading in the plots and the table
# ==========================================================================

OUTPUT_DIR = SIMGLUCOSE_ROOT / "simglucose_results" / "AA_Results"
SCENARIOS = ("base", *FALSE_MEAL_SCENARIOS, *FALSE_MEAL_RULES)
PERIODS = {"pre": "before", "illness": "during", "post": "after"}
CASE_STYLE = {                          # case: (label, colour); colours as ISF_adaptation_plot.py
    "illness_BB": ("BB controller", "tab:brown"),
    "illness_no_adapt": ("780G, ISF not adapted", "tab:purple"),
    "illness": ("780G, ISF adapted", "black"),
}


# ---------------------------------------------------------------- scenarios
def false_meals(kind):
    """[(hour since start, g)] announced but not eaten in scenario kind ([] for base)."""
    return [(24 * d + FALSE_MEAL_HOUR, FALSE_MEAL_G) for d in FALSE_MEAL_SCENARIOS.get(kind, [])]


def build_scenario(kind, days, start_day, end_day, reduction):
    """IllnessScenario as ISF_adaptation_validation.build_scenario (mode sensitivity, rat 1);
    for a false-meal scenario a FalseInfoScenario with its false meals added to the announcements."""
    from simglucose.simulation.false_info_scenario import FalseInfoScenario, build_announcements
    from simglucose.simulation.illness_scenario import IllnessScenario
    meals = [(24 * d + h, g) for d in range(days) for h, g in MEALS]
    kw = dict(start_time=START, meal_schedule=meals, illness_start_step=SPD * start_day,
              illness_duration_steps=SPD * (end_day - start_day), target_reduction_factor=reduction,
              target_rat_multiplier=1.0, max_glucose_offset_mmol_per_l=0.0, ramp_fraction=RAMP_FRACTION)
    if kind == "base":
        return IllnessScenario(**kw)
    if kind in FALSE_MEAL_RULES:                         # false meals added during the run (FalseMealRule)
        return FalseInfoScenario(**kw)
    ann = build_announcements(meals, [("false_meal", h, g) for h, g in false_meals(kind)])
    return FalseInfoScenario(**kw, announcement_schedule=ann)

class FalseMealRule:
    """Decides at each control step whether the patient enters a false meal (FALSE_MEAL_RULES).
    It sees what the patient sees: the CGM and the clock, and the meals eaten."""

    def __init__(self, rule, meal_hours):
        self.rule, self.meal_hours = rule, sorted(meal_hours)
        self.last = -np.inf                                # hour of the previous false meal
        self.high_since = None                             # hour the CGM went >= cgm_min

    def __call__(self, hour, cgm):
        r = self.rule
        if cgm >= r["cgm_min"]:
            self.high_since = hour if self.high_since is None else self.high_since
        else:
            self.high_since = None
        eaten = [h for h in self.meal_hours if h <= hour]
        if not (24 * r["days"][0] <= hour < 24 * r["days"][1]
                and r["awake"][0] <= hour % 24 < r["awake"][1]
                and self.high_since is not None and hour - self.high_since >= r["high_for_h"]
                and (not eaten or hour - eaten[-1] >= r["after_meal_h"])
                and hour - self.last >= r["between_h"]):
            return False
        self.last = hour
        return True


def false_meal_hours(hist):
    """Hours since START of the false meals in a saved history (announced but not eaten).
    Histories from before env.py recorded CHO_announced have no false meals."""
    if "CHO_announced" not in hist:
        return np.array([])
    st = (hist["Time"].iloc[1] - hist["Time"].iloc[0]).total_seconds() / 60
    extra = (hist["CHO_announced"].fillna(0) - hist["CHO"].fillna(0)) * st     # g per sample
    t = hist.loc[extra > 1.0, "Time"]
    return ((t - pd.Timestamp(START)).dt.total_seconds() / 3600).to_numpy()

# ---------------------------------------------------------------- simulation
def simulate(kind, patients, cases, args, out_dir):
    from simglucose.actuator.pump import InsulinPump
    from simglucose.controller.basal_bolus_ctrller import BBController
    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.simulation.env import T1DSimEnv

    need_matlab = any(c != "illness_BB" for c in cases)
    repo_url, source, engine = None, {}, None
    if need_matlab:
        if args.controller_repo:
            repo = Path(args.controller_repo).resolve()
            repo_url = str(repo)
        else:
            import first_test                              # fetches branch IFB from GitHub
            repo, repo_url = first_test.BRIDGE_REPO, first_test.CONTROLLER_REPO_URL
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from simglucose_bridge import AdaptiveController, start_engine
        source = controller_source(repo)
        print(f"controller {repo_url} {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "metadata.json"
    old = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    meta = {
        "scenario": kind, "days": args.days, "illness_start_day": args.illness_start,
        "illness_end_day": args.illness_end, "reduction": args.reduction, "rat_multiplier": 1.0,
        "ramp_fraction": RAMP_FRACTION, "mode": "sensitivity", "seed": args.seed, "meals": MEALS,
        "false_meals": false_meals(kind),
        "false_meal_rule": FALSE_MEAL_RULES.get(kind),
        "isf_lambda_day": LAMBDA_DAY,
        "patients": sorted(set(old.get("patients", [])) | set(patients)),
        "cases": sorted(set(old.get("cases", [])) | set(cases)),
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
    for k in ("days", "illness_start_day", "illness_end_day", "reduction", "seed", "isf_lambda_day",
              "false_meals", "false_meal_rule"):
        if k in old and old[k] != json.loads(json.dumps(meta[k])):
            raise ValueError(f"{mpath} was made with {k} = {old[k]}, this run has {meta[k]}; "
                             "use the same settings or another --out-dir")
    if need_matlab and old.get("controller_commit") not in (None, source.get("commit")):
        raise ValueError(f"{mpath} was made with controller {old['controller_commit'][:7]}, "
                         f"this run uses {source.get('commit', '?')[:7]}; use another --out-dir")
    if need_matlab:
        meta.update({"controller_repo": repo_url, **{f"controller_{k}": v for k, v in source.items()}})
    else:                                                  # keep the controller info of earlier 780G runs
        meta.update({k: v for k, v in old.items() if k.startswith("controller_")})
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    started = time.perf_counter()
    if need_matlab:
        engine = start_engine(args.backend, str(repo))
    try:
        for patient, case in [(p, c) for p in patients for c in cases]:
            patient_dir = out_dir / patient
            patient_dir.mkdir(parents=True, exist_ok=True)
            name = patient + CASES[case]
            print(f"[{kind}] {patient} / {case}")
            scenario = build_scenario(kind, args.days, args.illness_start, args.illness_end, args.reduction)
            env = T1DSimEnv(T1DPatient.withName(patient), CGMSensor.withName("GuardianRT", seed=args.seed),
                            InsulinPump.withName("Insulet"), scenario)
            if case == "illness_BB":
                ctrl = BBController()
            else:
                ctrl = AdaptiveController(engine, controller="adaptive780G", adaptation=case == "illness",
                                          cfg_overrides={"ISFLambdaDay": LAMBDA_DAY})
            prm = env.patient._params
            base = {k: float(prm[k]) for k in ("Vmx", "kp3")}

            obs, reward, done, info = env.reset()
            truth = []
            rule = (FalseMealRule(FALSE_MEAL_RULES[kind], [h for h, _ in scenario.meal_schedule])
                    if kind in FALSE_MEAL_RULES else None)
            while env.time < START + timedelta(days=args.days):
                hour = (env.time - START).total_seconds() / 3600
                if rule is not None and rule(hour, obs.CGM):   # announced in the coming step
                    scenario.announce(env.time, FALSE_MEAL_G)
                s, intensity = true_factor(scenario, env.time, args.reduction)
                prm["Vmx"], prm["kp3"] = base["Vmx"] * s, base["kp3"] * s
                truth.append((env.time, s, intensity, prm["Vmx"], prm["kp3"], prm["p2u"], prm["f"]))
                action = ctrl.policy(obs, reward, done, **info)
                obs, reward, done, info = env.step(action)
            for k, v in base.items():                       # leave the patient object as it was
                prm[k] = v

            env.show_history().to_csv(patient_dir / f"{name}.csv")
            pd.DataFrame(truth, columns=["Time", "s_true", "intensity", "Vmx", "kp3", "p2u", "f"]
                         ).to_csv(patient_dir / f"{name}_truth.csv", index=False)
            isf = np.zeros((0, len(ISF_COLUMNS)))           # no midnight update: empty log
            if case == "illness":
                isf = state_array(ctrl.controller_state(), "isfLog")
                if isf is None:
                    raise RuntimeError("The controller state has no 'isfLog'. Apply "
                                       "AdaptiveMatlab/patches/0001-isfLog-compact-state.patch to "
                                       "AdaptiveControllerMatLab (branch IFB) and run again.")
            pd.DataFrame(isf.reshape(-1, len(ISF_COLUMNS)), columns=ISF_COLUMNS
                         ).to_csv(patient_dir / f"{name}_isf.csv", index=False)
    finally:
        if engine is not None:
            engine.close()
    meta["duration_seconds"] = round(time.perf_counter() - started, 1)
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- figure
def metrics_table(ax, metrics):
    """Rows: period x case; columns period, controller, TIR, TBR, TAR, Risk. The labels are
    cells of the table, so the table fills the width of the axes (= the plots above)."""
    cols = ["period", "controller", "TIR 70-180 [%]", "TBR <70 [%]", "TAR >180 [%]", "mean Risk [-]"]
    widths = [0.10, 0.26, 0.16, 0.16, 0.16, 0.16]       # fractions of the axes width, sum 1
    n_false = "n_false_meals" in metrics and metrics["n_false_meals"].sum() > 0
    if n_false:                                          # scenarios with false meals: count per period
        cols.append("false meals")
        widths = [0.10, 0.24, 0.14, 0.13, 0.13, 0.13, 0.13]
    cells, colours, groups = [], [], []
    periods = list(PERIODS)
    # the illness shading of the plots (ILLNESS_COLOUR at ILLNESS_ALPHA on white) as an opaque
    # colour, so that the cell borders stay black
    illness_rgb = ILLNESS_ALPHA * np.array(matplotlib.colors.to_rgb(ILLNESS_COLOUR)) + (1 - ILLNESS_ALPHA)
    for g, (period, pname) in enumerate(PERIODS.items()):
        first = True
        for case, (label, colour) in CASE_STYLE.items():
            r = metrics[(metrics["period"] == period) & (metrics["case"] == case)]
            if not len(r):
                continue
            r = r.iloc[0]
            crash = " *" if r["crashed"] else ""
            cells.append([f"{pname} illness" if first else "", label + crash,
                          f"{r['TIR70_180']:.1f}", f"{r['TBR70']:.1f}", f"{r['TAR180']:.1f}", f"{r.get('mean_Risk', np.nan):.2f}"] + ([f"{r['n_false_meals']:d}"] if n_false else []))
            colours.append(colour)
            groups.append(g)
            first = False
    ax.axis("off")
    if not cells:
        return
    tab = ax.table(cellText=cells, colLabels=cols, colWidths=widths, cellLoc="center",
                   bbox=[0, 0, 1, 1])                   # exactly the axes area
    tab.auto_set_font_size(False)
    tab.set_fontsize(TABLE_FONTSIZE)
    for j in range(len(cols)):                          # header
        tab[0, j].set_facecolor("#e6e6e6")
        tab[0, j].get_text().set_fontweight("bold")
    for i, (colour, g) in enumerate(zip(colours, groups), start=1):
        tab[i, 0].get_text().set_fontweight("bold")
        tab[i, 1].get_text().set_color(colour)
        tab[i, 1].get_text().set_ha("left")
        tab[i, 1].PAD = 0.03
        if periods[g] == "illness":                      # same shading as the illness in the plots
            for j in range(len(cols)):
                tab[i, j].set_facecolor(illness_rgb)
    if metrics["crashed"].any():
        ax.text(0.0, -0.06, "* BGL < 10 mg/dL reached; samples after it are excluded",
                transform=ax.transAxes, fontsize=TABLE_FONTSIZE - 2, va="top")


def plot_patient(patient, kind, runs, metrics, meta, out_dir):
    d0, d1 = meta["illness_start_day"], meta["illness_end_day"]
    fig, ax = plt.subplots(3, 1, figsize=(13, 11), gridspec_kw={"height_ratios": [1.3, 1, 1.1]})
    ax[1].sharex(ax[0])
    for a in ax[:2]:
        a.axvspan(d0, d1, color=ILLNESS_COLOUR, alpha=ILLNESS_ALPHA, label="illness")
        a.grid(alpha=0.3)
    for case, (label, colour) in CASE_STYLE.items():
        if case in runs:
            h = runs[case][0]
            ax[0].plot(h["day"], h["BG"], lw=0.8, color=colour, alpha=0.9 if case == "illness" else 0.8,
                       label=f"{label}")
    for y in (70, 180):
        ax[0].axhline(y, color="tab:green", ls="--", lw=0.8)
    fm = {c: false_meal_hours(runs[c][0]) for c in CASE_STYLE if c in runs}
    if any(len(v) for v in fm.values()):
        g = f"{FALSE_MEAL_G:g} g" if not meta.get("false_meals") else f"{meta['false_meals'][0][1]:g} g"
        if all(np.array_equal(v, next(iter(fm.values()))) for v in fm.values()):   # same in every case
            v = next(iter(fm.values()))
            ax[0].plot(v / 24, np.full(len(v), 0.03), "^", color="tab:orange", ms=6,
                       transform=ax[0].get_xaxis_transform(),        # x in days, y at the bottom edge
                       label=f"false meal announced ({g}, not eaten)")
        else:                                                         # per controller (rule scenarios)
            for i, (c, v) in enumerate(fm.items()):
                ax[0].plot(v / 24, np.full(len(v), 0.03 + 0.045 * i), "^", color=CASE_STYLE[c][1], ms=7,
                           transform=ax[0].get_xaxis_transform(),    # one row per controller, its colour
                           label=f"false meal ({g}, not eaten), {CASE_STYLE[c][0]}: {len(v)}")
    ax[0].set_ylabel("BGL [mg/dL]")
    title = "illness"
    if meta.get("false_meals"):
        hours = [h for h, _ in meta["false_meals"]]
        clock = lambda h: f"{int(h % 24):02d}:{round(h % 1 * 60):02d}"
        days = ", ".join(str(int(h // 24)) for h in hours)
        if len({clock(h) for h in hours}) == 1:              # same time every day
            title += (f" with a false meal at {clock(hours[0])} on day{'s' if len(hours) > 1 else ''} {days}")
        else:
            title += " with false meals on " + ", ".join(f"day {int(h // 24)} {clock(h)}" for h in hours)
    elif meta.get("false_meal_rule"):
        r = meta["false_meal_rule"]
        title += (f" with false meals when CGM \u2265 {r['cgm_min']:g} mg/dL for \u2265 {r['high_for_h']:g} h "
                  f"(days {r['days'][0]:g}-{r['days'][1] - 1:g}, {r['awake'][0]:02.0f}-{r['awake'][1]:02.0f} h, "
                  f"\u2265 {r['between_h']:g} h apart)")
    ax[0].set_title(f"{patient}: {title}")
    ax[0].legend(loc="upper right", fontsize=8)
    plt.setp(ax[0].get_xticklabels(), visible=False)

    truth = next(iter(runs.values()))[1]
    ax[1].plot(truth["day"], truth["s_true"], color="tab:red", lw=2, label="true factor s(t)")
    if "illness" in runs and len(runs["illness"][2]):
        track, _ = isf_tracking(runs["illness"][1], runs["illness"][2], meta)
        ax[1].step(np.r_[track["day"], meta["days"]], np.r_[track["ISF_norm"], track["ISF_norm"].iloc[-1]],
                   where="post", color="tab:blue", lw=2, label="adapted ISF / ISF(illness start), applied")
        ax[1].plot(track["day"] - 0.5, track["ISF_day_norm"], "o", color="tab:orange", ms=5,
                   label="ISF_day / ISF(illness start), at the day it describes")
    ax[1].set_ylabel("relative sensitivity")
    ax[1].set_xlabel("day")
    ax[1].set_xlim(0, meta["days"])
    ax[1].legend(loc="lower left", fontsize=8)

    metrics_table(ax[2], metrics)
    fig.tight_layout()
    fig.savefig(out_dir / f"{patient}_{kind}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- analysis
def analyze(kind, patients, out_dir):
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    d0, d1 = meta["illness_start_day"], meta["illness_end_day"]
    periods = {"pre": (0, d0), "illness": (d0, d1), "post": (d1, meta["days"])}
    rows = []
    for patient in patients:
        pdir = out_dir / patient
        runs = {c: r for c in CASE_STYLE if (r := load(pdir, patient + CASES[c])) is not None}
        if not runs:
            print(f"[{kind}] no results for {patient}")
            continue
        prows = [r for c, run in runs.items() for r in period_rows(patient, c, run[0], periods)]
        for r in prows:                                   # false meals announced in the period
            a, b = periods[r["period"]]
            fh = false_meal_hours(runs[r["case"]][0])
            r["n_false_meals"] = int(((fh >= 24 * a) & (fh < 24 * b)).sum())
        rows += prows
        plot_patient(patient, kind, runs, pd.DataFrame(prows), meta, pdir)
    metrics = pd.DataFrame(rows)
    if not len(metrics):
        return metrics
    metrics.insert(0, "scenario", kind)
    metrics = metrics.drop(columns=["mean", "min", "max"], errors="ignore")
    path = out_dir / f"metrics_{kind}_all_patients.csv"
    metrics.to_csv(path, index=False)
    print(f"[{kind}] {len(metrics)} rows -> {path}")
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=None)
    ap.add_argument("--cases", nargs="+", choices=list(CASE_STYLE), default=None)
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--illness-start", type=float, default=ILLNESS_START_DAY)
    ap.add_argument("--illness-end", type=float, default=ILLNESS_END_DAY)
    ap.add_argument("--reduction", type=float, default=REDUCTION, help="true factor at the illness plateau")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--backend", choices=["matlab", "octave"], default="matlab")
    ap.add_argument("--controller-repo", default=None, help="local AdaptiveControllerMatLab checkout")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plot-only", action="store_true", help="no simulation; figures and CSVs from saved runs")
    ap.add_argument("--overwrite", action="store_true",
                help="delete the scenario's result folder (all patients) before simulating")
    args = ap.parse_args()
    patients = args.patients or PATIENTS
    cases = args.cases or CASES_TO_RUN
    base_dir = Path(args.out_dir) if args.out_dir else OUTPUT_DIR
    for kind in args.scenarios or SCENARIOS_TO_RUN:
        out_dir = base_dir / kind / f"lambda_{LAMBDA_DAY}"
        print(f"=== scenario {kind} -> {out_dir}")
        if not args.plot_only:
            if args.overwrite and out_dir.exists():
                print(f"--overwrite: deleting {out_dir}")
                shutil.rmtree(out_dir)
            simulate(kind, patients, cases, args, out_dir)
        analyze(kind, patients, out_dir)
    print(f"done; results under \"{base_dir}\"")


if __name__ == "__main__":
    main()