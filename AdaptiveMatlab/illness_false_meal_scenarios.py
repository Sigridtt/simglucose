"""False meal information in an adaptive controller: the scenarios of the thesis (base scenarios,
mechanism scenarios M1-M6, realistic scenarios R1-R2 and stress tests S1-S2) for the simglucose
basal-bolus controller and the 780G inspired PID-IFB controller with and without the midnight
ISF adaptation.

    python AdaptiveMatlab/illness_false_meal_scenarios.py                    # SCENARIOS_TO_RUN, all cases
    python AdaptiveMatlab/illness_false_meal_scenarios.py --scenarios base   # one scenario
    python AdaptiveMatlab/illness_false_meal_scenarios.py --patients adult#001 --cases illness_BB
    python AdaptiveMatlab/illness_false_meal_scenarios.py --plot-only        # figures and CSVs from saved runs
    python AdaptiveMatlab/illness_false_meal_scenarios.py --scenarios late_dinner --overwrite   # delete old results first
    python AdaptiveMatlab/illness_false_meal_scenarios.py --controller-repo C:/path/AdaptiveControllerMatLab

SCENARIOS (same illness, meals, seed and patients as ISF_adaptation_validation.py; 17 days, meals
45 g at 07:00, 70 g at 12:00 and 80 g at 18:00 every day). All scenarios use the same periods:
days 0-6 (before), 7-10 (illness or false information), 11 (recovery) and 12-16 (after).

  BASE SCENARIOS
  base_no_illness   Base 1: no illness (s(t) = 1), every meal announced as eaten. Reference for
                    M1-M6, S1 and S2
  base              Base 2: illness on days 7-10 as in ISF_adaptation_validation.py
                    (IllnessScenario, mode sensitivity: s(t) multiplies Vmx and kp3), every meal
                    announced as eaten. Reference for R1 and R2

  MECHANISM SCENARIOS (no illness, compared with base_no_illness): one type of false meal
  information each (Table tab:false_info in the thesis), on the dinner (80 g at 18:00) only and
  on days 7-10 (FALSE_INFO_DAYS, the illness days of the other scenarios), so that day 7 shows the
  response before the adaptation has used the false data, days 8-10 after it, day 11 the first
  day with correct announcements again and days 12-16 how long the learned ISF lasts.
  The amount errors are all 40 g (half the dinner). Rules in MECHANISM_SCENARIOS.
  overestimate_dinner  M1 (A1-A3): dinner announced as 1.5 x eaten (120 g)
  false_meal_15        M2 (A4): 40 g announced at 15:00, not eaten; dinner as eaten. Between lunch
                       and dinner, since a false meal at a real meal's time equals overestimation
  underestimate_dinner M3 (B1-B3): dinner announced as 0.5 x eaten (40 g)
  unannounced_dinner   M4 (B4): dinner not announced
  early_dinner         M5 (C1): dinner announced at 17:00, eaten at 18:00
  late_dinner          M6 (C2): dinner announced at 18:30, eaten at 18:00

  REALISTIC SCENARIOS (illness as base, compared with base; Tanenbaum et al. 2017)
  false_meal_cgm    R1 (A4): false meals when they are probable ("fake carbs" to get more
                    insulin when high): FALSE_MEAL_G g whenever the CGM the patient sees is
                    >= 200 mg/dL without a break for at least 2 h, on the illness days
                    (7-10), awake (07-23 h), at least 2 h after the last eaten meal and 3 h
                    after the previous false meal. The
                    false meals therefore differ between the controllers; they are marked per
                    controller in the figure and counted in the metrics (n_false_meals).
  overestimate_high R2 (A1): overestimation used to treat the high during the illness: on
                    the illness days (7-10), each real meal is announced as 1.5 x what is
                    eaten if the CGM the patient sees is above 180 mg/dL at the meal;
                    otherwise as eaten. Marked per controller and counted (n_overestimated).

  STRESS TESTS (no illness, compared with base_no_illness)
  overestimate_all  S1: every meal announced 1.5 x eaten, days 0-16
  underestimate_all S2: every meal announced 0.5 x eaten, days 0-16

  NOT IN THE THESIS (kept so that earlier results can still be plotted with --plot-only)
  false_meal_once   one false meal: FALSE_MEAL_G g announced at FALSE_MEAL_HOUR (19:00, 1 h
                    after dinner) on the first illness day (7), but not eaten
  false_meal_3days  the same false meal on each of the first three illness days (7, 8, 9)
  The days per scenario are in FALSE_MEAL_SCENARIOS, the rules in FALSE_MEAL_RULES and
  OVERESTIMATE_RULES, the scenarios without illness in NO_ILLNESS_SCENARIOS
  (simglucose/simulation/false_info_scenario.py). T1DSimEnv passes the announced carbs
  to the controllers as info["meal"].

CASES (per scenario and patient; file suffixes as in ISF_adaptation_validation.py)
  illness           PID-IFB, ISF adapted at midnight
  illness_no_adapt  PID-IFB, ISF not updated
  illness_BB        simglucose BBController (no ISF)

OUTPUT (in --out-dir/<scenario>/lambda_<lambda>/)
  <patient>/                         CSVs as ISF_adaptation_validation.py, plus
                                     <patient>[_case]_therapy.csv: [step, CR, CF] per change
                                     (PID-IFB controllers that log it; CF adapted by midnights.m)
  <patient>/<patient>_<scenario>.png 1) BG of the three cases (no CGM), illness marked
                                     2) true s(t) vs the ISF used for the doses from day 0
                                        (CF in the learning period, adapted after it),
                                        relative to CF (right axis: mg/dL/U), and the
                                        daily ISF estimates; learning period shaded
                                     3) table of TIR, TBR, TAR and mean Risk before,
                                        during the illness, in the recovery period (the
                                        first RECOVERY_DAYS after it, shaded) and after it
  metrics_<scenario>_all_patients.csv  the same metrics (plus TBR<54, TAR>250, LBGI,
                                     HBGI, number of false, over- and underestimated
                                     meals) for
                                     every patient, case
                                     and period
Metrics follow the International Consensus on Time in Range (Battelino et al.,
Diabetes Care 2019): TIR 70-180, TBR <70 (<54), TAR >180 (>250) mg/dL. LBGI and HBGI are
the low and high blood glucose indices of Kovatchev et al. as computed by simglucose,
averaged over the period (the figure shows them instead of their sum, simglucose's Risk;
the CSV keeps all three).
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
                                       ISF_COLUMNS, MEALS, RAMP_FRACTION, REDUCTION, SAMPLE_MIN, SEED,
                                       SIMGLUCOSE_ROOT, SPD, START, controller_source, state_array,
                                       true_factor)
from ISF_adaptation_plot import load, period_rows

# ================================================================ SELECTION
PATIENTS = ALL_PATIENTS
#PATIENTS = ["adult#001"]
# PATIENTS = ["child#001", "adolescent#001", "adult#001"]
SCENARIOS_TO_RUN = ["base_no_illness", "base",                                     # Base 1, Base 2
                    "overestimate_dinner", "false_meal_15", "underestimate_dinner",  # M1-M3
                    "unannounced_dinner", "early_dinner", "late_dinner",             # M4-M6
                    "false_meal_cgm", "overestimate_high",                           # R1, R2
                    "overestimate_all", "underestimate_all"]                         # S1, S2
# SCENARIOS_TO_RUN = ["overestimate_dinner", "false_meal_15", "underestimate_dinner",
#                     "unannounced_dinner", "early_dinner", "late_dinner"]     # only M1-M6 (new runs)
CASES_TO_RUN = ["illness", "illness_no_adapt", "illness_BB"]
LAMBDA_DAY = 0.3                       # cfg.ISFLambdaDay, as the last full illness run
FALSE_MEAL_HOUR = 19.0                 # hour of day; 1 h after dinner (18)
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
OVERESTIMATE_RULES = {                 # scenario: real meals announced too large when the patient is high
    "overestimate_high": dict(         # 4: overestimation to treat the high during the illness
        cgm_above=180.0,               # mg/dL; CGM the patient sees at the meal above this
        days=(ILLNESS_START_DAY, ILLNESS_END_DAY),   # [from, to) day; the illness days (7-10)
        factor=1.5,                    # announced = factor x eaten
    ),
}
NO_ILLNESS_SCENARIOS = {               # scenario: announced = factor x eaten for every meal, no illness
    "base_no_illness": 1.0,            # base scenario 2: all meals correctly estimated
    "overestimate_all": 1.5,           # overestimation stress test
    "underestimate_all": 0.5,          # underestimation stress test
}
DINNER_HOUR, DINNER_G = 18.0, 80.0     # the dinner in MEALS
MECHANISM_G = 40.0                     # g; size of every amount error in the mechanism scenarios
FALSE_INFO_DAYS = (ILLNESS_START_DAY, ILLNESS_END_DAY)   # [from, to): days 7-10, as the illness
MECHANISM_SCENARIOS = {                # scenario: (false information each day of FALSE_INFO_DAYS,
                                       #   entries as build_announcements, hour = hour of day; text)
    "overestimate_dinner": ([("scale", DINNER_HOUR, (DINNER_G + MECHANISM_G) / DINNER_G)],
                            f"dinner announced as {DINNER_G + MECHANISM_G:g} g ({DINNER_G:g} g eaten)"),
    "false_meal_15": ([("false_meal", 15.0, MECHANISM_G)], f"{MECHANISM_G:g} g announced at 15:00, not eaten"),
    "underestimate_dinner": ([("scale", DINNER_HOUR, (DINNER_G - MECHANISM_G) / DINNER_G)],
                             f"dinner announced as {DINNER_G - MECHANISM_G:g} g ({DINNER_G:g} g eaten)"),
    "unannounced_dinner": ([("unannounced", DINNER_HOUR)], "dinner not announced"),
    "early_dinner": ([("late", DINNER_HOUR, -1.0)], "dinner announced at 17:00, eaten at 18:00"),
    "late_dinner": ([("late", DINNER_HOUR, 0.5)], "dinner announced at 18:30, eaten at 18:00"),
}
# ==========================================================================

OUTPUT_DIR = SIMGLUCOSE_ROOT / "simglucose_results" / "AA_Results"
SCENARIOS = ("base", *FALSE_MEAL_SCENARIOS, *FALSE_MEAL_RULES, *OVERESTIMATE_RULES, *NO_ILLNESS_SCENARIOS,
             *MECHANISM_SCENARIOS)
WITHOUT_ILLNESS = (*NO_ILLNESS_SCENARIOS, *MECHANISM_SCENARIOS)      # s(t) = 1 in these
# recovery period: the first day(s) after the illness, when the patient is healthy again but the
# adapted ISF still reflects the illness (the illness ramp ends exactly at ILLNESS_END_DAY)
RECOVERY_DAYS = 1
PERIODS = {"pre": "before illness", "illness": "during illness", "recovery": "recovery",
           "post": "after illness"}                 # table labels with illness
RECOVERY_COLOUR, RECOVERY_ALPHA = "tab:orange", 0.10   # recovery shading in the plots and the table
LEARNING_DAYS = 6                       # cfg.AdaptationStartDays of adaptiveController780G (default)
THERAPY_COLUMNS = ["step", "CR", "CF"]
CASE_STYLE = {                          # case: (label, colour); colours as ISF_adaptation_plot.py
    "illness_BB": ("BB controller", "tab:brown"),
    "illness_no_adapt": ("PID-IFB, nonadaptive", "tab:purple"),
    "illness": ("PID-IFB, adaptive", "black"),
}


# ---------------------------------------------------------------- scenarios
def illness_reduction(kind, reduction):
    """True factor at the illness plateau for scenario kind: 1 (no illness) for WITHOUT_ILLNESS."""
    return 1.0 if kind in WITHOUT_ILLNESS else reduction


def false_meals(kind):
    """[(hour since start, g)] announced but not eaten in scenario kind ([] for base)."""
    return [(24 * d + FALSE_MEAL_HOUR, FALSE_MEAL_G) for d in FALSE_MEAL_SCENARIOS.get(kind, [])]


def mechanism_info(kind):
    """False information of a mechanism scenario for build_announcements, with hours since the
    start: the entries of MECHANISM_SCENARIOS on each day of FALSE_INFO_DAYS ([] otherwise)."""
    if kind not in MECHANISM_SCENARIOS:
        return []
    return [(k, 24 * d + h, *rest) for d in range(*FALSE_INFO_DAYS)
            for k, h, *rest in MECHANISM_SCENARIOS[kind][0]]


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
    if kind in FALSE_MEAL_RULES or kind in OVERESTIMATE_RULES:   # announcements changed during the run
        return FalseInfoScenario(**kw)
    if kind in MECHANISM_SCENARIOS:                      # reduction 1 (illness_reduction): s(t) = 1
        return FalseInfoScenario(**kw, announcement_schedule=build_announcements(meals, mechanism_info(kind)))
    if kind in NO_ILLNESS_SCENARIOS:                     # reduction 1 (illness_reduction): s(t) = 1
        f = NO_ILLNESS_SCENARIOS[kind]
        ann = build_announcements(meals, [("scale", h, f) for h, _ in meals] if f != 1.0 else [])
        return FalseInfoScenario(**kw, announcement_schedule=ann)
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


def overestimate(rule, hour, cgm, eaten_g):
    """Extra grams to announce for a meal of eaten_g eaten at hour (OVERESTIMATE_RULES); 0 = none."""
    if (eaten_g > 0 and 24 * rule["days"][0] <= hour < 24 * rule["days"][1]
            and cgm > rule["cgm_above"]):
        return (rule["factor"] - 1.0) * eaten_g
    return 0.0


def announcement_errors(hist):
    """Hours since START of the false meals (announced, nothing eaten), the overestimated
    meals (announced more than eaten) and the underestimated meals (announced less than
    eaten) in a saved history. Histories from before env.py recorded CHO_announced have none."""
    if "CHO_announced" not in hist:
        return np.array([]), np.array([]), np.array([])
    st = (hist["Time"].iloc[1] - hist["Time"].iloc[0]).total_seconds() / 60
    eaten = hist["CHO"].fillna(0) * st                                          # g per sample
    extra = hist["CHO_announced"].fillna(0) * st - eaten
    hours = lambda m: ((hist.loc[m, "Time"] - pd.Timestamp(START)).dt.total_seconds() / 3600).to_numpy()
    return (hours((extra > 1.0) & (eaten < 1.0)), hours((extra > 1.0) & (eaten >= 1.0)),
            hours((extra < -1.0) & (eaten >= 1.0)))


def false_meal_hours(hist):
    """Hours since START of the false meals in a saved history (announced but not eaten)."""
    return announcement_errors(hist)[0]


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
        "illness_end_day": args.illness_end, "reduction": illness_reduction(kind, args.reduction),
        "rat_multiplier": 1.0, "illness": kind not in WITHOUT_ILLNESS,
        "announce_factor": NO_ILLNESS_SCENARIOS.get(kind),
        "ramp_fraction": RAMP_FRACTION, "mode": "sensitivity", "seed": args.seed, "meals": MEALS,
        "false_meals": false_meals(kind),
        "false_meal_rule": FALSE_MEAL_RULES.get(kind),
        "overestimate_rule": OVERESTIMATE_RULES.get(kind),
        "false_info": mechanism_info(kind) or None,
        "false_info_days": list(FALSE_INFO_DAYS) if kind in MECHANISM_SCENARIOS else None,
        "false_info_text": MECHANISM_SCENARIOS[kind][1] if kind in MECHANISM_SCENARIOS else None,
        "isf_lambda_day": LAMBDA_DAY,
        "patients": sorted(set(old.get("patients", [])) | set(patients)),
        "cases": sorted(set(old.get("cases", [])) | set(cases)),
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
    for k in ("days", "illness_start_day", "illness_end_day", "reduction", "seed", "isf_lambda_day",
              "false_meals", "false_meal_rule", "overestimate_rule", "false_info"):
        if k in old and old[k] != json.loads(json.dumps(meta[k])):
            raise ValueError(f"{mpath} was made with {k} = {old[k]}, this run has {meta[k]}; "
                             "use the same settings or another --out-dir")
    if need_matlab and old.get("controller_commit") not in (None, source.get("commit")):
        raise ValueError(f"{mpath} was made with controller {old['controller_commit'][:7]}, "
                         f"this run uses {source.get('commit', '?')[:7]}; use another --out-dir")
    if need_matlab:
        meta.update({"controller_repo": repo_url, **{f"controller_{k}": v for k, v in source.items()}})
    else:                                                  # keep the controller info of earlier PID-IFB runs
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
            reduction = illness_reduction(kind, args.reduction)
            scenario = build_scenario(kind, args.days, args.illness_start, args.illness_end, reduction)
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
            over = OVERESTIMATE_RULES.get(kind)
            while env.time < START + timedelta(days=args.days):
                hour = (env.time - START).total_seconds() / 3600
                if rule is not None and rule(hour, obs.CGM):   # announced in the coming step
                    scenario.announce(env.time, FALSE_MEAL_G)
                if over is not None:                           # meal eaten now, announced too large
                    extra = overestimate(over, hour, obs.CGM, scenario._meal_amount(env.time))
                    if extra > 0:
                        scenario.announce(env.time, extra)
                s, intensity = true_factor(scenario, env.time, reduction)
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
            if case != "illness_BB":                        # CF and CR used for the doses, per change
                ther = state_array(ctrl.controller_state(), "therapyLog")
                if ther is not None:                        # controllers from before the therapy log: none
                    pd.DataFrame(ther.reshape(-1, len(THERAPY_COLUMNS)), columns=THERAPY_COLUMNS
                                 ).to_csv(patient_dir / f"{name}_therapy.csv", index=False)
    finally:
        if engine is not None:
            engine.close()
    meta["duration_seconds"] = round(time.perf_counter() - started, 1)
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- figure
TABLE_FONTSIZE = 11                    # text size of the metrics table
ILLNESS_COLOUR, ILLNESS_ALPHA = "tab:red", 0.08   # illness shading in the plots and the table


def metrics_table(ax, metrics, meta=None):
    """Rows: period x case; columns period, controller, TIR, TBR, TAR, LBGI, HBGI. The labels are
    cells of the table, so the table fills the width of the axes (= the plots above)."""
    cols = ["period", "controller", "TIR 70-180 [%]", "TBR <70 [%]", "TAR >180 [%]",
            "hypo risk\nLBGI [-]", "hyper risk\nHBGI [-]"]
    # scenarios with false or overestimated meals: their number per period
    # (not for the stress tests, where every meal is misestimated: the title says so)
    meta = meta or {}
    ill = meta.get("illness", True)
    counts = [] if meta.get("announce_factor") or meta.get("false_info") else \
        [(c, name) for c, name in (("n_false_meals", "false meals"), ("n_overestimated", "overest. meals"))
         if c in metrics and metrics[c].sum() > 0]
    for _, name in counts:
        cols.append(name)
    # column widths as fractions of the axes width (sum 1), always one per column:
    # period and controller fixed, the number columns share the rest equally
    n_num = len(cols) - 2
    widths = [0.10, 0.24] + [0.66 / n_num] * n_num
    cells, colours, groups = [], [], []
    periods = list(PERIODS)
    # the illness shading of the plots (ILLNESS_COLOUR at ILLNESS_ALPHA on white) as an opaque
    # colour, so that the cell borders stay black
    illness_rgb = ILLNESS_ALPHA * np.array(matplotlib.colors.to_rgb(ILLNESS_COLOUR)) + (1 - ILLNESS_ALPHA)
    d0, d1, dn = meta.get("illness_start_day", 7), meta.get("illness_end_day", 11), meta.get("days", 17)
    d2 = d1 + RECOVERY_DAYS
    names = PERIODS if ill else {"pre": f"days 0-{d0 - 1:g}", "illness": f"days {d0:g}-{d1 - 1:g}",
                                 "recovery": (f"day {d1:g}" if d2 - d1 == 1 else f"days {d1:g}-{d2 - 1:g}"),
                                 "post": f"days {d2:g}-{dn - 1:g}"}   # no illness: same days, no illness names
    recovery_rgb = RECOVERY_ALPHA * np.array(matplotlib.colors.to_rgb(RECOVERY_COLOUR)) + (1 - RECOVERY_ALPHA)
    for g, (period, pname) in enumerate(names.items()):
        first = True
        for case, (label, colour) in CASE_STYLE.items():
            r = metrics[(metrics["period"] == period) & (metrics["case"] == case)]
            if not len(r):
                continue
            r = r.iloc[0]
            crash = " *" if r["crashed"] else ""
            cells.append([pname if first else "", label + crash,
                          f"{r['TIR70_180']:.1f}", f"{r['TBR70']:.1f}", f"{r['TAR180']:.1f}",
                          f"{r.get('mean_LBGI', np.nan):.2f}", f"{r.get('mean_HBGI', np.nan):.2f}"]
                         + [f"{int(r[c]):d}" for c, _ in counts])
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
    for j in range(len(cols)):                          # header, two lines high (LBGI/HBGI titles)
        tab[0, j].set_facecolor("#e6e6e6")
        tab[0, j].get_text().set_fontweight("bold")
        tab[0, j].set_height(tab[0, j].get_height() * 1.8)
    for i, (colour, g) in enumerate(zip(colours, groups), start=1):
        tab[i, 0].get_text().set_fontweight("bold")
        tab[i, 1].get_text().set_color(colour)
        tab[i, 1].get_text().set_ha("left")
        tab[i, 1].PAD = 0.03
        if (ill or meta.get("false_info")) and periods[g] in ("illness", "recovery"):   # as in the plots
            for j in range(len(cols)):
                tab[i, j].set_facecolor(illness_rgb if periods[g] == "illness" else recovery_rgb)
    if metrics["crashed"].any():
        ax.text(0.0, -0.06, "* BGL < 10 mg/dL reached; samples after it are excluded",
                transform=ax.transAxes, fontsize=TABLE_FONTSIZE - 2, va="top")


def plot_isf_used(ax, patient, truth, runs, meta, out_dir):
    """True factor s(t) and the ISF of the adapted PID-IFB from day 0.

    ISF used for the doses: CF/CF0 from <patient>_therapy.csv (controllers that adapt CF);
    without that file the model ISF relative to its value when the adaptation starts
    (ISF_start, first applied midnight), 1 before. Daily estimates ISF_day / ISF_start,
    drawn at the middle of the day they describe, also in the learning period."""
    ax.axvspan(0, LEARNING_DAYS, color="0.85", alpha=0.5, lw=0,
               label=f"learning period (days 0-{LEARNING_DAYS - 1})")
    ax.plot(truth["day"], truth["s_true"], color="tab:red", lw=2, label="true factor s(t)")
    if "illness" not in runs or not len(runs["illness"][2]):
        return
    isf = runs["illness"][2]
    started = isf[isf["day"] >= LEARNING_DAYS - 1e-9]
    if not len(started):
        return
    isf_start = float(started["ISF"].iloc[0])
    cf0 = None
    tpath = out_dir / f"{patient}_therapy.csv"
    if tpath.exists():                                  # ISF used for the doses: CF / CF0
        ther = pd.read_csv(tpath)
        cf0 = float(ther["CF"].iloc[0])
        tday = (ther["step"] - 1).clip(lower=0) * SAMPLE_MIN / 1440.0
        days, used = np.r_[tday, meta["days"]], np.r_[ther["CF"], ther["CF"].iloc[-1]] / cf0
        label = "ISF used for the doses"
    else:                                               # older runs: model ISF relative to ISF_start
        days = np.r_[0.0, started["day"], meta["days"]]
        used = np.r_[1.0, started["ISF"] / isf_start, started["ISF"].iloc[-1] / isf_start]
        label = "model ISF / ISF at the start of the adaptation"
    ax.step(days, used, where="post", color="tab:blue", lw=2, label=label)
    ax.plot(isf["day"] - 0.5, isf["ISF_day"] / isf_start, "o", color="tab:orange", ms=5,
            label="daily estimate / ISF at the start of the adaptation, at the day it describes")
    if cf0:                                             # right axis: ISF in mg/dL/U
        sec = ax.secondary_yaxis("right", functions=(lambda r: r * cf0, lambda v: v / cf0))
        sec.set_ylabel("ISF used [mg/dL/U]")


def plot_patient(patient, kind, runs, metrics, meta, out_dir):
    d0, d1 = meta["illness_start_day"], meta["illness_end_day"]
    fig, ax = plt.subplots(3, 1, figsize=(13, 12), gridspec_kw={"height_ratios": [1.3, 1, 1.4]})
    ax[1].sharex(ax[0])
    for a in ax[:2]:
        if meta.get("illness", True):
            a.axvspan(d0, d1, color=ILLNESS_COLOUR, alpha=ILLNESS_ALPHA, label="illness")
            a.axvspan(d1, d1 + RECOVERY_DAYS, color=RECOVERY_COLOUR, alpha=RECOVERY_ALPHA,
                      label=("recovery (first day after the illness)" if RECOVERY_DAYS == 1
                             else f"recovery ({RECOVERY_DAYS} days after the illness)"))
        elif meta.get("false_info_days"):                  # mechanism scenarios: same colours
            f0, f1 = meta["false_info_days"]
            a.axvspan(f0, f1, color=ILLNESS_COLOUR, alpha=ILLNESS_ALPHA, label="false information")
            a.axvspan(f1, f1 + RECOVERY_DAYS, color=RECOVERY_COLOUR, alpha=RECOVERY_ALPHA,
                      label="first day with correct announcements")
        a.grid(alpha=0.3)
    for case, (label, colour) in CASE_STYLE.items():
        if case in runs:
            h = runs[case][0]
            ax[0].plot(h["day"], h["BG"], lw=0.8, color=colour, alpha=0.9 if case == "illness" else 0.8,
                       label=f"{label}")
    for y in (70, 180):
        ax[0].axhline(y, color="tab:green", ls="--", lw=0.8)
    g = f"{FALSE_MEAL_G:g} g" if not meta.get("false_meals") else f"{meta['false_meals'][0][1]:g} g"
    fac = (meta.get("overestimate_rule") or {}).get("factor")
    for j, (what, marker) in enumerate((("false meal", "^"), ("overestimated meal", "v"))):
        if meta.get("announce_factor") or meta.get("false_info"):   # said in the title
            break
        fm = {c: announcement_errors(runs[c][0])[j] for c in CASE_STYLE if c in runs}
        if not any(len(v) for v in fm.values()):
            continue
        text = f"false meal ({g}, not eaten)" if j == 0 else \
            f"meal announced {'%g x' % fac if fac else 'too large'}"
        if all(np.array_equal(v, next(iter(fm.values()))) for v in fm.values()):   # same in every case
            v = next(iter(fm.values()))
            ax[0].plot(v / 24, np.full(len(v), 0.03), marker, color="tab:orange", ms=6,
                       transform=ax[0].get_xaxis_transform(),        # x in days, y at the bottom edge
                       label=text)
        else:                                                         # per controller (rule scenarios)
            for i, (c, v) in enumerate(fm.items()):
                ax[0].plot(v / 24, np.full(len(v), 0.03 + 0.045 * i), marker, color=CASE_STYLE[c][1], ms=7,
                           transform=ax[0].get_xaxis_transform(),    # one row per controller, its colour
                           label=f"{text}, {CASE_STYLE[c][0]}: {len(v)}")
    ax[0].set_ylabel("BGL [mg/dL]")
    title = "illness" if meta.get("illness", True) else "no illness"
    if meta.get("announce_factor") not in (None, 1.0):
        title += f", every meal announced {meta['announce_factor']:g} x what is eaten"
    elif meta.get("announce_factor") == 1.0:
        title += ", every meal announced as eaten"
    if meta.get("false_info_text"):
        f0, f1 = meta["false_info_days"]
        title += f", {meta['false_info_text']} on days {f0:g}-{f1 - 1:g}"
    elif meta.get("false_meals"):
        hours = [h for h, _ in meta["false_meals"]]
        clock = lambda h: f"{int(h % 24):02d}:{round(h % 1 * 60):02d}"
        days = ", ".join(str(int(h // 24)) for h in hours)
        if len({clock(h) for h in hours}) == 1:              # same time every day
            title += (f" with a false meal at {clock(hours[0])} on day{'s' if len(hours) > 1 else ''} {days}")
        else:
            title += " with false meals on " + ", ".join(f"day {int(h // 24)} {clock(h)}" for h in hours)
    elif meta.get("false_meal_rule"):
        r = meta["false_meal_rule"]
        title += (f" with false meals when CGM \u2265 {r['cgm_min']:g} mg/dL for \u2265 {r['high_for_h']:g} h (days {r['days'][0]:g}-"
                  f"{r['days'][1] - 1:g}, {r['awake'][0]:02.0f}-{r['awake'][1]:02.0f} h, "
                  f"\u2265 {r['between_h']:g} h apart)")
    elif meta.get("overestimate_rule"):
        r = meta["overestimate_rule"]
        title += (f", meals announced {r['factor']:g} x when CGM > {r['cgm_above']:g} mg/dL "
                  f"(days {r['days'][0]:g}-{r['days'][1] - 1:g})")
    ax[0].set_title(f"{patient}: {title}")
    ax[0].legend(loc="upper right", fontsize=8)
    plt.setp(ax[0].get_xticklabels(), visible=False)

    truth = next(iter(runs.values()))[1]
    plot_isf_used(ax[1], patient, truth, runs, meta, out_dir)
    ax[1].set_ylabel("relative sensitivity")
    ax[1].set_xlabel("day")
    ax[1].set_xlim(0, meta["days"])
    ax[1].legend(loc="lower left", fontsize=8)

    metrics_table(ax[2], metrics, meta)
    fig.tight_layout()
    fig.savefig(out_dir / f"{patient}_{kind}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- analysis
def analyze(kind, patients, out_dir):
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    d0, d1 = meta["illness_start_day"], meta["illness_end_day"]
    d2 = min(d1 + RECOVERY_DAYS, meta["days"])
    periods = {"pre": (0, d0), "illness": (d0, d1), "recovery": (d1, d2), "post": (d2, meta["days"])}
    rows = []
    for patient in patients:
        pdir = out_dir / patient
        runs = {c: r for c in CASE_STYLE if (r := load(pdir, patient + CASES[c])) is not None}
        if not runs:
            print(f"[{kind}] no results for {patient}")
            continue
        prows = [r for c, run in runs.items() for r in period_rows(patient, c, run[0], periods)]
        for r in prows:                                   # false / overestimated meals in the period
            a, b = periods[r["period"]]
            fh, oh, uh = announcement_errors(runs[r["case"]][0])
            r["n_false_meals"] = int(((fh >= 24 * a) & (fh < 24 * b)).sum())
            r["n_overestimated"] = int(((oh >= 24 * a) & (oh < 24 * b)).sum())
            r["n_underestimated"] = int(((uh >= 24 * a) & (uh < 24 * b)).sum())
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