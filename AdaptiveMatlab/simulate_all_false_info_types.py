"""False meal information in an adaptive controller: simulation and analysis of the scenarios of
the thesis (base scenarios, mechanism scenarios M1-M6, realistic scenarios R1-R2 and stress tests
S1-S2) for the simglucose basal-bolus controller and the 780G inspired PID-IFB controller with and
without the midnight ISF adaptation. Results go to their own folder (OUTPUT_DIR), separate from
the runs of illness_false_meal_scenarios.py.

    python simulate_all_false_info_types.py                   # SCENARIOS_TO_RUN, all cases
    python simulate_all_false_info_types.py --scenarios late_dinner
    python simulate_all_false_info_types.py --patients adult#001 --cases illness_BB
    python simulate_all_false_info_types.py --plot-only       # figures and all CSVs from saved runs
    python simulate_all_false_info_types.py --analysis-only   # only the analysis CSVs
    python simulate_all_false_info_types.py --scenarios late_dinner --overwrite
    python simulate_all_false_info_types.py --controller-repo C:/path/AdaptiveControllerMatLab

Runs already saved (patient and case) are not simulated again; --overwrite deletes the scenario's
folder first. After the simulations the figures and per-scenario metrics are made, then the
analysis CSVs of all scenarios found in OUTPUT_DIR (ANALYSIS below).

SCENARIOS (same illness, meals, seed and patients as ISF_adaptation_validation.py; 17 days, meals
45 g at 07:00, 70 g at 12:00 and 80 g at 18:00 every day). All scenarios use the same days:
0-6 (before), 7-10 (illness or false information), 11 (recovery / first day with correct
announcements) and 12-16 (after).

  BASE SCENARIOS
  base_no_illness   Base 1: no illness (s(t) = 1), every meal announced as eaten. Reference for
                    M1-M6, S1 and S2
  base              Base 2: illness on days 7-10 as in ISF_adaptation_validation.py
                    (IllnessScenario, mode sensitivity: s(t) multiplies Vmx and kp3), every meal
                    announced as eaten. Reference for R1 and R2

  MECHANISM SCENARIOS (no illness, compared with base_no_illness): one type of false meal
  information each (Table tab:false_info in the thesis), on the dinner (80 g at 18:00) only and
  on days 7-10 (FALSE_INFO_DAYS), so that day 7 shows the response before the adaptation has used
  the false data, days 8-10 after it, day 11 the first day with correct announcements again and
  days 12-16 how long the learned ISF lasts. The amount errors are all 40 g (half the dinner).
  overestimate_dinner  M1 (A1-A3): dinner announced as 1.5 x eaten (120 g)
  false_meal_15        M2 (A4): 40 g announced at 15:00, not eaten; dinner as eaten. Between lunch
                       and dinner, since a false meal at a real meal's time equals overestimation
  underestimate_dinner M3 (B1-B3): dinner announced as 0.5 x eaten (40 g)
  unannounced_dinner   M4 (B4): dinner not announced
  early_dinner         M5 (C1): dinner announced at 17:00, eaten at 18:00
  late_dinner          M6 (C2): dinner announced at 18:30, eaten at 18:00

  REALISTIC SCENARIOS (illness as base, compared with base; Tanenbaum et al. 2017)
  false_meal_cgm    R1 (A4): FALSE_MEAL_G g announced, not eaten, whenever the CGM the patient
                    sees is >= 200 mg/dL without a break for at least 2 h, on the illness days
                    (7-10), awake (07-23 h), at least 2 h after the last eaten meal and 3 h after
                    the previous false meal (FALSE_MEAL_RULES). Differs between the controllers.
  overestimate_high R2 (A1): on the illness days (7-10) each real meal is announced as 1.5 x
                    eaten if the CGM the patient sees is above 180 mg/dL at the meal
                    (OVERESTIMATE_RULES). Differs between the controllers.

  STRESS TESTS (no illness, compared with base_no_illness)
  overestimate_all  S1: every meal announced 1.5 x eaten, days 0-16
  underestimate_all S2: every meal announced 0.5 x eaten, days 0-16

  The announcements are made by FalseInfoScenario (simglucose/simulation/false_info_scenario.py);
  T1DSimEnv passes the announced carbs to the controllers as info["meal"].

CASES (per scenario and patient; file suffixes as in ISF_adaptation_validation.py)
  illness           PID-IFB adaptive (ISF adapted at midnight)
  illness_no_adapt  PID-IFB nonadaptive (ISF not updated)
  illness_BB        simglucose BBController (no ISF)

OUTPUT PER SCENARIO (in OUTPUT_DIR/<scenario>/lambda_<lambda>/)
  <patient>/                         CSVs as ISF_adaptation_validation.py, plus
                                     <patient>[_case]_therapy.csv: [step, CR, CF] per change
  <patient>/<patient>_<scenario>.png 1) BGL of the three cases; illness / false information
                                        shaded. With SHOW_MEALS: on each controller's BGL curve
                                        a star at every meal bolus given for false information
                                        and an X at every meal eaten without announcement (not
                                        in S1, S2)
                                     2) only with SHOW_MEALS: meal boluses, one stem per
                                        announced meal and controller (small offset per
                                        controller); the boluses given for false information
                                        thick, with a star; eaten meals that were not announced
                                        (no bolus) marked x
                                     3) true relative insulin sensitivity s(t) and the estimate
                                        s^ used for the doses, with the daily estimates
                                        (PID-IFB adaptive)
                                     4) table of TIR, TBR, TAR, LBGI and HBGI per period
  metrics_<scenario>_all_patients.csv  metrics per patient, case and period (as
                                     illness_false_meal_scenarios.py)

ANALYSIS (in OUTPUT_DIR; all scenarios that have results). Metrics from the BGL after each control
step. A run that reaches BGL < 10 mg/dL (CRASH_MGDL) is a crash: it is counted (n_crashed) and left
out of the medians, target counts and paired differences. Periods: without illness learning
(days 0-5) and adaptation active (days 6-16); mechanism scenarios before (0-6), false information
(7-10), first day with correct announcements (11) and after (12-16); with illness before (0-6),
during (7-10), recovery (11) and after the illness (12-16).
  summary_<scenario>.csv             median, Q1, Q3 of TIR, TAR, TAR250, TBR, TBR54, LBGI and HBGI
                                     per controller and period, and the number of patients meeting
                                     each consensus target (TIR > 70 %, TBR < 4 %, TAR < 25 %)
  summary_base_no_illness_M_periods.csv  base_no_illness with the periods of M1-M6
  analysis_paired_deltas.csv         scenario - reference per patient (same controller and days;
                                     patients that crashed in neither): mean, median, Q1, Q3,
                                     number of patients worse and better (columns d_). The row of
                                     PID-IFB adaptive also holds the double difference (columns
                                     dd_): its change minus the change of PID-IFB nonadaptive for
                                     the same patient, i.e. the part caused by the adaptation
  analysis_crashes.csv               one row per crashed run: day, time and period of the crash
  analysis_crash_counts.csv          crashes per scenario, controller and period
 analysis_median_isf.csv            median s^ (the ISF column of the isf log, dimensionless) of
                                     PID-IFB adaptive per midnight; crashed runs left out
  analysis_median_isf_relative.csv   the same, each patient's ISF divided by its ISF at the first
                                     adaptation midnight (day LEARNING_DAYS)
  analysis_false_info_boluses.csv    one row per false information event and run: time, announced
                                     and eaten g, meal bolus [U] (0 for a meal not announced) and
                                     the bolus of the same controller for the same meal in the
                                     reference scenario (0 for a false meal). An early or late
                                     announcement (M5, M6) gives two rows: the meal not announced
                                     when eaten, and the announcement without a meal; both use the
                                     reference bolus of that meal
  analysis_false_info_bolus_summary.csv  median [Q1, Q3] of those boluses per scenario,
                                     controller, kind of event and day
Meal bolus: insulin delivered from the announcement until BOLUS_WINDOW_MIN after it, from the
"bolus" column of the history; runs whose "bolus" column is zero everywhere (a controller that
delivers all insulin as basal) use the total insulin in that window instead.
Metrics follow the International Consensus on Time in Range (Battelino et al., Diabetes Care 2019):
TIR 70-180, TBR <70 (<54), TAR >180 (>250) mg/dL. LBGI and HBGI are the low and high blood glucose
indices of Kovatchev et al. as computed by simglucose, averaged over the period.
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
from ISF_adaptation_plot import CRASH_MGDL, load, period_rows

# ================================================================ SELECTION
PATIENTS = ALL_PATIENTS
# PATIENTS = ["adult#001"]
# PATIENTS = ["child#001", "adolescent#001", "adult#001"]
SCENARIOS_TO_RUN = ["base_no_illness", "base",                                     # Base 1, Base 2
                    "overestimate_dinner", "false_meal_15", "underestimate_dinner",  # M1-M3
                    "unannounced_dinner", "early_dinner", "late_dinner",             # M4-M6
                    "false_meal_cgm", "overestimate_high",                           # R1, R2
                    "overestimate_all", "underestimate_all"]                         # S1, S2
CASES_TO_RUN = ["illness", "illness_no_adapt", "illness_BB"]
LAMBDA_DAY = 0.3                       # cfg.ISFLambdaDay
CFG_OVERRIDES = {}                     # further cfg fields of PID-IFB (e.g. simulate_false_info_relative.py)
OUTPUT_DIR = SIMGLUCOSE_ROOT / "simglucose_results" / "False_Info_Results"

# ================================================================ SCENARIOS
THESIS_NAME = {"base_no_illness": "Base 1", "base": "Base 2",
               "overestimate_dinner": "M1", "false_meal_15": "M2", "underestimate_dinner": "M3",
               "unannounced_dinner": "M4", "early_dinner": "M5", "late_dinner": "M6",
               "false_meal_cgm": "R1", "overestimate_high": "R2",
               "overestimate_all": "S1", "underestimate_all": "S2"}
FALSE_MEAL_G = 45.0                    # g announced, not eaten (R1)
FALSE_MEAL_RULES = {                   # scenario: false meals entered when the patient sees a high CGM
    "false_meal_cgm": dict(            # R1: "fake carbs" to get more insulin when high
        cgm_min=200.0,                 # mg/dL; CGM at or above this ...
        high_for_h=2.0,                #   ... without a break for at least this long
        days=(ILLNESS_START_DAY, ILLNESS_END_DAY),   # [from, to) day; the illness days (7-10)
        awake=(7.0, 23.0),             # hours of day the patient checks the CGM
        after_meal_h=2.0,              # at least this long after the last eaten meal
        between_h=3.0,                 # at least this long after the previous false meal
    ),
}
OVERESTIMATE_RULES = {                 # scenario: real meals announced too large when the patient is high
    "overestimate_high": dict(         # R2: overestimation to treat the high during the illness
        cgm_above=180.0,               # mg/dL; CGM the patient sees at the meal above this
        days=(ILLNESS_START_DAY, ILLNESS_END_DAY),   # [from, to) day; the illness days (7-10)
        factor=1.5,                    # announced = factor x eaten
    ),
}
NO_ILLNESS_SCENARIOS = {               # scenario: announced = factor x eaten for every meal, no illness
    "base_no_illness": 1.0,            # Base 1: all meals correctly estimated
    "overestimate_all": 1.5,           # S1: overestimation stress test
    "underestimate_all": 0.5,          # S2: underestimation stress test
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
ILLNESS_SCENARIOS = ("base", *FALSE_MEAL_RULES, *OVERESTIMATE_RULES)
SCENARIOS = tuple(THESIS_NAME)
WITHOUT_ILLNESS = (*NO_ILLNESS_SCENARIOS, *MECHANISM_SCENARIOS)      # s(t) = 1 in these
REFERENCE = {s: ("base" if s in (*FALSE_MEAL_RULES, *OVERESTIMATE_RULES) else "base_no_illness")
             for s in SCENARIOS if s != "base_no_illness"}          # base itself vs base_no_illness
# ==========================================================================

RECOVERY_DAYS = 1                      # first day(s) after the illness / false information
LEARNING_DAYS = 6                      # cfg.AdaptationStartDays of adaptiveController780G (default)
BOLUS_WINDOW_MIN = 15                  # meal bolus: insulin from the announcement until this after it
DOSE_BIN_MIN  = 60.0                   # insulin panel: bin length of the dosing bars [min]
DOSE_AXIS_U   = 40.0                   # insulin panel: fixed full-scale of the reversed dosing axis [U]
DOSE_LEGEND_Y = 0.80                   # insulin panel: top of the dosing legend, as a fraction of panel height
CTRL_LEGEND_Y = 0.72                   # top of the controller legend, just below the dosing legend
CTRL_LEGEND_ROWS = 3                   # controller legend: at most this many rows, as few columns as fit
LEGEND_FONTSIZE = 11                   # text size of the legends
ISF_LEGEND_BAND = 0.06                 # estimate panel: empty band below 0, as a fraction of the top, for the legend
TIMING_PAIR_H = 2.0                    # h; announcement and unannounced meal this close: one meal (M5, M6)
PERIODS = {"pre": "before illness", "illness": "during illness", "recovery": "recovery",
           "post": "after illness"}    # table labels with illness
THERAPY_COLUMNS = ["step", "CR", "CF"]
CASE_STYLE = {                         # case: (label, colour); colours as ISF_adaptation_plot.py
    "illness_BB": ("BB controller", "tab:brown"),
    "illness_no_adapt": ("PID-IFB nonadaptive", "tab:purple"),
    "illness": ("PID-IFB adaptive", "black"),
}
TRACE_STYLE = {                        # BGL traces, no transparency; the adaptive run is drawn
    "illness":          dict(lw=1.8, alpha=1.0, zorder=3),   # first and thicker, so it shows as an
    "illness_BB":       dict(lw=1.0, alpha=1.0, zorder=4),   # edge under the two drawn on top of it
    "illness_no_adapt": dict(lw=1.0, alpha=1.0, zorder=5),
}
CONTROLLER = {c: label for c, (label, _) in CASE_STYLE.items()}
TABLE_FONTSIZE = 11                    # text size of the metrics table
TABLE_FONTSIZE = 11                    # text size of the metrics table
ILLNESS_COLOUR, ILLNESS_ALPHA = "tab:red", 0.08          # illness / false information shading
RECOVERY_COLOUR, RECOVERY_ALPHA = "tab:orange", 0.10     # recovery shading
FALSE_INFO_COLOUR = "tab:orange"       # edge of the false information markers
SHOW_MEALS = False                     # True: meal markers on the BGL and the meal bolus panel


# ---------------------------------------------------------------- scenarios
def illness_reduction(kind, reduction):
    """True factor at the illness plateau for scenario kind: 1 (no illness) for WITHOUT_ILLNESS."""
    return 1.0 if kind in WITHOUT_ILLNESS else reduction


def mechanism_info(kind):
    """False information of a mechanism scenario for build_announcements, with hours since the
    start: the entries of MECHANISM_SCENARIOS on each day of FALSE_INFO_DAYS ([] otherwise)."""
    if kind not in MECHANISM_SCENARIOS:
        return []
    return [(k, 24 * d + h, *rest) for d in range(*FALSE_INFO_DAYS)
            for k, h, *rest in MECHANISM_SCENARIOS[kind][0]]


def build_scenario(kind, days, start_day, end_day, reduction):
    """IllnessScenario as ISF_adaptation_validation.build_scenario (mode sensitivity, rat 1) for
    base; otherwise a FalseInfoScenario with the announcements of the scenario."""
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
    raise ValueError(f"unknown scenario {kind}")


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
    eaten) in a saved history."""
    if "CHO_announced" not in hist:
        return np.array([]), np.array([]), np.array([])
    st = (hist["Time"].iloc[1] - hist["Time"].iloc[0]).total_seconds() / 60
    eaten = hist["CHO"].fillna(0) * st                                          # g per sample
    extra = hist["CHO_announced"].fillna(0) * st - eaten
    hours = lambda m: ((hist.loc[m, "Time"] - pd.Timestamp(START)).dt.total_seconds() / 3600).to_numpy()
    return (hours((extra > 1.0) & (eaten < 1.0)), hours((extra > 1.0) & (eaten >= 1.0)),
            hours((extra < -1.0) & (eaten >= 1.0)))


def announcement_table(hist):
    """One row per sample with a meal announced or eaten: index, day, hour, announced_g,
    eaten_g, kind and bolus_U (meal bolus, see the docstring; NaN if nothing was announced).
    kind: "as eaten", "announced, not eaten" (false meal, or early / late announcement),
    "overestimated", "underestimated" or "not announced" (eaten without announcement)."""
    cols = ["index", "day", "hour", "announced_g", "eaten_g", "kind", "bolus_U"]
    if "CHO_announced" not in hist:
        return pd.DataFrame(columns=cols)
    st = (hist["Time"].iloc[1] - hist["Time"].iloc[0]).total_seconds() / 60
    ann = hist["CHO_announced"].fillna(0).to_numpy(float) * st
    eaten = hist["CHO"].fillna(0).to_numpy(float) * st
    use_bolus = "bolus" in hist and (hist["bolus"].fillna(0) > 0).any()
    rate = hist["bolus" if use_bolus else "insulin"].fillna(0).to_numpy(float)    # U/min
    n = int(round(BOLUS_WINDOW_MIN / st))
    day = ((hist["Time"] - pd.Timestamp(START)).dt.total_seconds() / 86400).to_numpy()
    rows = []
    for i in np.flatnonzero((ann > 1.0) | (eaten > 1.0)):
        a, e = ann[i], eaten[i]
        kind = ("as eaten" if abs(a - e) <= 1.0 else "announced, not eaten" if e <= 1.0 else
                "not announced" if a <= 1.0 else "overestimated" if a > e else "underestimated")
        bolus = rate[i:i + n + 1].sum() * st if a > 1.0 else np.nan
        rows.append([i, day[i], day[i] * 24, round(a, 1), round(e, 1), kind, bolus])
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------- simulation
def simulate(kind, patients, cases, args, out_dir):
    from simglucose.actuator.pump import InsulinPump
    from simglucose.controller.basal_bolus_ctrller import BBController
    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.simulation.env import T1DSimEnv

    todo = [(p, c) for p in patients for c in cases
            if not (out_dir / p / f"{p}{CASES[c]}_isf.csv").exists()]     # saved runs are kept
    if len(todo) < len(patients) * len(cases):
        print(f"[{kind}] {len(patients) * len(cases) - len(todo)} runs already saved, "
              f"{len(todo)} to simulate (--overwrite to simulate all again)")
    if not todo:
        return None
    need_matlab = any(c != "illness_BB" for _, c in todo)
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
        "scenario": kind, "thesis_name": THESIS_NAME[kind], "reference": REFERENCE.get(kind),
        "days": args.days, "illness_start_day": args.illness_start,
        "illness_end_day": args.illness_end, "reduction": illness_reduction(kind, args.reduction),
        "rat_multiplier": 1.0, "illness": kind not in WITHOUT_ILLNESS,
        "announce_factor": NO_ILLNESS_SCENARIOS.get(kind),
        "ramp_fraction": RAMP_FRACTION, "mode": "sensitivity", "seed": args.seed, "meals": MEALS,
        "false_meal_rule": FALSE_MEAL_RULES.get(kind),
        "overestimate_rule": OVERESTIMATE_RULES.get(kind),
        "false_info": mechanism_info(kind) or None,
        "false_info_days": list(FALSE_INFO_DAYS) if kind in MECHANISM_SCENARIOS else None,
        "false_info_text": MECHANISM_SCENARIOS[kind][1] if kind in MECHANISM_SCENARIOS else None,
        "isf_lambda_day": LAMBDA_DAY,
        "cfg_overrides": {"ISFLambdaDay": LAMBDA_DAY, **CFG_OVERRIDES},
        "patients": sorted(set(old.get("patients", [])) | set(patients)),
        "cases": sorted(set(old.get("cases", [])) | set(cases)),
        "run_at": datetime.now().isoformat(timespec="seconds"),
    }
    for k in ("days", "illness_start_day", "illness_end_day", "reduction", "seed", "isf_lambda_day",
            "false_meal_rule", "overestimate_rule", "false_info", "cfg_overrides"):
        if k in old and old[k] != json.loads(json.dumps(meta[k])):
            raise ValueError(f"{mpath} was made with {k} = {old[k]}, this run has {meta[k]}; "
                             "use the same settings, --overwrite or another --out-dir")
    if need_matlab and old.get("controller_commit") not in (None, source.get("commit")):
        raise ValueError(f"{mpath} was made with controller {old['controller_commit'][:7]}, "
                         f"this run uses {source.get('commit', '?')[:7]}; use --overwrite or another --out-dir")
    if need_matlab:
        meta.update({"controller_repo": repo_url, **{f"controller_{k}": v for k, v in source.items()}})
    else:                                                  # keep the controller info of earlier PID-IFB runs
        meta.update({k: v for k, v in old.items() if k.startswith("controller_")})
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    started = time.perf_counter()
    if need_matlab:
        engine = start_engine(args.backend, str(repo))
    try:
        for patient, case in todo:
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
                                          cfg_overrides=meta["cfg_overrides"])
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
            if case != "illness_BB":                        # CF and CR used for the doses, per change
                ther = state_array(ctrl.controller_state(), "therapyLog")
                if ther is not None:                        # controllers from before the therapy log: none
                    pd.DataFrame(ther.reshape(-1, len(THERAPY_COLUMNS)), columns=THERAPY_COLUMNS
                                 ).to_csv(patient_dir / f"{name}_therapy.csv", index=False)
            isf = np.zeros((0, len(ISF_COLUMNS)))           # no midnight update: empty log
            if case == "illness":
                isf = state_array(ctrl.controller_state(), "isfLog")
                if isf is None:
                    raise RuntimeError("The controller state has no 'isfLog'. Apply "
                                       "AdaptiveMatlab/patches/0001-isfLog-compact-state.patch to "
                                       "AdaptiveControllerMatLab (branch IFB) and run again.")
            # written last: its existence marks a finished run (skipped next time)
            pd.DataFrame(isf.reshape(-1, len(ISF_COLUMNS)), columns=ISF_COLUMNS
                         ).to_csv(patient_dir / f"{name}_isf.csv", index=False)
    finally:
        if engine is not None:
            engine.close()
    meta["duration_seconds"] = round(time.perf_counter() - started, 1)
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ---------------------------------------------------------------- figure
def shade(a, meta, legend=True):
    """Illness or false information days and the day after them, as in the table."""
    d0, d1 = meta["illness_start_day"], meta["illness_end_day"]
    lab = lambda text: text if legend else None
    if meta.get("illness", True):
        a.axvspan(d0, d1, color=ILLNESS_COLOUR, alpha=ILLNESS_ALPHA, lw=0, label=lab("illness"))
        a.axvspan(d1, d1 + RECOVERY_DAYS, color=RECOVERY_COLOUR, alpha=RECOVERY_ALPHA, lw=0,
                  label=lab("recovery"))
    elif meta.get("false_info_days"):
        f0, f1 = meta["false_info_days"]
        a.axvspan(f0, f1, color=ILLNESS_COLOUR, alpha=ILLNESS_ALPHA, lw=0, label=lab("false information"))
        a.axvspan(f1, f1 + RECOVERY_DAYS, color=RECOVERY_COLOUR, alpha=RECOVERY_ALPHA, lw=0,
                  label=lab("first day with correct announcements"))
    a.grid(alpha=0.3)


def metrics_table(ax, metrics, meta=None):
    """Rows: period x case; columns period, controller, TIR, TBR, TAR, LBGI, HBGI (and the number
    of false and overestimated meals in R1 and R2)."""
    cols = ["period", "controller", "TIR 70-180 [%]", "TBR <70 [%]", "TAR >180 [%]",
            "hypo risk\nLBGI [-]", "hyper risk\nHBGI [-]"]
    meta = meta or {}
    ill = meta.get("illness", True)
    counts = [] if meta.get("announce_factor") or meta.get("false_info") else \
        [(c, name) for c, name in (("n_false_meals", "false meals"), ("n_overestimated", "overest. meals"))
         if c in metrics and metrics[c].sum() > 0]
    cols += [name for _, name in counts]
    n_num = len(cols) - 2
    widths = [0.10, 0.24] + [0.66 / n_num] * n_num
    cells, colours, groups = [], [], []
    periods = list(PERIODS)
    illness_rgb = ILLNESS_ALPHA * np.array(matplotlib.colors.to_rgb(ILLNESS_COLOUR)) + (1 - ILLNESS_ALPHA)
    recovery_rgb = RECOVERY_ALPHA * np.array(matplotlib.colors.to_rgb(RECOVERY_COLOUR)) + (1 - RECOVERY_ALPHA)
    d0, d1, dn = meta.get("illness_start_day", 7), meta.get("illness_end_day", 11), meta.get("days", 17)
    d2 = d1 + RECOVERY_DAYS
    names = PERIODS if ill else {"pre": f"days 0-{d0 - 1:g}", "illness": f"days {d0:g}-{d1 - 1:g}",
                                 "recovery": (f"day {d1:g}" if d2 - d1 == 1 else f"days {d1:g}-{d2 - 1:g}"),
                                 "post": f"days {d2:g}-{dn - 1:g}"}
    for g, (period, pname) in enumerate(names.items()):
        first = True
        for case, (label, colour) in CASE_STYLE.items():
            r = metrics[(metrics["period"] == period) & (metrics["case"] == case)]
            if not len(r):
                continue
            r = r.iloc[0]
            cells.append([pname if first else "", label + (" *" if r["crashed"] else ""),
                          f"{r['TIR70_180']:.1f}", f"{r['TBR70']:.1f}", f"{r['TAR180']:.1f}",
                          f"{r.get('mean_LBGI', np.nan):.2f}", f"{r.get('mean_HBGI', np.nan):.2f}"]
                         + [f"{int(r[c]):d}" for c, _ in counts])
            colours.append(colour)
            groups.append(g)
            first = False
    ax.axis("off")
    if not cells:
        return
    tab = ax.table(cellText=cells, colLabels=cols, colWidths=widths, cellLoc="center", bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(TABLE_FONTSIZE)
    for j in range(len(cols)):
        tab[0, j].set_facecolor("#e6e6e6")
        tab[0, j].get_text().set_fontweight("bold")
        tab[0, j].set_height(tab[0, j].get_height() * 1.8)
    for i, (colour, g) in enumerate(zip(colours, groups), start=1):
        tab[i, 0].get_text().set_fontweight("bold")
        tab[i, 1].get_text().set_color(colour)
        tab[i, 1].get_text().set_ha("left")
        tab[i, 1].PAD = 0.03
        if (ill or meta.get("false_info")) and periods[g] in ("illness", "recovery"):
            for j in range(len(cols)):
                tab[i, j].set_facecolor(illness_rgb if periods[g] == "illness" else recovery_rgb)
    if metrics["crashed"].any():
        ax.text(0.0, -0.06, "* BGL < 10 mg/dL reached; samples after it are excluded",
                transform=ax.transAxes, fontsize=TABLE_FONTSIZE - 2, va="top")



def plot_isf_used(ax, patient, truth, runs, meta, out_dir):
    """Left axis: the estimate s^ of PID-IFB adaptive (the s^ applied from each midnight and the
    daily estimates, as logged). Right axis: the true relative insulin sensitivity s(t), scaled so
    that s = 1 lies at s^_pre (mean daily estimate before the illness / false information) and
    both axes share the zero, so that equal heights are equal relative changes. An empty band of
    ISF_LEGEND_BAND x the top is kept below 0 for the legend. Returns the right axis (None if
    there is no estimate to scale by; s(t) is then drawn on ax)."""
    ax.axvspan(0, LEARNING_DAYS, color="0.85", alpha=0.5, lw=0,
               label=f"learning period (days 0-{LEARNING_DAYS - 1})")
    isf = runs["illness"][2] if "illness" in runs else None
    d0 = meta["illness_start_day"]
    pre = (isf[isf["day"] <= d0 + 1e-9]["ISF_day"]     # estimates of days 0 to d0-1 (made at midnights 1 to d0)
           if isf is not None and len(isf) else None)
    if pre is None or not len(pre):                   # no estimate: s(t) alone, as before
        ax.plot(truth["day"], truth["s_true"], color="tab:red", lw=2, label=r"true $s(t)$")
        ax.set_ylabel("relative insulin sensitivity [-]")
        return None
    s_pre = float(pre.mean())
    absolute = meta.get("cfg_overrides", {}).get("ISFAdaptTherapyRef") == "init"   # option B
    days = np.r_[0.0, isf["day"], meta["days"]]       # applied from the midnight at the start of the day
    used = np.r_[1.0, isf["ISF"], isf["ISF"].iloc[-1]]
    label = (r"$\hat{s}$ used for the doses (left axis)" if absolute else
             r"$\hat{s}$ used by the adaptive controller")
    ax.step(days, used, where="post", color="tab:blue", lw=2, label=label)
    ax.plot(isf["day"] - 0.5, isf["ISF_day"], "o", color="tab:orange", ms=5,
            label=r"daily estimate $\hat{s}_d$, at the middle of the day it describes")
    top = 1.12 * max(float(isf["ISF_day"].max()), float(isf["ISF"].max()), 1.0)
    bottom = -ISF_LEGEND_BAND * top                   # empty band under the data, for the legend
    ax.set_ylim(bottom, top)
    ax.set_yticks(np.arange(0, top + 1e-9, 0.5))      # no ticks in the legend band
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_ylabel(r"estimate $\hat{s}$")
    right = ax.twinx()                                # common zero; s = 1 at s^_pre
    right.set_ylim(bottom / s_pre, top / s_pre)       # same scaling, so 0 stays at the same height
    right.set_yticks(np.arange(0, top / s_pre + 1e-9, 0.2))
    right.plot(truth["day"], truth["s_true"], color="tab:red", lw=2,
               label=r"true relative insulin sensitivity $s(t)$ (right axis)")
    right.set_ylabel(r"true relative insulin sensitivity $s$", color="tab:red")
    right.tick_params(axis="y", colors="tab:red")
    right.spines["right"].set_color("tab:red")
    return right

def plot_boluses(ax, runs, meta):
    """Meal boluses per controller: thin stems for meals announced as eaten, thick stems with a
    star for the boluses given for false information, x for meals eaten without announcement."""
    offset = dict(zip(CASE_STYLE, (-0.07, 0.0, 0.07)))   # days; so that the controllers do not overlap
    for case, (label, colour) in CASE_STYLE.items():
        if case not in runs:
            continue
        t = announcement_table(runs[case][0])
        b = t[t["announced_g"] > 1.0]
        ok, false = b[b["kind"] == "as eaten"], b[b["kind"] != "as eaten"]
        ax.vlines(ok["day"] + offset[case], 0, ok["bolus_U"], color=colour, lw=0.8, alpha=0.5)
        ax.vlines(false["day"] + offset[case], 0, false["bolus_U"], color=colour, lw=2.0)
        if len(false):
            ax.plot(false["day"] + offset[case], false["bolus_U"], "*", ms=10, mfc=colour,
                    mec=FALSE_INFO_COLOUR, mew=1.2, ls="none", label=f"{label}: bolus for false information")
        missed = t[t["kind"] == "not announced"]
        if case == next(c for c in CASE_STYLE if c in runs) and len(missed):   # same in every run
            ax.plot(missed["day"], np.zeros(len(missed)), "x", color=FALSE_INFO_COLOUR, ms=8, mew=2,
                    ls="none", label="meal eaten, not announced (no meal bolus)")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("meal bolus [U]")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=10, ncol=2)


def plot_patient(patient, kind, runs, metrics, meta, out_dir):
    if SHOW_MEALS:
        fig, ax = plt.subplots(4, 1, figsize=(13, 16.3),
                               gridspec_kw={"height_ratios": [1.3, 0.7, 1, 1.4]})
    else:                                              # no meal bolus panel: ax[1] is not drawn
        fig, axs = plt.subplots(3, 1, figsize=(13, 14), gridspec_kw={"height_ratios": [1.3, 1, 1.4]})
        ax = [axs[0], None, axs[1], axs[2]]
    for a in (a for a in ax[1:3] if a is not None):
        a.sharex(ax[0])
    for i, a in enumerate(ax[:3]):
        if a is not None:
            shade(a, meta, legend=i != 1)              # the bolus panel: markers only in its legend
    for case in ("illness", "illness_BB", "illness_no_adapt"):   # adaptive first: underneath the others
        if case in runs:
            label, colour = CASE_STYLE[case]
            h = runs[case][0]
            ax[0].plot(h["day"], h["BG"], color=colour, label=label, **TRACE_STYLE[case])
            t = announcement_table(h)
            false = t[(t["announced_g"] > 1.0) & (t["kind"] != "as eaten")]
            if SHOW_MEALS and len(false) and not meta.get("announce_factor"):   # stress tests: every meal, no stars
                ax[0].plot(false["day"], h["BG"].to_numpy()[false["index"].to_numpy(int)], "*", ms=11,
                           mfc=colour, mec=FALSE_INFO_COLOUR, mew=1.2, ls="none", zorder=6,
                           label=f"{label}: meal bolus for false information ({len(false)})")
            missed = t[t["kind"] == "not announced"]
            if SHOW_MEALS and len(missed) and not meta.get("announce_factor"):
                ax[0].plot(missed["day"], h["BG"].to_numpy()[missed["index"].to_numpy(int)], "X", ms=9,
                           mfc=colour, mec=FALSE_INFO_COLOUR, mew=1.0, ls="none", zorder=6,
                           label=f"{label}: meal eaten, not announced ({len(missed)})")
    for y in (70, 180):
        ax[0].axhline(y, color="tab:green", ls="--", lw=0.8)
    ax[0].set_ylabel("BGL [mg/dL]")
    axd = None                                          # dosing axis; stays None if there is no adaptive run
    # ---- insulin dosing of the adaptive controller, hanging from the top on a fixed axis ----
    if "illness" in runs:
        hd    = runs["illness"][0]
        st    = (hd["Time"].iloc[1] - hd["Time"].iloc[0]).total_seconds() / 60
        basal = hd["basal"].fillna(0).to_numpy(float) * st                  # U/min -> U per sample
        bolus = hd["bolus"].fillna(0).to_numpy(float) * st
        ann   = hd["CHO_announced"].fillna(0).to_numpy(float) if "CHO_announced" in hd else np.zeros(len(hd))
        dd    = hd["day"].to_numpy(float)
        win   = int(round(BOLUS_WINDOW_MIN / st))
        near  = np.zeros(len(hd), bool)                                     # within BOLUS_WINDOW_MIN of an announcement
        for i in np.flatnonzero(ann > 0):
            near[i:i + win + 1] = True
        bw    = DOSE_BIN_MIN / 1440.0                                       # bar width in days
        b     = np.floor(dd / bw).astype(int)                               # bin index, from the start of day 0
        nb    = int(b.max()) + 1
        ba    = np.bincount(b, basal, nb)                                   # U per bin, basal
        me    = np.bincount(b, np.where(near, bolus, 0.0), nb)              # U per bin, meal boluses
        co    = np.bincount(b, np.where(near, 0.0, bolus), nb)              # U per bin, corrections
        xb    = (np.arange(nb) + 0.5) * bw                                  # bar centres [day]

        gmin = min(runs[c][0]["BG"].min() for c in runs)
        gmax = max(runs[c][0]["BG"].max() for c in runs)
        ax[0].set_ylim(max(0.0, gmin - 5), gmax / 0.72)     # glucose in the bottom ~72 %, top ~28 % free

        axd = ax[0].twinx()
        kw  = dict(width=bw, align="center", linewidth=0)                   # tiled bars: no edge, no gap
        axd.bar(xb, ba,                 color="tab:blue",  label="basal",       zorder=2, **kw)
        axd.bar(xb, co, bottom=ba,      color="goldenrod", label="correction",  zorder=3, **kw)
        axd.bar(xb, me, bottom=ba + co, color="tab:red",   label="meal bolus",  zorder=4, **kw)
        mt  = announcement_table(hd)
        bad = mt[(mt["announced_g"] > 1.0) & (mt["kind"] != "as eaten")]    # bolus given for false information
        if len(bad) and not meta.get("announce_factor"):                    # stress tests: every meal, no markers
            ib = np.floor(bad["day"].to_numpy(float) / bw).astype(int)
            axd.plot(xb[ib], (ba + co + me)[ib], marker="o", ms=8, ls="none",
                     mfc="none", mec=FALSE_INFO_COLOUR, mew=1.6, zorder=6,
                     label=f"meal bolus for false information ({len(bad)})")
        axd.set_ylim(DOSE_AXIS_U, 0)                        # 0 at the top: dosing hangs down, fixed scale
        axd.set_ylabel(f"insulin per {DOSE_BIN_MIN:g} min [U] for PID-IFB adaptive")
        dose_leg = axd.legend(loc="upper left", bbox_to_anchor=(0.0, DOSE_LEGEND_Y),
                              fontsize=LEGEND_FONTSIZE, ncol=3, framealpha=0.9, borderaxespad=0.0)
        axd.add_artist(dose_leg)                            # kept when the controller legend is added below
    title = f"{THESIS_NAME.get(kind, kind)}: " + ("illness" if meta.get("illness", True) else "no illness")
    if meta.get("announce_factor") not in (None, 1.0):
        title += f", every meal announced {meta['announce_factor']:g} x what is eaten"
    elif meta.get("announce_factor") == 1.0:
        title += ", every meal announced as eaten"
    if meta.get("false_info_text"):
        f0, f1 = meta["false_info_days"]
        title += f", {meta['false_info_text']} on days {f0:g}-{f1 - 1:g}"
    elif meta.get("false_meal_rule"):
        r = meta["false_meal_rule"]
        title += (f", {FALSE_MEAL_G:g} g false meals when CGM \u2265 {r['cgm_min']:g} mg/dL for "
                  f"\u2265 {r['high_for_h']:g} h (days {r['days'][0]:g}-{r['days'][1] - 1:g}, "
                  f"{r['awake'][0]:02.0f}-{r['awake'][1]:02.0f} h, \u2265 {r['between_h']:g} h apart)")
    elif meta.get("overestimate_rule"):
        r = meta["overestimate_rule"]
        title += (f", meals announced {r['factor']:g} x when CGM > {r['cgm_above']:g} mg/dL "
                  f"(days {r['days'][0]:g}-{r['days'][1] - 1:g})")
    ax[0].set_title(f"{patient} - {title}")
    hc, lc = ax[0].get_legend_handles_labels()          # controllers: on the dosing axis, above the bars
    rank = {CASE_STYLE[c][0]: i for i, c in enumerate(CASE_STYLE)}      # legend order independent of
    o = sorted(range(len(lc)), key=lambda i: (rank.get(lc[i], len(rank)), i))   # the draw order
    hc, lc = [hc[i] for i in o], [lc[i] for i in o]
    ncol = max(1, -(-len(lc) // CTRL_LEGEND_ROWS))      # as few columns as fit in CTRL_LEGEND_ROWS rows
    (axd if axd is not None else ax[0]).legend(hc, lc, loc="upper left",
                                               bbox_to_anchor=(0.0, CTRL_LEGEND_Y),
                                               fontsize=LEGEND_FONTSIZE, ncol=ncol,
                                               framealpha=0.9, borderaxespad=0.0)

    if SHOW_MEALS:
        plot_boluses(ax[1], runs, meta)
    truth = next(iter(runs.values()))[1]
    right = plot_isf_used(ax[2], patient, truth, runs, meta, out_dir)
    ax[2].set_xlabel("day")
    ax[2].set_xlim(0, meta["days"])
    handles, labels = ax[2].get_legend_handles_labels()
    if right is not None:                              # s(t) is on the right axis
        handles, labels = handles + right.get_legend_handles_labels()[0], labels + right.get_legend_handles_labels()[1]
    (right if right is not None else ax[2]).legend(handles, labels, loc="lower left",
                                                   fontsize=LEGEND_FONTSIZE, ncol=1,
                                                   framealpha=0.9)        # in the band below 0
    for a in (a for a in ax[:2] if a is not None):
        plt.setp(a.get_xticklabels(), visible=False)

    metrics_table(ax[3], metrics, meta)
    fig.tight_layout()
    fig.savefig(out_dir / f"{patient}_{kind}.png", dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------- per scenario
def analyze(kind, patients, out_dir):
    """Figure per patient and metrics_<kind>_all_patients.csv."""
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
        for r in prows:                                   # false / over- / underestimated meals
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


# ---------------------------------------------------------------- analysis of all scenarios
METRICS = {"TIR": "TIR", "TAR180": "TAR", "TAR250": "TAR250", "TBR70": "TBR", "TBR54": "TBR54",
           "LBGI": "LBGI_hypo_risk", "HBGI": "HBGI_hyper_risk"}     # key: column label in the CSVs
HIGHER_IS_BETTER = {"TIR"}
TARGETS = {"n_TIR_above_70": ("TIR", ">", 70.0),       # consensus targets (Battelino et al. 2019)
           "n_TBR_below_4": ("TBR70", "<", 4.0),
           "n_TAR_below_25": ("TAR180", "<", 25.0)}


def period_sets(meta):
    """Periods {label: (first day, last day + 1)} of the summaries, by kind of scenario."""
    d0, d1, dn = int(meta["illness_start_day"]), int(meta["illness_end_day"]), int(meta["days"])
    d2 = d1 + RECOVERY_DAYS
    rec = f"day {d1}" if RECOVERY_DAYS == 1 else f"days {d1}-{d2 - 1}"
    return {
        "no_illness": {f"learning (days 0-{LEARNING_DAYS - 1})": (0, LEARNING_DAYS),
                       f"adaptation active (days {LEARNING_DAYS}-{dn - 1})": (LEARNING_DAYS, dn)},
        "mechanism": {f"before false information (days 0-{d0 - 1})": (0, d0),
                      f"false information (days {d0}-{d1 - 1})": (d0, d1),
                      f"first day with correct announcements ({rec})": (d1, d2),
                      f"after false information (days {d2}-{dn - 1})": (d2, dn)},
        "illness": {f"before illness (days 0-{d0 - 1})": (0, d0),
                    f"during illness (days {d0}-{d1 - 1})": (d0, d1),
                    f"recovery ({rec})": (d1, d2),
                    f"after illness (days {d2}-{dn - 1})": (d2, dn)},
    }


def periods_of(kind, meta):
    sets = period_sets(meta)
    return sets["no_illness" if kind in NO_ILLNESS_SCENARIOS else
                "mechanism" if kind in MECHANISM_SCENARIOS else "illness"]


def run_metrics(hist, ranges):
    """Metrics per day range (a, b) of one run (samples after each control step)."""
    h = hist.iloc[1:]
    bg = h["BG"].to_numpy(float)
    out = {}
    for a, b in ranges:
        x, w = bg[a * SPD:b * SPD], h.iloc[a * SPD:b * SPD]
        out[(a, b)] = {"TIR": 100 * np.mean((x >= 70) & (x <= 180)),
                       "TAR180": 100 * np.mean(x > 180), "TAR250": 100 * np.mean(x > 250),
                       "TBR70": 100 * np.mean(x < 70), "TBR54": 100 * np.mean(x < 54),
                       "LBGI": w["LBGI"].mean(), "HBGI": w["HBGI"].mean()}
    return out


def collect(base_dir, scenarios):
    """Per run and day range: metrics (long table), crashes, false information boluses, ISF."""
    rows, crashes, boluses, isf, metas, hists = [], [], [], {}, {}, {}
    for s in scenarios:
        sdir = base_dir / s / f"lambda_{LAMBDA_DAY}"
        if not (sdir / "metadata.json").exists():
            continue
        meta = metas[s] = json.loads((sdir / "metadata.json").read_text(encoding="utf-8"))
        sets = period_sets(meta)
        ranges = sorted({r for ps in sets.values() for r in ps.values()})
        own = periods_of(s, meta)
        for pdir in sorted(p for p in sdir.iterdir() if p.is_dir() and "#" in p.name):
            p = pdir.name
            for c in CASE_STYLE:
                path = pdir / f"{p}{CASES[c]}.csv"
                if not (pdir / f"{p}{CASES[c]}_isf.csv").exists():
                    continue
                hist = pd.read_csv(path, parse_dates=["Time"])
                hists[(s, c, p)] = hist
                bg = hist["BG"].to_numpy(float)[1:]
                below = np.flatnonzero(bg < CRASH_MGDL)
                crashed = bool(len(below))
                if crashed:
                    day = (below[0] + 1) / SPD
                    crashes.append({"scenario": s, "name": THESIS_NAME[s], "controller": CONTROLLER[c],
                                    "patient": p, "crash_day": int(day),
                                    "crash_time": str(hist["Time"].iloc[below[0] + 1])[11:16],
                                    "crash_period": next((n for n, (a, b) in own.items() if a <= day < b), "")})
                for (a, b), m in run_metrics(hist, ranges).items():
                    rows.append({"scenario": s, "case": c, "patient": p, "a": a, "b": b,
                                 "crashed": crashed, **m})
                if c == "illness" and not crashed:      # crashed runs are left out of the medians
                    d = pd.read_csv(pdir / f"{p}_isf.csv")
                    if len(d):
                        d["day"] = ((d["step"] - 1) / SPD).round().astype(int)
                        isf.setdefault(s, []).append(d.set_index("day")["ISF"].rename(p))
    runs = pd.DataFrame(rows)

    for (s, c, p), hist in hists.items():               # false information boluses vs the reference
        t = announcement_table(hist)
        t = t[t["kind"] != "as eaten"]
        if not len(t):
            continue
        r = REFERENCE.get(s)
        ref = announcement_table(hists[(r, c, p)]).set_index("index") if (r, c, p) in hists else None
        missed = t.loc[t["kind"] == "not announced", "index"].to_numpy(int)   # meals eaten, not announced
        for _, e in t.iterrows():
            # sample of the eaten meal the event belongs to: an announcement without a meal within
            # TIMING_PAIR_H of an unannounced meal is that meal announced early or late (M5, M6)
            i = int(e["index"])
            near = missed[np.abs(missed - i) <= TIMING_PAIR_H * 60 / SAMPLE_MIN]
            if e["kind"] == "announced, not eaten" and len(near):
                i = int(near[np.argmin(np.abs(near - i))])
            bolus = 0.0 if e["kind"] == "not announced" else e["bolus_U"]
            ref_bolus = np.nan
            if ref is not None:                         # bolus of the reference run for that meal
                ref_bolus = float(ref.loc[i, "bolus_U"]) if i in ref.index else 0.0
                ref_bolus = 0.0 if np.isnan(ref_bolus) else ref_bolus
            boluses.append({"scenario": s, "name": THESIS_NAME[s], "reference": r,
                            "controller": CONTROLLER[c], "patient": p, "day": int(e["day"]),
                            "time": f"{int(e['hour'] % 24):02d}:{round(e['hour'] % 1 * 60):02d}",
                            "kind": e["kind"], "announced_g": e["announced_g"], "eaten_g": e["eaten_g"],
                            "bolus_U": round(bolus, 3),
                            "reference_bolus_U": round(ref_bolus, 3),
                            "extra_bolus_U": round(bolus - ref_bolus, 3)})
    return runs, metas, pd.DataFrame(crashes), pd.DataFrame(boluses), isf


def summary(runs, s, periods):
    rows = []
    for c in CASE_STYLE:
        r = runs[(runs["scenario"] == s) & (runs["case"] == c)]
        if not len(r):
            continue
        n_crashed = r[r["crashed"]]["patient"].nunique()
        for name, (a, b) in periods.items():
            ok = r[(r["a"] == a) & (r["b"] == b) & ~r["crashed"]]
            row = {"scenario": s, "name": THESIS_NAME[s], "controller": CONTROLLER[c], "period": name,
                   "n_patients": len(ok), "n_crashed": n_crashed}
            for k, label in METRICS.items():
                row[f"median_{label}"] = round(ok[k].median(), 2)
                row[f"q1_{label}"] = round(ok[k].quantile(0.25), 2)
                row[f"q3_{label}"] = round(ok[k].quantile(0.75), 2)
            for col, (k, op, limit) in TARGETS.items():     # patients (of n_patients) meeting the target
                row[col] = int((ok[k] > limit).sum() if op == ">" else (ok[k] < limit).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def paired_deltas(runs, metas):
    """Scenario - reference per patient, same controller and days, patients crashed in neither.
    The periods before any false information or illness are left out (identical by design),
    except in the stress tests, where the false information starts on day 0.
    The row of PID-IFB adaptive also carries the double difference (columns dd_): its own change
    minus the change of PID-IFB nonadaptive for the same patient, period and metric, over the
    patients that crashed in none of the four runs. Since the two configurations differ only in
    the adaptation, this is the part of the effect of the false information that the adaptation
    itself causes, while the d_ columns also contain what the false information does to a
    controller that does not adapt."""
    out = []
    for s, r in REFERENCE.items():
        if s not in metas or r not in metas:
            continue
        periods = periods_of(s, metas[s])
        if s not in NO_ILLNESS_SCENARIOS:
            periods = dict(list(periods.items())[1:])
        for name, (a, b) in periods.items():
            deltas, rows = {}, {}
            for c in CASE_STYLE:
                sel = lambda k: runs[(runs["scenario"] == k) & (runs["case"] == c) & (runs["a"] == a)
                                     & (runs["b"] == b) & ~runs["crashed"]].set_index("patient")
                x, y = sel(s), sel(r)
                idx = x.index.intersection(y.index)
                if not len(idx):
                    continue
                d = x.loc[idx, list(METRICS)] - y.loc[idx, list(METRICS)]
                row = {"scenario": s, "name": THESIS_NAME[s], "reference": r, "period": name,
                       "controller": CONTROLLER[c], "n_patients": len(idx)}
                for k, label in METRICS.items():
                    better = d[k] > 0 if k in HIGHER_IS_BETTER else d[k] < 0
                    worse = d[k] < 0 if k in HIGHER_IS_BETTER else d[k] > 0
                    row[f"mean_d_{label}"] = round(d[k].mean(), 2)
                    row[f"median_d_{label}"] = round(d[k].median(), 2)
                    row[f"q1_d_{label}"] = round(d[k].quantile(0.25), 2)
                    row[f"q3_d_{label}"] = round(d[k].quantile(0.75), 2)
                    row[f"n_worse_{label}"] = int(worse.sum())
                    row[f"n_better_{label}"] = int(better.sum())
                deltas[c], rows[c] = d, row
                out.append(row)
            if "illness" in deltas and "illness_no_adapt" in deltas:   # caused by the adaptation alone
                both = deltas["illness"].index.intersection(deltas["illness_no_adapt"].index)
                if len(both):
                    dd = deltas["illness"].loc[both] - deltas["illness_no_adapt"].loc[both]
                    row = rows["illness"]
                    row["n_patients_dd"] = len(both)
                    for k, label in METRICS.items():
                        better = dd[k] > 0 if k in HIGHER_IS_BETTER else dd[k] < 0
                        worse = dd[k] < 0 if k in HIGHER_IS_BETTER else dd[k] > 0
                        row[f"median_dd_{label}"] = round(dd[k].median(), 2)
                        row[f"q1_dd_{label}"] = round(dd[k].quantile(0.25), 2)
                        row[f"q3_dd_{label}"] = round(dd[k].quantile(0.75), 2)
                        row[f"n_worse_dd_{label}"] = int(worse.sum())
                        row[f"n_better_dd_{label}"] = int(better.sum())
    return pd.DataFrame(out)

def analyze_all(base_dir, scenarios=SCENARIOS):
    """The analysis CSVs (docstring, ANALYSIS) of all scenarios with results in base_dir."""
    runs, metas, crashes, boluses, isf = collect(base_dir, scenarios)
    if not len(runs):
        print(f"no results in {base_dir}")
        return
    pd.set_option("display.width", 200)
    for s in metas:                                     # 1) summaries
        table = summary(runs, s, periods_of(s, metas[s]))
        if not len(table):                              # no finished runs (yet)
            continue
        table.to_csv(base_dir / f"summary_{s}.csv", index=False)
        print(f"\n{THESIS_NAME[s]} ({s})")
        print(table[["controller", "period", "n_patients", "n_crashed", "median_TIR", "median_TAR",
                     "median_TBR", "median_LBGI_hypo_risk", "median_HBGI_hyper_risk", *TARGETS]
                    ].to_string(index=False))
    if "base_no_illness" in metas:                      # Base 1 as reference for M1-M6
        summary(runs, "base_no_illness", period_sets(metas["base_no_illness"])["mechanism"]
                ).to_csv(base_dir / "summary_base_no_illness_M_periods.csv", index=False)

    deltas = paired_deltas(runs, metas)                 # 2) paired differences
    if len(deltas):
        deltas.to_csv(base_dir / "analysis_paired_deltas.csv", index=False)
        print("\npaired differences (scenario - reference), TIR:")
        print(deltas[["name", "period", "controller", "n_patients", "median_d_TIR", "q1_d_TIR",
                      "q3_d_TIR", "n_worse_TIR", "n_better_TIR"]].to_string(index=False))
        dd = deltas[deltas["median_dd_TIR"].notna()] if "median_dd_TIR" in deltas else deltas.iloc[:0]
        if len(dd):
            print("\ncaused by the adaptation (adaptive - nonadaptive of the differences above):")
            print(dd[["name", "period", "n_patients_dd", "median_dd_TIR", "n_worse_dd_TIR",
                      "median_dd_TBR", "n_worse_dd_TBR"]].to_string(index=False))

    crash_cols = ["scenario", "name", "controller", "patient", "crash_day", "crash_time", "crash_period"]
    crashes = crashes if len(crashes) else pd.DataFrame(columns=crash_cols)   # 3) crashes
    crashes.to_csv(base_dir / "analysis_crashes.csv", index=False)
    counts = crashes.groupby(["scenario", "name", "controller", "crash_period"]).size().rename("n_crashed")
    counts.reset_index().to_csv(base_dir / "analysis_crash_counts.csv", index=False)
    print(f"\ncrashes (BGL < {CRASH_MGDL:g} mg/dL):")
    print(crashes.to_string(index=False) if len(crashes) else "none")

    if isf:                                             # 4) ISF of PID-IFB adaptive
        absolute, relative = {}, {}
        for s, cols in isf.items():
            d = pd.concat(cols, axis=1)
            absolute[s] = d.median(axis=1)
            if LEARNING_DAYS in d.index:
                relative[s] = (d / d.loc[LEARNING_DAYS]).median(axis=1)
        pd.DataFrame(absolute).round(2).loc[LEARNING_DAYS:].to_csv(
            base_dir / "analysis_median_isf.csv", index_label="day")
        if relative:
            pd.DataFrame(relative).round(3).loc[LEARNING_DAYS:].to_csv(
                base_dir / "analysis_median_isf_relative.csv", index_label="day")

    if len(boluses):                                    # 5) boluses for false information
        boluses.to_csv(base_dir / "analysis_false_info_boluses.csv", index=False)
        q = lambda p: (lambda x: round(x.quantile(p), 3))
        bs = (boluses.groupby(["scenario", "name", "controller", "kind", "day"])
              .agg(n=("bolus_U", "size"),
                   median_bolus_U=("bolus_U", "median"), q1_bolus_U=("bolus_U", q(0.25)),
                   q3_bolus_U=("bolus_U", q(0.75)),
                   median_reference_bolus_U=("reference_bolus_U", "median"),
                   median_extra_bolus_U=("extra_bolus_U", "median"))
              .round(3).reset_index())
        bs.to_csv(base_dir / "analysis_false_info_bolus_summary.csv", index=False)
    print(f"\nanalysis CSVs saved in {base_dir}")


# ---------------------------------------------------------------- main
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
    ap.add_argument("--analysis-only", action="store_true", help="only the analysis CSVs of all scenarios")
    ap.add_argument("--overwrite", action="store_true",
                    help="delete the scenario's result folder (all patients) before simulating")
    args = ap.parse_args()
    patients = args.patients or PATIENTS
    cases = args.cases or CASES_TO_RUN
    base_dir = Path(args.out_dir) if args.out_dir else OUTPUT_DIR
    if not args.analysis_only:
        for kind in args.scenarios or SCENARIOS_TO_RUN:
            out_dir = base_dir / kind / f"lambda_{LAMBDA_DAY}"
            print(f"=== {THESIS_NAME[kind]}: {kind} -> {out_dir}")
            if not args.plot_only:
                if args.overwrite and out_dir.exists():
                    print(f"--overwrite: deleting {out_dir}")
                    shutil.rmtree(out_dir)
                simulate(kind, patients, cases, args, out_dir)
            if (out_dir / "metadata.json").exists():
                analyze(kind, patients, out_dir)
    analyze_all(base_dir)
    print(f"done; results under \"{base_dir}\"")


if __name__ == "__main__":
    main()