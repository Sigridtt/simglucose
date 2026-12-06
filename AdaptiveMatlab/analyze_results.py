import pandas as pd, glob, os, numpy as np
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "simglucose_results" / "AA_Results"
os.chdir(RESULTS)

df = pd.concat([pd.read_csv(f) for f in glob.glob("*/lambda_0.3/metrics_*_all_patients.csv")])
PERIODS = ["pre", "illness", "recovery", "post"]
CASES = ["illness", "illness_no_adapt", "illness_BB"]
CONTROLLER = {"illness": "PID-IFB adaptive",
              "illness_no_adapt": "PID-IFB nonadaptive",
              "illness_BB": "BB controller"}


# 1) paired differences per scenario vs. its reference, only patients not crashed in both
ref = {"false_meal_once":"base","false_meal_cgm":"base","overestimate_high":"base",
       "base":"base_no_illness","overestimate_all":"base_no_illness","underestimate_all":"base_no_illness"}
m = ["TIR70_180","TBR70","TBR54","TAR180","mean_LBGI","mean_HBGI"]
out = []
for s, r in ref.items():
    for p in ["illness","recovery","post"]:
        for c in CASES:
            a = df[(df.scenario==s)&(df.case==c)&(df.period==p)&~df.crashed].set_index("patient")
            b = df[(df.scenario==r)&(df.case==c)&(df.period==p)&~df.crashed].set_index("patient")
            idx = a.index.intersection(b.index); d = a.loc[idx,m] - b.loc[idx,m]
            row = {"scenario":s, "reference":r, "period":p, "case":c, "n_patients":len(idx)}
            for k in m:
                row[f"mean_d_{k}"] = round(d[k].mean(), 2)
                row[f"median_d_{k}"] = round(d[k].median(), 2)
                row[f"q1_d_{k}"] = round(d[k].quantile(0.25), 2)
                row[f"q3_d_{k}"] = round(d[k].quantile(0.75), 2)
                row[f"n_worse_{k}"] = int((d[k] < 0).sum() if k == "TIR70_180" else (d[k] > 0).sum())
                row[f"n_better_{k}"] = int((d[k] > 0).sum() if k == "TIR70_180" else (d[k] < 0).sum())
            out.append(row)
deltas = pd.DataFrame(out)
cols = ["scenario","reference","period","case","n_patients"]
for k in m:
    cols += [f"mean_d_{k}", f"median_d_{k}", f"q1_d_{k}", f"q3_d_{k}", f"n_worse_{k}", f"n_better_{k}"]
deltas = deltas[cols].rename(columns={"case": "controller"})
deltas["controller"] = deltas["controller"].map(CONTROLLER)
print(deltas[["scenario","period","controller","n_patients","median_d_TIR70_180",
              "q1_d_TIR70_180","q3_d_TIR70_180","n_worse_TIR70_180","n_better_TIR70_180"]].to_string(index=False))
deltas.to_csv(RESULTS / "analysis_paired_deltas.csv", index=False)

# 2) crashes (BG < 10 mg/dL): one row per crashed run, with the time and period of the crash
CRASH_PERIODS_ILLNESS = {"before illness (days 0-6)": (0, 7), "during illness (days 7-10)": (7, 11),
                         "recovery (day 11)": (11, 12), "after illness (days 12-16)": (12, 17)}
CRASH_PERIODS_NO_ILLNESS = {"learning (days 0-5)": (0, 6), "adaptation active (days 6-16)": (6, 17)}
NO_ILLNESS = ["base_no_illness", "overestimate_all", "underestimate_all"]
CRASH_CASE_FILE = {"illness": "", "illness_no_adapt": "_illness_no_adapt", "illness_BB": "_illness_BB"}
pats = sorted(p for p in os.listdir("base/lambda_0.3") if "#" in p)
crash_rows = []
for s in ["base","false_meal_once","false_meal_cgm","overestimate_high", *NO_ILLNESS]:
    periods = CRASH_PERIODS_NO_ILLNESS if s in NO_ILLNESS else CRASH_PERIODS_ILLNESS
    for c, suffix in CRASH_CASE_FILE.items():
        for p in pats:
            path = Path(f"{s}/lambda_0.3/{p}/{p}{suffix}.csv")
            if not path.exists():
                continue
            hist = pd.read_csv(path).iloc[1:]                  # after each control step
            below = np.flatnonzero(hist["BG"].to_numpy(float) < 10.0)
            if not len(below):
                continue
            i = below[0]
            day = (i + 1) / 288                                # days since start of the run
            crash_rows.append({"scenario": s, "controller": CONTROLLER[c], "patient": p,
                               "crash_day": int(day), "crash_time": str(hist["Time"].iloc[i])[11:16],
                               "crash_period": next(n for n, (a, b) in periods.items() if a <= day < b)})
crashes = pd.DataFrame(crash_rows)
print(crashes.to_string(index=False))
crashes.to_csv(RESULTS / "analysis_crashes.csv", index=False)
crash_counts = crashes.groupby(["scenario", "controller", "crash_period"]).size().unstack(fill_value=0)
print(crash_counts)
crash_counts.to_csv(RESULTS / "analysis_crash_counts.csv")

# 3) median adapted ISF per day (780G, ISF adapted)
pats = [p for p in os.listdir("base/lambda_0.3") if "#" in p]
res = {}
for s in ["base","false_meal_once","false_meal_cgm","overestimate_high",
          "base_no_illness","overestimate_all","underestimate_all"]:
    cols = []
    for p in pats:
        f = f"{s}/lambda_0.3/{p}/{p}_isf.csv"
        if os.path.exists(f):
            d = pd.read_csv(f); d["day"] = ((d.step-1)/288).round().astype(int)
            cols.append(d.set_index("day").ISF.rename(p))
    res[s] = pd.concat(cols, axis=1).median(axis=1)
isf = pd.DataFrame(res).round(2).loc[6:]
print(isf)
isf.to_csv(RESULTS / "analysis_median_isf.csv", index_label="day")

# 4) one CSV per scenario: median [IQR] TIR, TAR, TBR, LBGI (hypo risk), HBGI (hyper risk) per controller
#    and period, and the number of patients meeting each consensus target.
#    Without illness: learning (days 0-5) and adaptation active (days 6-16).
#    With illness: the periods of illness_false_meal_scenarios.py (PERIODS, RECOVERY_DAYS = 1):
#    before (days 0-6), during (days 7-10), recovery (day 11) and after the illness (days 12-16).
#    Computed from the BG time series as ISF_adaptation_plot.period_rows: samples after each control step,
#    runs with BG < 10 mg/dL (crash) are counted in n_crashed and left out of the medians and counts.
SPD = 288                                   # samples per day (5 min)
CRASH_MGDL = 10.0
NO_ILLNESS_PERIODS = {"learning (days 0-5)": (0, 6), "adaptation active (days 6-16)": (6, 17)}
ILLNESS_PERIODS = {"before illness (days 0-6)": (0, 7), "during illness (days 7-10)": (7, 11),
                   "recovery (day 11)": (11, 12), "after illness (days 12-16)": (12, 17)}
SUMMARY_SCENARIOS = {"base_no_illness": NO_ILLNESS_PERIODS, "overestimate_all": NO_ILLNESS_PERIODS,
                     "underestimate_all": NO_ILLNESS_PERIODS,
                     "base": ILLNESS_PERIODS, "false_meal_once": ILLNESS_PERIODS,
                     "false_meal_cgm": ILLNESS_PERIODS, "overestimate_high": ILLNESS_PERIODS}
CASE_FILE = {"illness": "", "illness_no_adapt": "_illness_no_adapt", "illness_BB": "_illness_BB"}
summary_metrics = {"TIR":"TIR", "TAR180":"TAR", "TAR250":"TAR250", "TBR70":"TBR", "TBR54":"TBR54",
                   "LBGI":"LBGI_hypo_risk", "HBGI":"HBGI_hyper_risk"}
TARGETS = {"n_TIR_above_70": ("TIR", ">", 70.0),       # consensus targets (Battelino et al. 2019)
           "n_TBR_below_4": ("TBR70", "<", 4.0),
           "n_TAR_below_25": ("TAR180", "<", 25.0)}


def run_metrics(path, periods):
    """Metrics per period (name: (first day, last day + 1)) for one run; None if the run crashed."""
    hist = pd.read_csv(path).iloc[1:]                          # after each control step
    bg = hist["BG"].to_numpy(float)
    if (bg < CRASH_MGDL).any():
        return None
    out = {}
    for name, (a, b) in periods.items():
        x = bg[a * SPD:b * SPD]
        h = hist.iloc[a * SPD:b * SPD]
        out[name] = {"TIR": 100 * np.mean((x >= 70) & (x <= 180)),
                     "TAR180": 100 * np.mean(x > 180), "TAR250": 100 * np.mean(x > 250),
                     "TBR70": 100 * np.mean(x < 70), "TBR54": 100 * np.mean(x < 54),
                     "LBGI": h["LBGI"].mean(), "HBGI": h["HBGI"].mean()}
    return out


for s, periods in SUMMARY_SCENARIOS.items():
    rows = []
    for c, suffix in CASE_FILE.items():
        per_period = {name: [] for name in periods}
        n_crashed = 0
        for p in pats:
            path = Path(f"{s}/lambda_0.3/{p}/{p}{suffix}.csv")
            if not path.exists():
                continue
            r = run_metrics(path, periods)
            if r is None:
                n_crashed += 1
                continue
            for name in periods:
                per_period[name].append(r[name])
        for name in periods:
            ok = pd.DataFrame(per_period[name])
            row = {"scenario":s, "controller":CONTROLLER[c], "period":name, "n_patients":len(ok), "n_crashed":n_crashed}
            for k, label in summary_metrics.items():
                row[f"median_{label}"] = round(ok[k].median(), 2)
                row[f"q1_{label}"] = round(ok[k].quantile(0.25), 2)
                row[f"q3_{label}"] = round(ok[k].quantile(0.75), 2)
            for col, (k, op, limit) in TARGETS.items():     # patients (of n_patients) meeting the target
                row[col] = int((ok[k] > limit).sum() if op == ">" else (ok[k] < limit).sum())
            rows.append(row)
    table = pd.DataFrame(rows)
    print(f"\n{s}")
    print(table[["controller","period","n_patients","n_crashed","median_TIR","median_TAR","median_TBR",
                 "median_LBGI_hypo_risk","median_HBGI_hyper_risk",*TARGETS]].to_string(index=False))
    table.to_csv(RESULTS / f"summary_{s}.csv", index=False)

print(f"saved CSVs in {RESULTS}")