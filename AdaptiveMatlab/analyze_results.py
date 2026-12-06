import pandas as pd, glob, os, numpy as np
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "simglucose_results" / "AA_Results"
os.chdir(RESULTS)

df = pd.concat([pd.read_csv(f) for f in glob.glob("*/lambda_0.3/metrics_*_all_patients.csv")])
PERIODS = ["pre", "illness", "recovery", "post"]
CASES = ["illness", "illness_no_adapt", "illness_BB"]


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
deltas = deltas[cols]
print(deltas[["scenario","period","case","n_patients","median_d_TIR70_180",
              "q1_d_TIR70_180","q3_d_TIR70_180","n_worse_TIR70_180","n_better_TIR70_180"]].to_string(index=False))
deltas.to_csv(RESULTS / "analysis_paired_deltas.csv", index=False)

# 2) crashes (BG < 10 mg/dL) per scenario and case
crashes = (df[df.crashed].groupby(["scenario","case"])["patient"]
           .agg(n_crashed="nunique", patients=lambda x: ", ".join(sorted(set(x)))).reset_index())
print(crashes.to_string(index=False))
crashes.to_csv(RESULTS / "analysis_crashes.csv", index=False)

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

# 4) one CSV per scenario without illness: median [IQR] TIR, TAR, TBR, LBGI (hypo risk), HBGI (hyper risk)
#    per controller and period, over the patients that did not crash
summary_metrics = {"TIR70_180":"TIR", "TAR180":"TAR", "TAR250":"TAR250", "TBR70":"TBR", "TBR54":"TBR54",
                   "mean_LBGI":"LBGI_hypo_risk", "mean_HBGI":"HBGI_hyper_risk"}
for s in ["base_no_illness", "overestimate_all", "underestimate_all"]:
    rows = []
    for c in CASES:
        for p in PERIODS:
            all_runs = df[(df.scenario==s)&(df.case==c)&(df.period==p)]
            ok = all_runs[~all_runs.crashed]
            row = {"scenario":s, "case":c, "period":p, "n_patients":len(ok),
                   "n_crashed":int(all_runs.crashed.sum())}
            for k, name in summary_metrics.items():
                row[f"median_{name}"] = round(ok[k].median(), 2)
                row[f"q1_{name}"] = round(ok[k].quantile(0.25), 2)
                row[f"q3_{name}"] = round(ok[k].quantile(0.75), 2)
            rows.append(row)
    table = pd.DataFrame(rows)
    print(table[["case","period","n_patients","n_crashed","median_TIR","median_TAR","median_TBR",
                 "median_LBGI_hypo_risk","median_HBGI_hyper_risk"]].to_string(index=False))
    table.to_csv(RESULTS / f"summary_{s}.csv", index=False)

print(f"saved CSVs in {RESULTS}")