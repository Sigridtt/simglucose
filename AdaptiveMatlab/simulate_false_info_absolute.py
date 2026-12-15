"""Option B: the scenarios of simulate_all_false_info_types.py with the ISF used for the boluses
following the absolute estimate s^ (CF = CF0 * s^, cfg.ISFAdaptTherapyRef = 'init') instead of its
change since the first adaptation midnight (CF = CF0 * s^/s^_start, the default 'start'). The
internal model, Umax and the PID gains already follow s^, so all dosing then follows the same
quantity.

    python simulate_false_info_absolute.py                    # SCENARIOS_TO_RUN
    python simulate_false_info_absolute.py --scenarios base_no_illness
    python simulate_false_info_absolute.py --plot-only        # figures and CSVs
    python simulate_false_info_absolute.py --analysis-only    # only the analysis CSVs

Same scenarios, patients, settings, figures and analysis tables as simulate_all_false_info_types.py
(all its options work, except --out-dir); only the controller setting and the result folder differ.
In the figures, the s^ used for the doses and the daily estimates are then drawn as s^ itself (not
divided by s^ at day LEARNING_DAYS), and the right axis gives the ISF used for the boluses.

CONTROLLER: cfg.ISFAdaptTherapyRef exists in midnights.m of branch IFB (commit 071e39e, used for
False_Info_Results), so no change to the controller is needed.

UNCHANGED CASES ARE COPIED, NOT SIMULATED AGAIN: ISFAdaptTherapyRef only acts in midnights.m,
which runs only in PID-IFB adaptive. The runs of PID-IFB nonadaptive (midnights.m not called) and
the BB controller (no MATLAB) are therefore copied from SOURCE_DIR before the simulation, and the
simulation skips them as already saved. The copies are listed in copied_from.json in OUTPUT_DIR,
with the controller commit they were made with. Use --no-copy to simulate them again.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime

import simulate_all_false_info_types as base

CONTROLLER_CFG = {"ISFAdaptScope": "all", "ISFAdaptTherapyRef": "start"}            # option C = dosing uses ŝ/ŝ_start
PATIENTS = ["adult#001"] #None                                  # None: all patients (base.PATIENTS)
OUTPUT_DIR = base.SIMGLUCOSE_ROOT / "simglucose_results" / "False_Info_Results_relative"
SOURCE_DIR = base.SIMGLUCOSE_ROOT / "simglucose_results" / "False_Info_Results_absolute"
COPY_CASES = ["illness_no_adapt", "illness_BB"]            # not affected by CONTROLLER_CFG
RUN_FILES = ["{name}.csv", "{name}_truth.csv", "{name}_isf.csv", "{name}_therapy.csv"]  # _isf.csv: run done


def copy_unaffected(patients):
    """Copy the runs of COPY_CASES of patients from SOURCE_DIR to OUTPUT_DIR (never overwrites)."""
    lam = f"lambda_{base.LAMBDA_DAY}"
    copied = {}
    for kind in base.SCENARIOS:
        src, dst = SOURCE_DIR / kind / lam, OUTPUT_DIR / kind / lam
        if not (src / "metadata.json").exists():
            continue
        meta = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
        n = 0
        for pdir in sorted(p for p in src.iterdir() if p.is_dir()):
            for case in COPY_CASES:
                name = pdir.name + base.CASES[case]
                if not (pdir / f"{name}_isf.csv").exists():  # unfinished in the source: simulate it
                    continue
                for pattern in RUN_FILES:
                    f = pdir / pattern.format(name=name)
                    if f.exists() and not (dst / pdir.name / f.name).exists():
                        (dst / pdir.name).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f, dst / pdir.name / f.name)
                        n += 1
        if n:
            copied[kind] = {"files": n, "source": str(src), "source_controller_commit":
                            meta.get("controller_commit"), "cases": COPY_CASES}
    if copied:
        log = OUTPUT_DIR / "copied_from.json"
        old = json.loads(log.read_text(encoding="utf-8")) if log.exists() else {}
        for kind, info in copied.items():
            info["copied_at"] = datetime.now().isoformat(timespec="seconds")
            old.setdefault(kind, []).append(info)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(old, indent=2), encoding="utf-8")
        print(f"copied {sum(i['files'] for i in copied.values())} files of {', '.join(COPY_CASES)} "
              f"from {SOURCE_DIR} ({len(copied)} scenarios)")


def main():
    if "--out-dir" in sys.argv:
        sys.exit("--out-dir is not used here; change OUTPUT_DIR in this script")
    no_copy = "--no-copy" in sys.argv
    if no_copy:
        sys.argv.remove("--no-copy")
    if PATIENTS is not None:
        base.PATIENTS = list(PATIENTS)                     # used by base.main() without --patients
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--patients", nargs="+", default=None)
    patients = cli.parse_known_args()[0].patients or base.PATIENTS   # the patients that will run
    base.OUTPUT_DIR = OUTPUT_DIR                           # read by base.main() when it runs
    base.CFG_OVERRIDES = dict(CONTROLLER_CFG)              # passed to PID-IFB, stored in metadata.json
    if not no_copy and not {"--plot-only", "--analysis-only"} & set(sys.argv):
        copy_unaffected(patients)
    base.main()


if __name__ == "__main__":
    main()