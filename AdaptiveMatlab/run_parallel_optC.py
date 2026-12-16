"""Parallel driver for the option-C false-info simulations (simulate_false_info_absolute.py).

Runs the scenarios CONCURRENTLY, one MATLAB engine per scenario, instead of the serial default.
The unchanged cases (PID-IFB nonadaptive, BB) are copied once up front; then only the adaptive
runs are simulated. Each scenario writes its own folder and metadata.json, so parallel workers
never touch the same file -> no races. Analysis and figures are produced once at the end.

    python run_parallel_optC.py --jobs 4
    python run_parallel_optC.py --jobs 4 --scenarios base_no_illness base
    python run_parallel_optC.py --jobs 2 --patients adult#001 adult#002

--jobs N : at most N scenarios (hence N MATLAB engines) at a time. Each engine needs ~1.5-2 GB RAM
           and one MATLAB seat, so N is bounded by RAM, physical cores and your MATLAB licence.
           Start with --jobs 2, watch RAM and the licence, then raise it. There are 12 scenarios,
           so N above 12 does not help.

Re-runs are safe and resumable: a finished adaptive run (its *_isf.csv) is skipped, so a crashed
or failed scenario can simply be launched again with the same command.

Option C and the result/source folders come from simulate_false_info_absolute.py (CONTROLLER_CFG,
OUTPUT_DIR, SOURCE_DIR), so this driver stays in step with it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import simulate_all_false_info_types as base          # the real simulator
import simulate_false_info_absolute as R              # option-C config + copy helper


def _configure():
    """Point the base simulator at the option-C folder and cfg (as R.main would)."""
    base.OUTPUT_DIR = R.OUTPUT_DIR
    base.CFG_OVERRIDES = dict(R.CONTROLLER_CFG)


def run_worker(kind, patients, controller_repo):
    """One scenario, in its own process/engine. No analysis here (avoids cross-process writes)."""
    _configure()
    args = argparse.Namespace(
        backend="matlab",
        controller_repo=controller_repo,            # fixed local checkout -> no first_test fetch, no race
        days=base.DAYS,
        illness_start=base.ILLNESS_START_DAY,
        illness_end=base.ILLNESS_END_DAY,
        reduction=base.REDUCTION,
        seed=base.SEED,
    )
    out_dir = base.OUTPUT_DIR / kind / f"lambda_{base.LAMBDA_DAY}"
    base.simulate(kind, patients, base.CASES_TO_RUN, args, out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=2, help="max scenarios (MATLAB engines) at once")
    ap.add_argument("--scenarios", nargs="+", default=None, choices=list(base.SCENARIOS))
    ap.add_argument("--patients", nargs="+", default=None, help="default: all 30")
    ap.add_argument("--worker", default=None, help="internal: run this one scenario, then exit")
    ap.add_argument("--controller-repo", default=None, help="internal: fixed controller checkout")
    args = ap.parse_args()

    patients = args.patients or list(base.ALL_PATIENTS)

    if args.worker:                                       # ---------- worker process ----------
        run_worker(args.worker, patients, args.controller_repo)
        return

    # ---------- parent process ----------
    _configure()
    scenarios = args.scenarios or list(base.SCENARIOS)

    # 1. fetch/checkout the controller ONCE, here, so the workers never run concurrent git ops
    import first_test
    controller_repo = str(first_test.BRIDGE_REPO)
    print(f"controller checkout (shared, read-only in workers): {controller_repo}")

    # 2. copy the unaffected cases (PID-IFB nonadaptive, BB) once
    R.copy_unaffected(patients)

    # 3. run scenarios in parallel, at most --jobs at a time, one engine each
    patient_args = [] if args.patients is None else ["--patients", *patients]
    base_cmd = [sys.executable, str(Path(__file__).resolve()),
                "--controller-repo", controller_repo, *patient_args]
    todo = list(scenarios)
    running = {}                                           # Popen -> kind
    failed = []
    t0 = time.perf_counter()
    while todo or running:
        while todo and len(running) < max(1, args.jobs):
            kind = todo.pop(0)
            proc = subprocess.Popen(base_cmd + ["--worker", kind])
            running[proc] = kind
            print(f"[launch] {kind}   ({len(running)} running, {len(todo)} queued)")
        finished = [p for p in running if p.poll() is not None]
        if not finished:
            time.sleep(2)
            continue
        for p in finished:
            kind = running.pop(p)
            if p.returncode == 0:
                print(f"[ ok  ] {kind}")
            else:
                failed.append(kind)
                print(f"[FAIL ] {kind}  (exit {p.returncode})")
    print(f"\nsimulation wall time: {(time.perf_counter() - t0) / 60:.1f} min")
    if failed:
        print(f"FAILED (re-run the same command to resume just these): {failed}")

    # 4. analysis + figures once, over everything that finished
    for kind in scenarios:
        out_dir = base.OUTPUT_DIR / kind / f"lambda_{base.LAMBDA_DAY}"
        if (out_dir / "metadata.json").exists():
            base.analyze(kind, patients, out_dir)
    base.analyze_all(base.OUTPUT_DIR)
    print(f'done; results under "{base.OUTPUT_DIR}"')


if __name__ == "__main__":
    main()