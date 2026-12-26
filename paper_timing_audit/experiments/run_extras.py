"""Experiments of the paper beyond the core audit: Proposition 1 quantities, source-recovery exceptions,
alpha sweep, RMSE by quarter, combination intervals, forward-chaining tuning, injected leakage in four
model families, horizon diagnostic, leaky refit, evaluation-window sensitivity, US replay and the
quarter-end protocol audit. Run from the package root after `python run_clean.py` has printed PASS."""
import os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; EX = ROOT/"experiments"; OUT = ROOT/"experiments_results"
R = ROOT/"results"
def run(args, cwd=ROOT, log=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    print("RUN", args[0].name if hasattr(args[0], "name") else args[0], flush=True)
    res = subprocess.run([sys.executable, "-W", "ignore", *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True)
    (OUT/f"{Path(str(args[0])).stem}.log").write_text(res.stdout+res.stderr, encoding="utf-8")
    if res.returncode: raise SystemExit(res.stdout[-3000:]+res.stderr[-3000:])
def main():
    assert (R/"recovered_ledger_protocol_forecasts.csv").exists(), "Run run_clean.py first"
    OUT.mkdir(exist_ok=True)
    run([EX/"shortcut_impacts.py", R])
    run([EX/"recovery_exception_summary.py", R])
    run([EX/"cells_to_reread.py", R, OUT/"cells_to_reread.csv"])
    run([EX/"fig_alpha_sweep.py", ROOT, OUT])
    run([EX/"fig_rmse_by_quarter.py", R, OUT])
    run([EX/"combination_intervals.py", R])
    # Forward-chaining tuning: work on a copy so the verified outputs stay untouched.
    copy = ROOT.parent/(ROOT.name+"_forward_cv")
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("experiments_results"))
    p = copy/"recovered_ledger_protocol.py"
    p.write_text("\n".join(l for l in p.read_text(encoding="utf-8").splitlines()
                           if 'clear_18"])<1e-8' not in l)+"\n", encoding="utf-8")
    run([EX/"forward_cv_protocol.py"], cwd=copy)
    run([EX/"forward_cv_compare.py", ROOT, copy])
    for f in ("recovered_ledger_protocol_summary.json", "recovered_ledger_protocol_forecasts.csv"):
        shutil.copy(copy/"results"/f, OUT/f"forward_cv_{f}")
    # Two kinds of injected leakage, horizon diagnostic and figure.
    run([EX/"leakage_injection.py", ROOT, OUT/"leakage_injection.csv"])
    run([EX/"horizon_diagnostic.py", ROOT, OUT])
    run([EX/"fig_injection.py", OUT/"leakage_injection.csv", OUT/"horizon_wilcoxon.csv", OUT/"fig_injection"])
    # Three more model families.
    for fam in ("ridge", "random_forest", "gradient_boosting"):
        run([EX/"leakage_injection.py", ROOT, OUT/f"fam_{fam}.csv", fam])
    shutil.copy(OUT/"leakage_injection.csv", OUT/"detect.csv")
    shutil.copy(OUT/"leakage_injection_preds.npy", OUT/"detect_preds.npy")
    run([EX/"family_summary.py", OUT, "elastic_net,ridge,random_forest,gradient_boosting"])
    # Elastic Net leaky refit (Table 3) and evaluation-window sensitivity (without 2020-2022).
    # US replay and audit of a published quarter-end protocol follow.
    run([EX/"leaky_refit.py", ROOT, OUT/"leaky_refit.csv"])
    run([EX/"window_sensitivity.py", OUT])
    run([EX/"us_injection.py", ROOT, OUT/"us_injection.csv"])
    run([EX/"imf_protocol_audit.py", ROOT, OUT/"imf"])
    print("DONE: results and logs in", OUT)
if __name__ == "__main__": main()
