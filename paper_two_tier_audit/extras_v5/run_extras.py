"""V5.1/V5.2 analyses added after the V4.8 package (P3 details, P5 exceptions, alpha sweep,
RMSE by quarter, combination intervals, forward-chaining tuning check).
Run from the package root AFTER `python run_clean.py` has printed PASS V4.8."""
import os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; EX = ROOT/"extras_v5"; OUT = ROOT/"extras_v5_results"
R = ROOT/"p1_p5_results"
def run(args, cwd=ROOT, log=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    print("RUN", args[0].name if hasattr(args[0], "name") else args[0], flush=True)
    res = subprocess.run([sys.executable, "-W", "ignore", *map(str, args)], cwd=cwd, env=env, capture_output=True, text=True)
    (OUT/f"{Path(str(args[0])).stem}.log").write_text(res.stdout+res.stderr, encoding="utf-8")
    if res.returncode: raise SystemExit(res.stdout[-3000:]+res.stderr[-3000:])
def main():
    assert (R/"p5_amended_18_protocol_forecasts.csv").exists(), "Run run_clean.py first"
    OUT.mkdir(exist_ok=True)
    run([EX/"p3_shortcut_impacts.py", R])
    run([EX/"p5_exception_summary.py", R])
    run([EX/"p5_cells_to_reread.py", R, OUT/"P5_6_cells_to_reread.csv"])
    run([EX/"fig_alpha_sweep.py", ROOT, OUT])
    run([EX/"fig_rmse_by_quarter.py", R, OUT])
    run([EX/"combination_intervals.py", R])
    # Forward-chaining tuning: work on a copy so the verified outputs stay untouched.
    copy = ROOT.parent/(ROOT.name+"_forward_cv")
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("extras_v5_results"))
    p = copy/"p5_amended_18_protocol.py"
    p.write_text("\n".join(l for l in p.read_text(encoding="utf-8").splitlines()
                           if 'clear_18"])<1e-8' not in l)+"\n", encoding="utf-8")
    run([EX/"forward_cv_protocol.py"], cwd=copy)
    run([EX/"forward_cv_compare.py", ROOT, copy])
    for f in ("p5_amended_18_protocol_summary.json", "p5_amended_18_protocol_forecasts.csv"):
        shutil.copy(copy/"p1_p5_results"/f, OUT/f"forward_cv_{f}")
    # V5.2: leakage-injection dose response (Proposition 1 illustration), 30 draws per level.
    run([EX/"inject_leakage.py", ROOT, OUT/"inject_dose.csv", 30])
    run([EX/"fig_injection.py", OUT/"inject_dose.csv", OUT/"fig_injection"])
    # V6.0: two kinds of injected leakage, Tier 1 horizon screen, main figure.
    run([EX/"two_tier_injection.py", ROOT, OUT/"two_tier_injection.csv"])
    run([EX/"tier1_screen.py", ROOT, OUT])
    run([EX/"fig_two_tier.py", OUT/"two_tier_injection.csv", OUT/"tier1_wilcoxon.csv", OUT/"fig_two_tier"])
    # V6.1: three more model families, US two-tier replay, audit of a published quarter-end protocol.
    for fam in ("ridge", "random_forest", "gradient_boosting"):
        run([EX/"two_tier_injection.py", ROOT, OUT/f"fam_{fam}.csv", fam])
    shutil.copy(OUT/"two_tier_injection.csv", OUT/"detect.csv")
    shutil.copy(OUT/"two_tier_injection_preds.npy", OUT/"detect_preds.npy")
    run([EX/"family_summary.py", OUT, "elastic_net,ridge,random_forest,gradient_boosting"])
    # V6.19 (package v2.0.2): Elastic Net leaky refit (Table 3) and evaluation-window sensitivity (without 2020-2022).
    run([EX/"leaky_refit.py", ROOT, OUT/"leaky_refit.csv"])
    run([EX/"window_sensitivity.py", OUT])
    run([EX/"us_two_tier.py", ROOT, OUT/"us_two_tier.csv"])
    run([EX/"imf_protocol_audit.py", ROOT, OUT/"imf"])
    print("DONE: results and logs in", OUT)
if __name__ == "__main__": main()
