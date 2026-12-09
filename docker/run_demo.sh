#!/bin/bash
#### Headless replication demo for robust-nonlinear-mpc (runs inside the Docker image, cwd /work).
#### 1. pytest suite (stock-OSQP path) + the two compiled-solver equivalence gates from CI.
#### 2. For each system: `rnmpc build-fast <sys>` (OSQP C codegen, needs a compiler + CMake and
####    network for pybind11), `rnmpc <sys> --run` (paper's closed-loop experiment), `rnmpc <sys>`
####    (plot to results/<name>/*.png, Agg backend).
#### 3. docker/analyze_results.py: constraint satisfaction, tube containment, solve times, cost.
#### 4. Optional timing sweep at N=30/40 (Table I), each in its own result tag.
#### Prints "[demo] RESULT: PASS" iff all steps ran, tests passed and the robust controllers had
#### no closed-loop constraint violation.
#### Env: DEMO_TESTS [1]  DEMO_SWEEP [1]  DEMO_SWEEP_N ["30 40"]  DEMO_SMOKE [0]
####      DEMO_SYSTEMS ["pendulum quadrotor rocket rocket-compare"]
set -u
cd /work
TESTS="${DEMO_TESTS:-1}"
SWEEP="${DEMO_SWEEP:-1}"
SWEEP_N="${DEMO_SWEEP_N:-30 40}"
SMOKE="${DEMO_SMOKE:-0}"
SYSTEMS="${DEMO_SYSTEMS:-pendulum quadrotor rocket rocket-compare}"
FAIL=0
SMOKE_ARG=""
[[ "$SMOKE" == "1" ]] && SMOKE_ARG="--smoke-test" && SWEEP=0

step() { echo; echo "================ [demo] $* ================"; }
run() { echo "+ $*"; local t0=$(date +%s); "$@"; local rc=$?; echo "[demo] ($*) exit=$rc in $(( $(date +%s) - t0 )) s"; [[ $rc -ne 0 ]] && FAIL=1; return $rc; }

python -c "import casadi, osqp, numba, numpy; print('[demo] casadi', casadi.__version__, 'osqp', osqp.__version__, 'numba', numba.__version__, 'numpy', numpy.__version__, 'threads', numba.config.NUMBA_NUM_THREADS)"

if [[ "$TESTS" == "1" ]]; then
    step "pytest (stock OSQP path)"
    run python -m pytest -q -p no:cacheprovider
    step "pytest fast-vs-stock equivalence (compiles the fast solver)"
    RNMPC_FAST_TESTS=1 run python -m pytest -q -p no:cacheprovider tests/test_backend_equivalence.py
    step "pytest compiled-QP backend equivalence"
    RNMPC_QP_CODEGEN=1 run python -m pytest -q -p no:cacheprovider tests/test_qp_jit.py
fi

run_systems() {  # $1 = extra args (e.g. "--N 30"), $2 = analysis tag
    local extra="$1" tag="$2"
    for s in $SYSTEMS; do
        step "$s: build fast solver ($extra $SMOKE_ARG)"
        run rnmpc build-fast "$s" $extra $SMOKE_ARG || continue
        step "$s: closed-loop run ($extra $SMOKE_ARG)"
        run rnmpc "$s" --run $extra $SMOKE_ARG || continue
        step "$s: plot"
        run rnmpc "$s"
    done
    step "analysis ($tag)"
    run python docker/analyze_results.py --tag "$tag" $extra --systems $SYSTEMS
}

run_systems "" "N15${SMOKE_ARG:+_smoke}"
step "solve-time summary plot"
run python expe/main_solve_times_summary.py

if [[ "$SWEEP" == "1" ]]; then
    SYSTEMS_SAVE="$SYSTEMS"
    SYSTEMS="$(echo $SYSTEMS | sed 's/rocket-compare//')"
    for n in $SWEEP_N; do
        run_systems "--N $n" "N$n"
    done
    SYSTEMS="$SYSTEMS_SAVE"
fi

# PASS criterion: robust controllers never violate the constraints in closed loop.
step "verdict"
python - <<'EOF' || FAIL=1
import glob, json, sys
bad = []
for f in sorted(glob.glob("results/summary/summary_*.json")):
    for r in json.load(open(f)):
        rr = r.get("robust", r)
        v = max(rr["max_state_violation"], rr["max_input_violation"])
        print(f"[demo] {f.split('/')[-1]} {r['system']} N={r['N']}: robust max violation {v:.3g}, "
              f"tube " + ("n/a" if rr['tube_contained'] < 0 else f"{rr['tube_contained']}/{rr['tube_checked']}")
              + (f"; soft max violation {max(r['soft']['max_state_violation'], r['soft']['max_input_violation']):.3g}" if "soft" in r else ""))
        if v > 1e-6:
            bad.append((f, r["system"]))
sys.exit(1 if bad else 0)
EOF
ls -R results | grep -E '\.(png|pdf|npz|json)$' | sed 's/^/[demo] output: /'
if [[ $FAIL -eq 0 ]]; then echo "[demo] RESULT: PASS"; exit 0; else echo "[demo] RESULT: FAIL"; exit 1; fi
