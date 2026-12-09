---
venue: ICRA
year: 2026
repo: antoineleeman__robust-nonlinear-mpc
url: https://github.com/antoineleeman/robust-nonlinear-mpc
commit: 27cbb40
paper: Guaranteed Robust Nonlinear MPC via Disturbance Feedback
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/analyze_results.py
base_image: python:3.11-slim-bookworm
gpu_required: "no"
data: synthetic
demo: pytest (73 + 6 compiled-solver gates) then the paper's closed-loop experiments (pendulum, quadrotor, rocket, rocket robust-vs-soft) at N=15 with the OSQP C-codegen solver (+ N=30/40 timing sweep), headless plots, tube-containment / constraint / timing / cost summary
run_command: docker build --progress=plain -t osrr/antoineleeman__robust-nonlinear-mpc:demo . && docker run --rm --name osrr_rnmpc --cpus=3 -v $PWD/results_docker:/work/results osrr/antoineleeman__robust-nonlinear-mpc:demo
result: success
result_detail: pytest 73 passed + 6 codegen gates passed; robust MPC 0 constraint violations on all systems/N, tube containment 29/29 (quadrotor, rocket, rocket-compare); soft baseline violates v by 0.176 in 24/29 steps, cost 25707 vs robust 12300; times N=15 pendulum 1.1 ms (paper 1.1), quadrotor 11 ms (paper 4.1), rocket 91 ms (paper 19.7) on a loaded 3-CPU host
fixes: none needed in upstream code; Dockerfile adds build-essential+cmake+git for OSQP codegen (pybind11 fetched by CMake at runtime); MPLBACKEND=Agg; thread caps (NUMBA_NUM_THREADS=3)
image_size: 1.53 GB
build_minutes: 10
work_minutes: 80
date: "2026-12-06"
---

## Summary

Python companion code of the ICRA 2026 paper (Leeman, Koehler, Zeilinger; arXiv:2509.18760):
robust nonlinear tube MPC with disturbance feedback (System Level Synthesis), solved with an
SCP/RTI loop whose inner "fast-SLS" step alternates a nominal QP (OSQP, C-code generated and
compiled into a Python extension) with Riccati updates of the feedback gains (Numba). The repo
builds and runs cleanly in a CPU-only Docker image with only open solvers (OSQP, IPOPT/MUMPS
bundled with CasADi, Clarabel in the tests). The whole test suite passes, including the CI-only
compiled-solver equivalence gates, and the four closed-loop experiments reproduce the paper's
claims: no constraint violation under disturbances, realized states inside the predicted tubes,
and the soft-constrained baseline violating the velocity constraint with about twice the
closed-loop cost (Fig. 4). Pendulum solve times match Table I. Quadrotor and rocket QP times are
3-5x slower than the paper's Apple M1 numbers; the host was heavily loaded (load average 20-38)
and capped at 3 CPUs.

## Repository

- `dyn/` models (pendulum/cart-pole 4x1, quadrotor 12x4, rocket 17x4; box constraints G=[I;-I]).
- `solver/` SCP outer loop (`SCP_SLS_jit.py`), fast-SLS (`fast_SLS_jit.py`), QP + OSQP codegen
  (`qp_jit.py`, `build_fast.py`, `osqp_backend.py`), IPOPT NLPs (`nlp.py`, `nlp_soft_constraints.py`).
- `expe/` one closed-loop script per system plus `main_solve_times_summary.py`. `rnmpc_cli.py` is the CLI.
- `tests/` 79 pytest tests (smoke, backend equivalence, cross-validation against cvxpy/Clarabel and IPOPT).
- No Dockerfile, no ROS, no GPU, no data. Commercial solvers are not needed (MOSEK was already replaced upstream by Clarabel).

## Steps

1. Read the README, Makefile, CI workflow, CLI and experiment scripts, and the paper (arXiv PDF) for Table I and Figs. 2-4.
2. Wrote `Dockerfile` (python:3.11-slim-bookworm, build-essential/cmake/git, `requirements.txt` pins
   numpy 2.2.6 / scipy 1.16.1 / casadi 3.7.1 / numba 0.61.2 / osqp 1.0.4, plus pytest and cvxpy;
   `pip install -e .`). `MPLBACKEND=Agg`, `NUMBA_NUM_THREADS=3`, BLAS threads 1. The build took
   about 10 min because apt and PyPI downloads were slow. It worked the first time.
3. `docker/run_demo.sh`: runs pytest, the two env-gated compiled-solver test files (as in CI), then
   for each system `rnmpc build-fast <sys>` -> `rnmpc <sys> --run` -> `rnmpc <sys>` (plot). The
   compiled solver is a single global slot per system and N, so it is rebuilt before every run.
   Then come the solve-time summary plot, an optional N=30/40 sweep and a verdict.
4. `docker/analyze_results.py` (new): computes from the saved .npz files the closed-loop constraint
   violation, one-step tube containment (|x_{t+1} - z_1^{(t)}| <= backoff_1^{(t)} for every state),
   the tightened-nominal check (z_k +/- backoff_k inside C), the mean Jacobian/Riccati/QP times
   (step 0 excluded because it includes JIT warm-up) and the closed-loop quadratic cost.
5. Smoke run (`DEMO_SMOKE=1`, N=3): all four systems ran, PASS.
6. Full run (tests + N=15 + N=30/40 sweep, about 25 min): PASS. While reading the analysis I found:
   - The pendulum back-offs are all zero. The pendulum constraints (|x|<=10, |u|<=5) are never
     active, so fast-SLS converges on the first nominal QP (all duals zero) before any Riccati or
     backward pass, and it returns zero back-offs. No tube is computed, so containment is reported
     as n/a. This is upstream behaviour, not an error.
   - For the rocket, the nominal plus back-off exceeds the bound at the terminal stage k=N
     (by 0.146 at N=15). The paper says the rocket implementation omits the terminal constraints
     (Sec. VI-B). The analysis now reports k<N and k=N separately. At k<N the excess is at most
     1.5e-5 (N=15) and 0.004-0.0065 (N=30/40), which is within the QP/RTI tolerance.
   - Added `--N` filtering to the analysis, because pytest smoke tests and sweeps write into the same result folders.
7. Rebuilt the image with the final scripts and ran a verification (`DEMO_SWEEP=0`, about 9 min): PASS.

## Result

Final image run (tests + N=15 experiments):
```
73 passed, 6 skipped (the 6 = env-gated codegen tests, run next)
1 passed   tests/test_backend_equivalence.py (RNMPC_FAST_TESTS=1, fast vs stock trajectories)
5 passed   tests/test_qp_jit.py (RNMPC_QP_CODEGEN=1)
[analyze] pendulum N=15 steps=60: constraint viol x=0 u=0; tube containment n/a (no tube computed: constraints inactive, back-offs = 0); times[ms] jac=1.24 ricc=1.78 qp=0.09 total mean=3.11; cost=88.79
[analyze] quadrotor N=15 steps=30: constraint viol x=0 u=0; tube containment 29/29 (max rel excess -0.393); tightened nominal excess k<N 9.95e-08; times[ms] jac=1.45 ricc=0.52 qp=10.04 total mean=12.01 max=24.71; cost=23725.42
[analyze] rocket N=15 steps=30: constraint viol x=0 u=0; tube containment 29/29 (max rel excess -0.243); tightened nominal excess k<N 1.51e-05 (k=N 0.146); times[ms] jac=1.47 ricc=0.53 qp=88.75 total mean=90.75 max=101.43; cost=13425.36
[analyze] rocket-compare N=15: robust: max viol x=0 u=0 (violating steps 0+0), tube 29/29, cost=12300.03 | soft: max viol x=0.176 u=0 (violating steps 24+0), cost=25706.56
[demo] RESULT: PASS
```

Mean solve times in ms (Jac / Ricc / QP), from the full run, compared with paper Table I (Apple M1):

| System | N | ours | paper |
|---|---|---|---|
| Cart-pole/pendulum | 15 | 0.80 / 0.24 / 0.07 | 0.5 / 0.4 / 0.2 |
| | 30 | 1.52 / 0.63 / 0.15 | 1.0 / 0.5 / 0.4 |
| | 40 | 3.37 / 2.16 / 0.27 | 1.3 / 0.5 / 0.6 |
| Quadcopter | 15 | 1.30 / 0.49 / 9.23 | 0.8 / 0.5 / 2.8 |
| | 30 | 2.21 / 1.28 / 24.75 | 2.2 / 1.0 / 5.3 |
| | 40 | 4.07 / 4.31 / 60.98 | 2.1 / 1.7 / 4.8 |
| Rocket | 15 | 1.46 / 0.53 / 89.4 | 1.2 / 1.0 / 17.5 |
| | 30 | 2.73 / 1.74 / 176.5 | 2.1 / 1.3 / 56.4 |
| | 40 | 5.02 / 6.45 / 291.5 | 2.7 / 2.2 / 128.9 |

All N=30/40 runs also had zero closed-loop constraint violations and 29/29 tube containment for
the quadrotor and rocket. The Jacobian and Riccati times are comparable to the paper. The QP time
for the larger systems is 2-12x slower. The rocket total of about 91 ms per RTI step compares
with the paper's "about 20 ms". The rocket plots (trajectory_plot_closed_loop.pdf,
trajectory_plot_compare_closed_loop.pdf) qualitatively match Fig. 3 (the tubes stay inside the
red constraint lines, and the vertical landing is approached with v_z at the -1 m/s bound) and
Fig. 4 (soft MPC exceeds v and omega bounds with large oscillations).


## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/antoineleeman__robust-nonlinear-mpc.git
cd antoineleeman__robust-nonlinear-mpc
docker build --progress=plain -t osrr/antoineleeman__robust-nonlinear-mpc:demo .
docker run --rm --name osrr_rnmpc --cpus=3 -v $PWD/results_docker:/work/results \
  osrr/antoineleeman__robust-nonlinear-mpc:demo                    # about 25 min with sweep
# quick: -e DEMO_SMOKE=1 -e DEMO_TESTS=0 (about 3 min); no sweep: -e DEMO_SWEEP=0 (about 9 min)
```

## Limitations / notes

- CPU only, as the method needs. No GPU is used and no commercial solver is needed: OSQP (codegen and stock), IPOPT with MUMPS (CasADi wheel), and Clarabel via cvxpy in the test oracles.
- `rnmpc build-fast` needs network at runtime, because CMake FetchContent clones pybind11 v2.13.6.
  The image does not prebuild it, since the compiled solver is specific to one system and one N.
- Timing was measured on a shared, heavily loaded host with `--cpus=3`, so absolute times, mainly the OSQP QP for the 12- and 17-state systems, are not comparable to the paper's M1 laptop.
- Fig. 2 (cart-pole with the generic CasADi sqpmethod formulation, T=10, tight constraints) has
  no script in `expe/`. The pendulum experiment uses loose constraints that are never active, so
  no tube is computed (back-offs are 0) and its containment is n/a. The CasADi-IPOPT
  5435 ms comparison and the LEON4 timing were not reproduced.
- Tube containment is checked one step ahead against the box back-offs. The paper's rocket
  implementation uses mu=0 and omits terminal constraints, so the k=N tightened nominal can exceed the bound (0.146 at N=15). The closed loop never violated any constraint.
- Result files in the mounted folder are owned by root (the container runs as root so that `pip install` of the generated extension works).
