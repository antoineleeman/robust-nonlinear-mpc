#### CPU-only, headless replication image for robust-nonlinear-mpc
#### (Leeman, Koehler, Zeilinger, "Guaranteed Robust Nonlinear MPC via Disturbance Feedback", ICRA 2026).
####
#### Python 3.11 + the pinned requirements.txt (numpy 2.2.6, scipy 1.16.1, casadi 3.7.1 with its
#### bundled IPOPT/MUMPS, numba 0.61.2, osqp 1.0.4) + dev extras (pytest, cvxpy/Clarabel), plus
#### build-essential + CMake + git for the OSQP C-codegen "fast" solver. Only open solvers are used
#### (OSQP, IPOPT/MUMPS, Clarabel); no MOSEK/Gurobi/HSL.
####
#### Build (from the repository root):
####   docker build --progress=plain -t osrr/antoineleeman__robust-nonlinear-mpc:demo .
####
#### Run the default demo (pytest suite incl. compiled-solver equivalence tests, then the paper's
#### closed-loop experiments for pendulum, quadrotor, rocket and rocket robust-vs-soft at N=15 with
#### the compiled OSQP solver, a reduced N=30/40 timing sweep, headless plots and a summary of tube
#### containment / constraint satisfaction / solve times / closed-loop cost; prints
#### "[demo] RESULT: PASS|FAIL"). Needs network once per system for CMake to fetch pybind11:
####   docker run --rm --name osrr_rnmpc --cpus=3 \
####     -v $PWD/results_docker:/work/results osrr/antoineleeman__robust-nonlinear-mpc:demo
#### Options (environment variables, see docker/run_demo.sh):
####   -e DEMO_TESTS=0 (skip pytest)  -e DEMO_SWEEP=0 (skip N=30/40 timing sweep)
####   -e DEMO_SMOKE=1 (N=3, 3 steps everywhere; ~2 min)  -e DEMO_SYSTEMS="pendulum rocket"
####
#### Interactive shell:
####   docker run --rm -it --name osrr_rnmpc_sh osrr/antoineleeman__robust-nonlinear-mpc:demo bash
####   # rnmpc build-fast pendulum && rnmpc pendulum --run && rnmpc pendulum
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    NUMBA_NUM_THREADS=3 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY requirements.txt pyproject.toml README.md LICENSE rnmpc_cli.py /work/
RUN pip install -r requirements.txt "pytest>=8,<9" "cvxpy>=1.5,<2"

COPY dyn /work/dyn
COPY solver /work/solver
COPY util /work/util
COPY expe /work/expe
COPY tests /work/tests
COPY Makefile /work/
RUN pip install --no-deps -e . && python -c "import casadi, osqp, numba, cvxpy; print('casadi', casadi.__version__, 'osqp', osqp.__version__, 'numba', numba.__version__, 'cvxpy', cvxpy.__version__)"

COPY docker /work/docker
RUN chmod +x /work/docker/run_demo.sh

CMD ["/work/docker/run_demo.sh"]
