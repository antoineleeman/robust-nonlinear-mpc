"""Summarize the closed-loop results written by expe/main_*.py (replication helper, not upstream).

For each system it loads the most recent .npz under results/<name>/ and reports:
  * closed-loop constraint satisfaction: x_t, u_t inside the model's box constraints (G=[I;-I]),
  * tube containment: the realized next state x_{t+1} lies in the one-step predicted tube
    z_1^{(t)} +/- backoff_1^{(t)} (box half-widths from the disturbance-feedback reachable set),
  * tightened nominal: z_k^{(t)} +/- backoff_k^{(t)} inside the constraints for all k (the
    robust reachable sets of Fig. 2/3 lie inside C),
  * solve times (t_jac, t_riccati, t_qp in ms; Table I) and the closed-loop quadratic cost.
For the rocket robust-vs-soft comparison it reports both controllers' violations and costs.
Writes results/summary.json and prints "[analyze] ..." lines.

Usage: python docker/analyze_results.py [--tag N15] [--systems pendulum quadrotor rocket rocket-compare]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.paths import results_dir  # noqa: E402

TOL = 1e-6


ONLY_N = None  # --N: only consider result files with this horizon


def _latest(name):
    d = results_dir(name)
    files = [f for f in os.listdir(d) if f.endswith(".npz")]
    if ONLY_N is not None:
        files = [f for f in files if int(np.load(os.path.join(d, f))["N"]) == ONLY_N]
    if not files:
        return None, None
    f = max(files, key=lambda x: os.path.getctime(os.path.join(d, x)))
    return os.path.join(d, f), np.load(os.path.join(d, f))


def _model(system):
    if system == "pendulum":
        from dyn.pendulum import Pendulum
        m = Pendulum()
        m.replace_constraints(10 * np.ones(4), -10 * np.ones(4), 5 * np.ones(1), -5 * np.ones(1),
                              10 * np.ones(4), -10 * np.ones(4))
        Q, R, Qf = np.eye(m.nx), np.eye(m.nu), 10 * np.eye(m.nx)
    elif system == "quadrotor":
        from dyn.quadrotor import Quadrotor
        m = Quadrotor()
        Q = np.diag([10.0] * 3 + [1.0] * 3 + [1.0] * 4 + [2.0] * 3)  # as in expe/main_quadrotor_*
        R, Qf = np.eye(m.nu), 10 * Q
    else:
        from dyn.rocket import Rocket
        from expe.main_rocket_compare_closed_loop import _cost_matrices
        m = Rocket()
        Q, R, Qf = _cost_matrices()
    g = np.asarray(m.g, dtype=float).reshape(-1)
    n = m.nx + m.nu
    ub, lb = g[:n], -g[n:2 * n]
    return m, ub[:m.nx], lb[:m.nx], ub[m.nx:], lb[m.nx:], Q, R, Qf


def _cost(X, U, Q, R, Qf):
    J = sum(float(X[:, t] @ Q @ X[:, t] + U[:, t] @ R @ U[:, t]) for t in range(U.shape[1]))
    return J + float(X[:, -1] @ Qf @ X[:, -1])


def _violation(X, U, xu, xl, uu, ul):
    vx = np.maximum(X - xu[:, None], 0) + np.maximum(xl[:, None] - X, 0)
    vu = np.maximum(U - uu[:, None], 0) + np.maximum(ul[:, None] - U, 0)
    return float(vx.max(initial=0.0)), float(vu.max(initial=0.0)), int((vx > TOL).any(axis=0).sum()), int((vu > TOL).any(axis=0).sum())


def _tube(X, Xn, Bx, Un, Bu, xu, xl, uu, ul):
    steps = min(Xn.shape[2], X.shape[1] - 1)
    excess = []
    for t in range(steps):
        z1, b1 = Xn[:, 1, t], np.abs(Bx[:, 1, t])
        e = np.abs(X[:, t + 1] - z1) - b1
        # normalize by the tube half-width (+ small floor) to get a relative excess
        excess.append(float(np.max(e / np.maximum(b1, 1e-9))))
    excess = np.array(excess)
    contained = int((excess <= 1e-6).sum())
    if not np.any(Bx[:, 1:, :steps]):
        # fast-SLS converged on the first nominal QP (all constraint duals zero -> no Riccati
        # backward pass), so no tube was computed and the back-offs are returned as zeros.
        contained = -1
    # tightened nominal inside constraints, stages k = 0..N-1 (the terminal stage is reported
    # separately: the rocket/quadrotor implementations omit the terminal constraints, Sec. VI-B)
    Xs, Bs = Xn[:, :-1, :], np.abs(Bx[:, :-1, :])
    tight_x = Xs + Bs - xu[:, None, None]
    tight_xl = xl[:, None, None] - (Xs - Bs)
    tight_u = Un + np.abs(Bu) - uu[:, None, None]
    tight_ul = ul[:, None, None] - (Un - np.abs(Bu))
    tight_max = float(max(tight_x.max(), tight_xl.max(), tight_u.max(), tight_ul.max()))
    term = float(max((Xn[:, -1, :] + np.abs(Bx[:, -1, :]) - xu[:, None]).max(),
                     (xl[:, None] - (Xn[:, -1, :] - np.abs(Bx[:, -1, :]))).max()))
    return contained, steps, float(excess.max()) if steps else 0.0, tight_max, term


def analyze_robust(system, name, Qover=None):
    path, d = _latest(name)
    if d is None:
        return None
    m, xu, xl, uu, ul, Q, R, Qf = _model(system)
    X = d["state_trajectory"]
    U = d["input_trajectory"]
    Xn, Bx = d["nominal_trajectory_x"], d["backoff_trajectory_x"]
    Un, Bu = d["nominal_trajectory_u"], d["backoff_trajectory_u"]
    vx, vu, nvx, nvu = _violation(X, U, xu, xl, uu, ul)
    cont, steps, exc, tight, term = _tube(X, Xn, Bx, Un, Bu, xu, xl, uu, ul)
    tj, tq, tr = (np.asarray(d[k]).ravel() for k in ("t_jac", "t_qp", "t_riccati"))
    # step 0 includes JIT warm-up; report mean over steps >= 1 as well
    res = dict(system=system, file=os.path.basename(path), N=int(d["N"]), steps=int(X.shape[1]),
               max_state_violation=vx, max_input_violation=vu, steps_state_violated=nvx,
               steps_input_violated=nvu, tube_contained=cont, tube_checked=steps,
               tube_max_rel_excess=exc, tightened_nominal_max_excess=tight,
               tightened_terminal_max_excess=term,
               t_jac_ms=float(np.mean(tj[1:])), t_riccati_ms=float(np.mean(tr[1:])),
               t_qp_ms=float(np.mean(tq[1:])),
               t_total_ms_mean=float(np.mean((tj + tq + tr)[1:])),
               t_total_ms_max=float(np.max((tj + tq + tr)[1:])),
               closed_loop_cost=_cost(X[:, :U.shape[1] + 1], U, Q, R, Qf))
    return res


def analyze_compare():
    path, d = _latest("rockETH_robust_vs_soft_closed_loop")
    if d is None:
        return None
    m, xu, xl, uu, ul, Q, R, Qf = _model("rocket")
    out = dict(system="rocket-compare", file=os.path.basename(path), N=int(d["N"]))
    for p, lab in (("r", "robust"), ("s", "soft")):
        X, U = d[p + "_state_trajectory"], d[p + "_input_trajectory"]
        vx, vu, nvx, nvu = _violation(X, U, xu, xl, uu, ul)
        out[lab] = dict(max_state_violation=vx, max_input_violation=vu, steps_state_violated=nvx,
                        steps_input_violated=nvu,
                        cost_total=float(d["J" + p + "_total"]))
        if p == "r":
            cont, steps, exc, tight, term = _tube(X, d["r_nominal_trajectory_x"], d["r_backoff_trajectory_x"],
                                            d["r_nominal_trajectory_u"], d["r_backoff_trajectory_u"],
                                            xu, xl, uu, ul)
            out[lab].update(tube_contained=cont, tube_checked=steps, tube_max_rel_excess=exc,
                            tightened_nominal_max_excess=tight, tightened_terminal_max_excess=term)
    return out


def _tubestr(r):
    if r["tube_contained"] < 0:
        return "n/a (no tube computed: constraints inactive, back-offs = 0)"
    return f"{r['tube_contained']}/{r['tube_checked']} (max rel excess {r['tube_max_rel_excess']:.3g})"


NAMES = {"pendulum": "pendulum_robust_closed_loop", "quadrotor": "quadrotor_robust_closed_loop",
         "rocket": "rockETH_robust_closed_loop"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--systems", nargs="*", default=["pendulum", "quadrotor", "rocket", "rocket-compare"])
    ap.add_argument("--N", type=int, default=None, help="only use result files with this horizon")
    a = ap.parse_args()
    global ONLY_N
    ONLY_N = a.N
    results = []
    for s in a.systems:
        r = analyze_compare() if s == "rocket-compare" else analyze_robust(s, NAMES[s])
        if r is None:
            print(f"[analyze] {s}: no results")
            continue
        results.append(r)
        if s == "rocket-compare":
            rr, ss = r["robust"], r["soft"]
            print(f"[analyze] rocket-compare N={r['N']}: robust: max viol x={rr['max_state_violation']:.3g} "
                  f"u={rr['max_input_violation']:.3g} (violating steps {rr['steps_state_violated']}+{rr['steps_input_violated']}), "
                  f"tube {_tubestr(rr)}, cost={rr['cost_total']:.2f} | "
                  f"soft: max viol x={ss['max_state_violation']:.3g} u={ss['max_input_violation']:.3g} "
                  f"(violating steps {ss['steps_state_violated']}+{ss['steps_input_violated']}), cost={ss['cost_total']:.2f}")
        else:
            print(f"[analyze] {s} N={r['N']} steps={r['steps']}: constraint viol x={r['max_state_violation']:.3g} "
                  f"u={r['max_input_violation']:.3g}; tube containment {_tubestr(r)}; "
                  f"tightened nominal excess k<N {r['tightened_nominal_max_excess']:.3g} (k=N {r['tightened_terminal_max_excess']:.3g}); "
                  f"times[ms] jac={r['t_jac_ms']:.2f} ricc={r['t_riccati_ms']:.2f} qp={r['t_qp_ms']:.2f} "
                  f"total mean={r['t_total_ms_mean']:.2f} max={r['t_total_ms_max']:.2f}; cost={r['closed_loop_cost']:.2f}")
    out = results_dir("summary") / f"summary{('_' + a.tag) if a.tag else ''}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[analyze] wrote {out}")


if __name__ == "__main__":
    main()
