"""Plug-in system on clean data (R2 essential comment 2): root location vs root selection.

For each sample all roots of the plug-in system are collected from 14 starting
values.  The 'true-branch' root is the root reached by Newton's method started at
the true parameter (an oracle start).  We record whether the multi-start search
finds it, whether the quartile-consistency rule selects it, and the sign of the
selected and of the true-branch root.
"""
import json, time, numpy as np
from scipy.optimize import fsolve, least_squares
from scipy.stats import skewnorm
import snlib as S
from sim import seed_of


def solve(Q, d, x0):
    """Local least-squares solution of the plug-in system; returns (theta, max |residual|)."""
    def F(th):
        m, ls, a = th
        s = np.exp(ls)
        return np.array([s * S.H((Q[j] - m) / s, a) - d[j] for j in range(3)])
    r = least_squares(F, x0, bounds=([-np.inf, -10, -50], [np.inf, 10, 50]), xtol=1e-13, ftol=1e-13, gtol=1e-13)
    return r.x, float(np.max(np.abs(r.fun)))


def roots_of(y):
    """All distinct local solutions; exact roots are those with residual < 1e-9 * scale."""
    Q = S.quartiles(y)
    d = np.abs(y[:, None] - Q[None, :]).mean(0)
    sc = d[1] / 0.75
    C = []
    for a0 in [-6, -2, -0.5, 0.5, 2, 6, 0.0]:
        for f in [0.75, 1.3]:
            s0 = sc * f
            xi2 = S.ppf0(np.array([0.5]), np.array([a0]))[0]
            th, r = solve(Q, d, [Q[1] - s0 * xi2, np.log(s0), a0])
            if not any(np.allclose(th, t, atol=1e-5) for t, _ in C):
                C.append((th, r))
    tol = 1e-9 * max(1.0, sc)
    roots = [t for t, r in C if r < tol]
    return Q, d, roots, C, tol


def qcons(th, Q):
    m, ls, a = th
    s = np.exp(ls)
    xi = S.ppf0(S.P, np.full(3, a))
    return np.sum((m + s * xi - Q) ** 2)


def run(R=200):
    out = {}
    for n in [100, 500, 2000]:
        for al in [1, 2, 3, 5]:
            key = f"plug_n{n}_a{al}"
            rng = np.random.default_rng(seed_of(key))
            t0 = time.time()
            rec = dict(has_root=0, oracle_root=0, found=0, selected=0, wrong_sel=0, wrong_oracle=0,
                       wrong_sel_oracle_right=0, qmad_wrong=0)
            nroots, dsel, dq = [], [], []
            for r in range(R):
                y = skewnorm.rvs(al, size=n, random_state=rng)
                Q, d, roots, C, tol = roots_of(y)
                nroots.append(len(roots))
                rec["has_root"] += len(roots) > 0
                oth, ores = solve(Q, d, [0.0, 0.0, float(al)])
                rec["oracle_root"] += ores < tol
                cand = roots if roots else [t for t, _ in C]
                found = any(np.allclose(oth, t, atol=1e-4) for t in cand)
                rec["found"] += found
                sel = min(cand, key=lambda t: qcons(t, Q))
                is_sel = np.allclose(sel, oth, atol=1e-4)
                rec["selected"] += is_sel
                ws = not (sel[2] > 0)
                rec["wrong_sel"] += ws
                rec["wrong_oracle"] += not (oth[2] > 0)
                rec["wrong_sel_oracle_right"] += ws and (oth[2] > 0)
                q = S.qmad_fit(y)
                rec["qmad_wrong"] += q[2] <= 0
                dsel.append(sel[2] / np.sqrt(1 + sel[2] ** 2))
                dq.append(q[3])
            for k_ in list(rec):
                rec[k_] = 100.0 * float(rec[k_]) / R
            rec["mean_nroots"] = float(np.mean(nroots))
            dt = al / np.sqrt(1 + al * al)
            rec["rmse_d_plug"] = float(np.sqrt(np.mean((np.array(dsel) - dt) ** 2)))
            rec["rmse_d_qmad"] = float(np.sqrt(np.mean((np.array(dq) - dt) ** 2)))
            out[key] = rec
            print(key, f"{time.time() - t0:.0f}s", {k: round(v, 3) for k, v in rec.items()}, flush=True)
            json.dump(out, open("results/plug_sim.json", "w"), indent=1)


if __name__ == "__main__":
    run()
