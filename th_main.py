"""Population-level computations for the revision. Usage: python th_main.py part [part ...]"""
import sys, json, time, numpy as np
import snlib as S, theory_core as T

R = "results/"


def save(name, obj):
    json.dump(obj, open(R + name + ".json", "w"), indent=1, default=float)


def dd(al):  # d delta / d alpha
    return (1 + al * al) ** -1.5


# --------------------------------------------------------------- avar table
def part_avar():
    rows = []
    for al in [0.5, 1, 2, 3, 5, 8]:
        r = dict(al=al)
        r["Q-MAD"] = np.diag(T.avar_qmad(al))[:3].tolist()
        r["WQ-MAD"] = np.diag(T.avar_qmad(al, S.CSTAR))[:3].tolist()
        r["WQ-MAD1"] = np.diag(T.avar_qmad(al, 1.0))[:3].tolist()
        xi = list(T.consts(al)[0])
        r["QM"] = np.diag(T.avar_generic(T.if_qm, al, xi)).tolist()
        r["MoM"] = np.diag(T.avar_generic(T.if_mom, al)).tolist()
        r["LM"] = np.diag(T.avar_generic(T.if_lm, al)).tolist()
        r["MLE"] = np.diag(T.avar_ml(al)).tolist()
        r["MDPDE"] = np.diag(T.avar_mdpde(al, 0.5)).tolist()
        r["MDPDE25"] = np.diag(T.avar_mdpde(al, 0.25)).tolist()
        rows.append(r)
        print(al, {k: np.round(v, 2) for k, v in r.items() if k != "al"}, flush=True)
    save("avar", rows)


# ------------------------------------------ covariance grids for coverage
def part_sigma():
    th = np.linspace(0, np.pi / 2, 181)
    out = {}
    for key, c in [("qmad", None), ("wq1", 1.0), ("wqs", S.CSTAR)]:
        V = []
        for t in th:
            al = np.tan(t) if t < np.pi / 2 - 1e-9 else 1e6
            if t == 0:
                v = np.full((4, 4), np.nan)
                v[3, 3] = T.avar_qmad(0.0, c)[3, 3]
            else:
                v = T.avar_qmad(al, c)
            V.append(v.tolist())
        out[key] = V
    Vm = []
    for t in th:
        al = np.tan(t) if t < np.pi / 2 - 1e-9 else 1e6
        try:
            Vm.append(T.avar_ml(al).tolist() if t > 0 else np.full((3, 3), np.nan).tolist())
        except Exception:
            Vm.append(np.full((3, 3), np.nan).tolist())
    out["mle"] = Vm
    out["theta"] = th.tolist()
    save("sigma_grid", out)


# ----------------------------------------------------- truncation constant c
CGRID = [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, None]


def part_cgrid():
    als = [0.5, 1, 2, 3, 5]
    epss = [0.01, 0.025, 0.05, 0.10]
    out = dict(c=[str(c) for c in CGRID], al=als, eps=epss, var={}, bias={})
    for c in CGRID:
        t0 = time.time()
        for al in als:
            V = T.avar_qmad(al, c)
            xi, _ = T.consts(al)
            iqr = xi[2] - xi[0]
            out["var"][f"{c}_{al}"] = dict(s=V[1, 1], d=V[2, 2] * dd(al) ** 2, m=V[0, 0])
            xs = np.concatenate([np.linspace(xi[0] - 15 * iqr, xi[2] + 15 * iqr, 361), xi + 1e-9, xi - 1e-9])
            for e in epss:
                B = []
                for x in xs:
                    est, k = T.func_qmad(al, e, float(x), c)
                    B.append([est[0], est[1] - 1, est[3] - al / np.sqrt(1 + al * al)])
                B = np.array(B)
                out["bias"][f"{c}_{al}_{e}"] = dict(m=float(np.max(np.abs(B[:, 0]))), s=float(np.max(np.abs(B[:, 1]))),
                                                    d=float(np.max(np.abs(B[:, 2]))))
        print("c", c, time.time() - t0, flush=True)
    save("cgrid", out)


# ------------------------------------------------- sign change fractions
def eps_star(fun, lo=0.0, hi=0.4, tol=2.5e-4, grid=None):
    """Smallest eps in (0, hi] with fun(eps) < 0 (delta-hat negative)."""
    if grid is None:
        grid = np.arange(0.0025, hi + 1e-9, 0.0025)
    prev = 0.0
    for e in grid:
        if fun(e) < 0:
            a, b = prev, e
            while b - a > tol:
                mid = 0.5 * (a + b)
                if fun(mid) < 0:
                    b = mid
                else:
                    a = mid
            return 0.5 * (a + b)
        prev = e
    return None


def part_sign():
    als = [0.25, 0.5, 1, 1.5, 2, 3, 5, 8]
    meth = {
        "Q-MAD": lambda al, e, x: T.func_qmad(al, e, x)[0][3],
        "WQ-MAD": lambda al, e, x: T.func_qmad(al, e, x, S.CSTAR)[0][3],
        "WQ-MAD1": lambda al, e, x: T.func_qmad(al, e, x, 1.0)[0][3],
        "QM": lambda al, e, x: T.func_qm(al, e, x)[3],
        "LM": lambda al, e, x: T.func_lm(al, e, x)[3],
        "MoM": lambda al, e, x: T.func_mom(al, e, x)[3],
        "MLE": lambda al, e, x: T.func_ml(al, e, x)[0][3],
        "Scr+MLE": lambda al, e, x: T.func_scr_ml(al, e, x)[0][3],
        "MDPDE": lambda al, e, x: T.func_mdpde(al, e, x)[0][3],
    }
    out = {}
    for k in [5, 2, 1]:
        for al in als:
            xi, _ = T.consts(al)
            x = float(xi[0] - k * (xi[2] - xi[0]))
            for name, f in meth.items():
                t0 = time.time()
                g = None if name not in ("MLE", "Scr+MLE", "MDPDE") else np.concatenate([np.arange(0.0025, 0.05, 0.0025), np.arange(0.05, 0.401, 0.01)])
                es = eps_star(lambda e: f(al, e, x), grid=g)
                out[f"{name}_{al}_k{k}"] = es
                print(k, al, name, es, round(time.time() - t0, 1), flush=True)
    # worst case over left-tail positions x <= q1 (cheap methods)
    for al in als:
        xi, _ = T.consts(al)
        iqr = xi[2] - xi[0]
        xs = np.linspace(xi[0] - 20 * iqr, xi[0], 161)
        for name in ["Q-MAD", "WQ-MAD", "WQ-MAD1", "QM", "LM", "MoM"]:
            f = meth[name]
            es = eps_star(lambda e: min(f(al, e, float(x)) for x in xs))
            out[f"{name}_{al}_worstleft"] = es
            print("worst", al, name, es, flush=True)
    save("sign", out)


# -------------------------------------------- shape boundary (delta-hat = +-1)
def part_boundary():
    out = {}
    est, k = T.func_qmad(3, 0.10, 100.0, 1.0)
    out["R2_example"] = dict(kappa=k, kmax=S.table(1.0).kmax, est=est.tolist())
    est, k = T.func_qmad(3, 0.10, 100.0, S.CSTAR)
    out["R2_example_cstar"] = dict(kappa=k, kmax=S.table(S.CSTAR).kmax, est=est.tolist())
    for c in [None, 1.0, S.CSTAR]:
        for al in [0.5, 1, 2, 3, 5]:
            xi, _ = T.consts(al)
            iqr = xi[2] - xi[0]
            res = {}
            for kk in [2, 5, 10, 50]:
                x = float(xi[2] + kk * iqr)
                f = lambda e: S.table(c).kmax - abs(T.func_qmad(al, e, x, c)[1]) if True else None
                res[str(kk)] = eps_star(f)
            out[f"{c}_{al}"] = res
            print(c, al, res, flush=True)
    # QM
    for al in [0.5, 1, 2, 3, 5]:
        xi, _ = T.consts(al)
        iqr = xi[2] - xi[0]
        res = {}
        for kk in [2, 5, 10, 50]:
            x = float(xi[2] + kk * iqr)
            res[str(kk)] = eps_star(lambda e: 1 - abs(T.func_qm(al, e, x)[3]) - 1e-12)
        out[f"QM_{al}"] = res
    save("boundary", out)


# ------------------------------------------------- remote outliers, Q-MAD
def part_remote():
    out = {}
    al, e = 3, 0.05
    for x in [-5, -10, -20, -50, -100, -1000, -1e4, 10, 20, 50, 100, 1000, 1e4]:
        est, k = T.func_qmad(al, e, float(x))
        ml = T.func_ml(al, e, float(x))[0] if abs(x) <= 1000 else [np.nan] * 4
        lm = T.func_lm(al, e, float(x))
        out[str(x)] = dict(qmad=est.tolist(), kappa=k, s_over_x=est[1] / abs(x), mle=list(ml), lm=lm.tolist(),
                           mle_s_over_x=ml[1] / abs(x))
        print(x, np.round(est, 4), k, est[1] / abs(x), np.round(ml, 3), flush=True)
    out["eps_over_D20"] = e / S.SQ2OPI
    # range of x over which Q-MAD delta bias stays within 0.1
    xs = np.linspace(-200, 200, 4001)
    d0 = al / np.sqrt(1 + al * al)
    db = np.array([T.func_qmad(al, e, float(x))[0][3] - d0 for x in xs])
    ok = np.abs(db) <= 0.10
    out["qmad_within01"] = dict(x=xs.tolist(), db=db.tolist())
    save("remote", out)


# ------------------------------------------------------- bias curves (figure)
def part_bias():
    out = {}
    for al in [1, 3]:
        xs = np.linspace(-10, 15, 201)
        B = {k: [] for k in ["Q-MAD", "WQ-MAD", "WQ-MAD1", "QM", "MoM", "LM", "MLE", "Scr+MLE", "MDPDE"]}
        prev_ml = prev_dp = prev_sc = None
        for x in xs:
            e = 0.05
            B["Q-MAD"].append(T.func_qmad(al, e, x)[0].tolist())
            B["WQ-MAD"].append(T.func_qmad(al, e, x, S.CSTAR)[0].tolist())
            B["WQ-MAD1"].append(T.func_qmad(al, e, x, 1.0)[0].tolist())
            B["QM"].append(T.func_qm(al, e, x).tolist())
            B["MoM"].append(T.func_mom(al, e, x).tolist())
            B["LM"].append(T.func_lm(al, e, x).tolist())
            st = None if prev_ml is None else [prev_ml, (0, 0, al), (0, 0, -al), (-1, 0.5, 3), (1, 0.5, -3)]
            r, prev_ml = T.func_ml(al, e, x, starts=st)
            B["MLE"].append(r.tolist())
            st = None if prev_sc is None else [prev_sc, (0, 0, al), (0, 0, -al), (-1, 0.5, 3), (1, 0.5, -3)]
            r, prev_sc = T.func_scr_ml(al, e, x, starts=st)
            B["Scr+MLE"].append(r.tolist())
            st = None if prev_dp is None else [prev_dp, (0, 0, np.arctan(al)), (0, 0, -np.arctan(al)), (0, 0, 0)]
            r, prev_dp = T.func_mdpde(al, e, x, starts=st)
            B["MDPDE"].append(r.tolist())
        out[str(al)] = dict(x=xs.tolist(), B=B)
        print("bias", al, flush=True)
    save("bias_curves", out)


def part_if():
    al = 3
    y = np.linspace(-6, 10, 1601)
    out = dict(y=y.tolist())
    out["Q-MAD"] = T.if_qmad(y, al)[:3].tolist()
    out["WQ-MAD"] = T.if_qmad(y, al, S.CSTAR)[:3].tolist()
    out["QM"] = T.if_qm(y, al).tolist()
    out["MoM"] = T.if_mom(y, al).tolist()
    out["LM"] = T.if_lm(y, al).tolist()
    out["MLE"] = T.if_ml(y, al).tolist()
    out["MDPDE"] = T.if_mdpde(y, al, 0.5).tolist()
    save("if_curves", out)


# --------------------------------------------------------------- plug-in
def plug_J(al):
    xi, D = T.consts(al)
    J = np.zeros((3, 3))
    for j in range(3):
        J[j] = [-(2 * S.P[j] - 1), D[j] - xi[j] * (2 * S.P[j] - 1), S.dH_dal(xi[j], al)]
    return J


def part_plug():
    from scipy.optimize import brentq, fsolve
    out = {}
    f = lambda a: np.linalg.det(plug_J(a))
    out["alpha_star"] = brentq(f, 1.5, 2.5, xtol=1e-12)
    out["det_signs"] = {str(a): float(f(a)) for a in [0.5, 1, 2, 2.1, 3, 5]}
    # sign check of the plug-in IF by finite perturbation of the population system at alpha=3
    al = 3.0
    xi, D = T.consts(al)

    def solve_plug(q, d, x0):
        def F(th):
            m, ls, a = th
            s = np.exp(ls)
            return [s * S.H((q[j] - m) / s, a) - d[j] for j in range(3)]
        sol = fsolve(F, x0, xtol=1e-13, full_output=True)
        return sol[0], np.max(np.abs(sol[1]["fvec"]))

    e = 1e-5
    res = []
    for yv in [-2.0, 0.5, 2.5]:
        Q = T.mixQ(al, e, yv)
        d = np.array([(1 - e) * S.H(q, al) + e * abs(yv - q) for q in Q])
        th, r = solve_plug(Q, d, [0, 0, al])
        num = (np.array([th[0], np.exp(th[1]) - 1, th[2] - al])) / e
        Jinv = np.linalg.inv(plug_J(al))
        IFp = Jinv @ (np.abs(yv - xi) - D)
        res.append(dict(y=yv, numeric=num.tolist(), plusJinv=IFp.tolist()))
    out["if_sign_check"] = res
    # roots at alpha=3 from many starts
    roots = []
    rng = np.random.default_rng(1)
    for k in range(400):
        x0 = [rng.uniform(-1, 2), np.log(rng.uniform(0.3, 2)), rng.uniform(-8, 8)]
        th, r = solve_plug(xi, D, x0)
        if r < 1e-11:
            t = (round(th[0], 3), round(np.exp(th[1]), 3), round(th[2], 3))
            if t not in roots:
                roots.append(t)
    out["roots_alpha3"] = sorted(roots)
    save("plug", out)
    print(out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        t0 = time.time()
        globals()["part_" + p]()
        print("done", p, time.time() - t0, flush=True)
