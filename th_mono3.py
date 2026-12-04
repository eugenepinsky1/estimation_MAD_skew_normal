"""Round 2: closed-form derivative of the WQ-MAD shape function and monotonicity check
with error control on the whole interval (Proposition 2(c))."""
import json, numpy as np
import snlib as S


def kt_and_prime(al, c):
    """kappa-tilde(alpha) and its alpha-derivative in closed form, vectorised (alpha >= 0)."""
    al = np.asarray(al, float)
    xi, _ = S.quart_consts(al)
    a = al[:, None]
    f = S.f0(xi, a)
    dxi = -S.dF0_dal(xi, a) / f                      # xi_j'
    tau = c * (xi[:, 2] - xi[:, 0])
    dtau = c * (dxi[:, 2] - dxi[:, 0])
    t = tau[:, None]
    H = lambda x: S.H(x, a)
    D = t + H(xi) - 0.5 * (H(xi + t) + H(xi - t))
    Fp, Fm = S.F0(xi + t, a), S.F0(xi - t, a)
    aj = 2 * S.P - Fp - Fm                             # d/d(point)
    bj = 1 - Fp + Fm                                   # d/d(tau)
    dHa = lambda x: S.dH_dal(x, a)
    dD = aj * dxi + bj * dtau[:, None] + dHa(xi) - 0.5 * (dHa(xi + t) + dHa(xi - t))
    k = (D[:, 2] - D[:, 0]) / D[:, 1]
    kp = ((dD[:, 2] - dD[:, 0]) - k * dD[:, 1]) / D[:, 1]
    return k, kp


if __name__ == "__main__":
    out = {}
    c = S.CSTAR
    # 1. check closed form against central differences
    al = np.array([0.3, 1.0, 3.0, 10.0, 50.0])
    k, kp = kt_and_prime(al, c)
    h = 1e-5
    num = (kt_and_prime(al + h, c)[0] - kt_and_prime(al - h, c)[0]) / (2 * h)
    out["check_rel_err"] = float(np.max(np.abs(kp - num) / np.abs(num)))
    # 2. behaviour at the ends
    for a in [1e2, 1e3, 1e4, 1e5]:
        k1, kp1 = kt_and_prime(np.array([a]), c)
        out.setdefault("end", {})[str(a)] = dict(gap_times_alpha=float((S.table(c).kmax - k1[0]) * a),
                                                 gap_times_alpha2=float((S.table(c).kmax - k1[0]) * a * a),
                                                 dk_dtheta=float(kp1[0] * (1 + a * a)))
    print(json.dumps(out, indent=1))
    json.dump(out, open("results/r2_mono3_probe.json", "w"), indent=1)


def verify(c, N=200001, eps=1e-4):
    th = np.linspace(eps, np.pi / 2 - eps, N)
    al = np.tan(th)
    k, kp = kt_and_prime(al, c)
    g = kp * (1 + al ** 2)
    r = g / (np.sin(th) ** 2 * np.cos(th))
    hh = th[1] - th[0]
    r2 = np.abs(np.diff(r, 2)) / hh ** 2
    return dict(c=c, N=N, theta_range=[eps, float(np.pi / 2 - eps)], r_min=float(r.min()),
                theta_at_min=float(th[r.argmin()]), r_first=float(r[0]), r_last=float(r[-1]),
                max_abs_r2=float(r2.max()), interp_err=float(hh * hh * r2.max() / 8),
                lower_bound=float(r.min() - hh * hh * r2.max() / 8), all_pos=bool(np.all(g > 0)))


def run_verify():
    res = {}
    for c in [1.0, S.CSTAR]:
        res[str(c)] = verify(c)
        print(res[str(c)], flush=True)
    # limits: 3 * c0-tilde at 0 and 2 * C-tilde at pi/2
    res["limit0_3c0"] = {str(c): 3 * float(kt_and_prime(np.array([1e-3]), c)[0][0] / 1e-9) for c in [1.0, S.CSTAR]}
    json.dump(res, open("results/r2_mono3.json", "w"), indent=1)
