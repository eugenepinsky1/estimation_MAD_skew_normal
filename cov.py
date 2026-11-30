"""Coverage of asymptotic confidence intervals (R1 comment 7).

Intervals
---------
Wald (m, s, alpha): theta-hat +- z * sqrt(Sigma_jj(alpha-hat) / n), with the model-based
    asymptotic covariance Sigma(alpha) of Theorem 1 / 2 (scaled by s-hat^2 for m and s).
    A boundary estimate |alpha-hat| = inf gives no finite Wald interval for alpha and
    is counted as non-covering.
kappa-inverted (alpha): {alpha : kappa(alpha) in kappa-hat +- z sigma_kappa(alpha-hat) / sqrt(n)},
    an interval for alpha obtained by monotone inversion; valid at alpha = 0.
MLE Wald: inverse expected Fisher information at the MLE.
"""
import json, time, zlib, numpy as np
from scipy.stats import skewnorm, norm
import snlib as S
from sim import contaminate, seed_of

G = json.load(open("results/sigma_grid.json"))
TH = np.array(G["theta"])
SIG = {k: np.array(G[k]) for k in ["qmad", "wqs", "mle"]}


def sig_at(key, al):
    t = np.arctan(abs(al)) if np.isfinite(al) else np.pi / 2
    A = SIG[key]
    i = min(np.searchsorted(TH, t), len(TH) - 1)
    if i == 0:
        return A[0]
    w = (t - TH[i - 1]) / (TH[i] - TH[i - 1])
    V = (1 - w) * A[i - 1] + w * A[i]
    if al < 0:  # Sigma for -alpha: flip signs of the (m, alpha) cross terms with s fixed
        sg = np.array([-1, 1, -1, -1][:V.shape[0]])
        V = V * np.outer(sg, sg)
    return V


Z = {0.90: norm.ppf(0.95), 0.95: norm.ppf(0.975)}


def kappa_of_alpha(al, c):
    xi, D = S.quart_consts(np.array([abs(al)]), c)
    k = (D[0, 2] - D[0, 0]) / D[0, 1]
    return np.sign(al) * k


def delta_of_kappa(k, tab):
    if abs(k) >= tab.kmax:
        return float(np.sign(k))
    return float(np.sign(k) * np.sin(tab.theta_of_kappa(abs(k))))


def run(R=1000):
    out = {}
    for al in [0, 0.1, 0.5, 1, 3, 5, 8]:
        kt = {None: kappa_of_alpha(al, None), S.CSTAR: kappa_of_alpha(al, S.CSTAR)}
        for n in [100, 250, 500, 1000, 2000]:
            for kind, eps in [("none", 0.0), ("L", 0.05), ("R", 0.05)]:
                key = f"cov_a{al}_n{n}_{kind}"
                rng = np.random.default_rng(seed_of(key))
                t0 = time.time()
                rec = {m: {lv: dict(m=0, s=0, a=0, k=0, len_s=[], len_d=[], bnd=0) for lv in Z} for m in ["Q-MAD", "WQ-MAD", "MLE"]}
                for r in range(R):
                    y = skewnorm.rvs(al, size=n, random_state=rng)
                    y = contaminate(y, al, eps, kind, 5.0, rng)
                    for mth, c, sk in [("Q-MAD", None, "qmad"), ("WQ-MAD", S.CSTAR, "wqs")]:
                        est = S.qmad_fit(y, c)
                        kh = S.kappa_hat(y, c)
                        V = sig_at(sk, est[2])
                        tab = S.table(c)
                        for lv, z in Z.items():
                            q = rec[mth][lv]
                            q["m"] += abs(est[0]) <= z * est[1] * np.sqrt(V[0, 0] / n)
                            q["s"] += abs(est[1] - 1) <= z * est[1] * np.sqrt(V[1, 1] / n)
                            if np.isfinite(est[2]):
                                q["a"] += abs(est[2] - al) <= z * np.sqrt(V[2, 2] / n)
                            else:
                                q["bnd"] += 1
                            hw = z * np.sqrt(V[3, 3] / n)
                            q["k"] += abs(kh - kt[c]) <= hw
                            q["len_s"].append(2 * z * est[1] * np.sqrt(V[1, 1] / n))
                            q["len_d"].append(delta_of_kappa(kh + hw, tab) - delta_of_kappa(kh - hw, tab))
                    if kind == "none":
                        est = S.ml_fit(y)
                        V = sig_at("mle", est[2])
                        for lv, z in Z.items():
                            q = rec["MLE"][lv]
                            q["m"] += abs(est[0]) <= z * est[1] * np.sqrt(V[0, 0] / n)
                            q["s"] += abs(est[1] - 1) <= z * est[1] * np.sqrt(V[1, 1] / n)
                            q["a"] += abs(est[2] - al) <= z * np.sqrt(V[2, 2] / n)
                            q["len_s"].append(2 * z * est[1] * np.sqrt(V[1, 1] / n))
                for mth in rec:
                    for lv in Z:
                        q = rec[mth][lv]
                        q["len_s"] = float(np.median(q["len_s"])) if q["len_s"] else None
                        q["len_d"] = float(np.median(q["len_d"])) if q["len_d"] else None
                        for kk in ["m", "s", "a", "k", "bnd"]:
                            q[kk] = float(q[kk]) / R
                out[key] = rec
                print(key, f"{time.time() - t0:.0f}s", {m: (rec[m][0.95]["s"], rec[m][0.95]["a"], rec[m][0.95]["k"]) for m in rec}, flush=True)
                json.dump({k: {m: {str(l): v for l, v in d.items()} for m, d in r_.items()} for k, r_ in out.items()},
                          open("results/coverage.json", "w"), indent=1)


if __name__ == "__main__":
    run()
