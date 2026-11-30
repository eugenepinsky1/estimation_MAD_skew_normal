"""Model misspecification (R1 comment 6): fit SN by every method to non-SN data.

Accuracy is the W1 distance between the fitted SN and the data-generating
distribution G, compared with the smallest W1 attainable by any SN
(the W1 projection of G onto the SN family).
"""
import json, time, numpy as np
from scipy.stats import skewnorm, t as tdist, norm
from scipy.optimize import minimize
from scipy.special import stdtr
import snlib as S
from sim import seed_of, METH

U = S._U
XG = np.linspace(-60, 60, 1_200_001)


def quantiles_from_pdf(pdf):
    p = pdf(XG)
    c = np.cumsum(p) * (XG[1] - XG[0])
    c /= c[-1]
    keep = np.concatenate([[True], np.diff(c) > 0])
    return lambda u: np.interp(u, c[keep], XG[keep])


def st_pdf(x, al, nu):
    return 2 * tdist.pdf(x, nu) * stdtr(nu + 1, al * x * np.sqrt((nu + 1) / (x * x + nu)))


def st_rvs(al, nu, n, rng):
    d = al / np.sqrt(1 + al * al)
    z0, z1 = np.abs(rng.standard_normal(n)), rng.standard_normal(n)
    x = d * z0 + np.sqrt(1 - d * d) * z1
    return x / np.sqrt(rng.chisquare(nu, n) / nu)


B = 1 / np.sqrt(2)  # Laplace scale with unit variance


def sl_pdf(x, al):
    g = np.exp(-np.abs(x) / B) / (2 * B)
    G = np.where(al * x < 0, 0.5 * np.exp(al * x / B), 1 - 0.5 * np.exp(-al * x / B))
    return 2 * g * G


def sl_rvs(al, n, rng):
    z = rng.laplace(0, B, n)
    u = rng.laplace(0, B, n)
    return np.where(u <= al * z, z, -z)


def mix_pdf(x):
    return 0.8 * norm.pdf(x) + 0.2 * norm.pdf(x, 1.5, 1.5)


def mix_rvs(n, rng):
    k = rng.random(n) < 0.2
    return np.where(k, rng.normal(1.5, 1.5, n), rng.standard_normal(n))


SIG_LN = 0.25


def ln_pdf(x):
    # Y = (exp(sigma Z) - 1) / sigma
    v = 1 + SIG_LN * x
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, norm.pdf(np.log(np.maximum(v, 1e-300)) / SIG_LN) / v, 0.0)


def ln_rvs(n, rng):
    return (np.exp(SIG_LN * rng.standard_normal(n)) - 1) / SIG_LN


DISTS = {
    "ST5": (lambda x: st_pdf(x, 3, 5), lambda n, r: st_rvs(3, 5, n, r)),
    "ST10": (lambda x: st_pdf(x, 3, 10), lambda n, r: st_rvs(3, 10, n, r)),
    "SL": (lambda x: sl_pdf(x, 3), lambda n, r: sl_rvs(3, n, r)),
    "Mix": (mix_pdf, mix_rvs),
    "LN": (ln_pdf, ln_rvs),
    "SN3": (lambda x: S.f0(x, 3), lambda n, r: skewnorm.rvs(3, size=n, random_state=r)),
}


def mad_kurt_pop(qf):
    u = (np.arange(200000) + 0.5) / 200000
    q = qf(u)
    q1, q2, q3 = qf(np.array([0.25, 0.5, 0.75]))
    H = np.mean(np.abs(q - q2))
    HL = 2 * np.mean(np.abs(q[u < 0.5] - q1)) * 0.5
    HR = 2 * np.mean(np.abs(q[u > 0.5] - q3)) * 0.5
    return (HL + HR) / (2 * H)


def mad_kurt_sample(y):
    y = np.sort(y)
    q1, q2, q3 = S.quartiles(y)
    H = np.mean(np.abs(y - q2))
    lo, hi = y[y <= q2], y[y >= q2]
    HL = np.mean(np.abs(lo - np.median(lo)))
    HR = np.mean(np.abs(hi - np.median(hi)))
    return (HL + HR) / (2 * H)


def w1_projection(refq):
    def f(p):
        return S.w1_sn(np.array([p[0], np.exp(p[1]), np.tan(p[2]), 0]), refq)
    best = None
    for st in [(0, 0, 1.2), (0, 0, 0.5), (-0.5, 0.3, 1.4), (0.5, 0, -0.5)]:
        r = minimize(f, st, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    return best.fun, [p[0], np.exp(p[1]), np.tan(p[2])]


def run(R=500):
    out = {}
    for name, (pdf, rvs) in DISTS.items():
        qf = quantiles_from_pdf(pdf)
        refq = qf(U)
        floor, proj = w1_projection(refq)
        K = mad_kurt_pop(qf)
        q = qf(np.array([0.25, 0.5, 0.75]))
        out[name] = dict(floor=floor, proj=proj, K=K, iqr=float(q[2] - q[0]))
        for n in [250, 1000]:
            key = f"mis_{name}_n{n}"
            rng = np.random.default_rng(seed_of(key))
            t0 = time.time()
            W = np.zeros((R, len(METH)))
            D = np.zeros((R, len(METH)))
            Ks = np.zeros(R)
            for r in range(R):
                y = rvs(n, rng)
                Ks[r] = mad_kurt_sample(y)
                for i, m in enumerate(METH):
                    est = S.METHODS[m](y)
                    W[r, i] = S.w1_sn(est, refq)
                    D[r, i] = est[3]
            out[name][str(n)] = dict(w1=np.nanmean(W, 0).tolist(), w1_se=(np.nanstd(W, 0) / np.sqrt(R)).tolist(),
                                     neg=(D < 0).mean(0).tolist(), K_mean=float(Ks.mean()), K_sd=float(Ks.std()),
                                     K_gt=float(np.mean(Ks > 0.597)))
            np.savez_compressed(f"results/raw/{key}.npz", W=W, D=D, K=Ks)
            print(key, f"{time.time() - t0:.0f}s floor={floor:.4f} K={K:.4f}", np.round(out[name][str(n)]["w1"], 3), flush=True)
    out["methods"] = METH
    json.dump(out, open("results/misspec.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    run()
