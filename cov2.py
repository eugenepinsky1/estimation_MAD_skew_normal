"""Round 2 (R1, comment 4): coverage and length of Q-MAD / WQ-MAD intervals with and
without contamination, and how often the kappa-inverted interval is unbounded.
Uses the seeds of cov.py, so the samples (and the coverages) are those of Table 17."""
import json, time, numpy as np
from scipy.stats import skewnorm, norm
import snlib as S
from sim import contaminate, seed_of
from cov import sig_at, kappa_of_alpha, delta_of_kappa

z = norm.ppf(0.975)


def run(R=1000):
    out = {}
    for al in [0, 0.1, 0.5, 1, 3, 5, 8]:
        kt = {None: kappa_of_alpha(al, None), S.CSTAR: kappa_of_alpha(al, S.CSTAR)}
        for n in [100, 250, 500, 1000, 2000]:
            for kind, eps in [("none", 0.0), ("L", 0.05), ("R", 0.05)]:
                key = f"cov_a{al}_n{n}_{kind}"
                rng = np.random.default_rng(seed_of(key))
                rec = {m: dict(m=[], s=[], a=[], k=[], len_m=[], len_s=[], len_d=[], unb=[]) for m in ["Q-MAD", "WQ-MAD"]}
                for r in range(R):
                    y = skewnorm.rvs(al, size=n, random_state=rng)
                    y = contaminate(y, al, eps, kind, 5.0, rng)
                    for mth, c, sk in [("Q-MAD", None, "qmad"), ("WQ-MAD", S.CSTAR, "wqs")]:
                        est = S.qmad_fit(y, c)
                        kh = S.kappa_hat(y, c)
                        V = sig_at(sk, est[2])
                        tab = S.table(c)
                        q = rec[mth]
                        q["m"].append(abs(est[0]) <= z * est[1] * np.sqrt(V[0, 0] / n))
                        q["s"].append(abs(est[1] - 1) <= z * est[1] * np.sqrt(V[1, 1] / n))
                        q["a"].append(bool(np.isfinite(est[2]) and abs(est[2] - al) <= z * np.sqrt(V[2, 2] / n)))
                        hw = z * np.sqrt(V[3, 3] / n)
                        q["k"].append(abs(kh - kt[c]) <= hw)
                        q["len_m"].append(2 * z * est[1] * np.sqrt(V[0, 0] / n))
                        q["len_s"].append(2 * z * est[1] * np.sqrt(V[1, 1] / n))
                        q["len_d"].append(delta_of_kappa(kh + hw, tab) - delta_of_kappa(kh - hw, tab))
                        q["unb"].append(kh + hw >= tab.kmax or kh - hw <= -tab.kmax)
                out[key] = {m: dict(cov_m=100 * np.mean(q["m"]), cov_s=100 * np.mean(q["s"]), cov_a=100 * np.mean(q["a"]),
                                    cov_k=100 * np.mean(q["k"]), len_m=float(np.nanmedian(q["len_m"])),
                                    len_s=float(np.nanmedian(q["len_s"])), len_d=float(np.median(q["len_d"])),
                                    unb=100 * np.mean(q["unb"])) for m, q in rec.items()}
                print(key, {m: (round(v['cov_k'], 1), round(v['unb'], 1)) for m, v in out[key].items()}, flush=True)
                json.dump(out, open("results/r2_cov2.json", "w"), indent=1)


if __name__ == "__main__":
    run()
