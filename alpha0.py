"""Check of Theorem (alpha = 0): n^(1/6) alpha-hat -> (sigma_kappa Z / c0)^(1/3)."""
import json, numpy as np
import snlib as S
from sim import seed_of
from scipy.stats import norm
th = json.load(open("results/th_mono.json"))
out = {}
for key, c in [("Q-MAD", None), ("WQ-MAD", S.CSTAR)]:
    sk = np.sqrt(th["sigma_kappa2"]["qmad" if c is None else f"wq{c}"]["0"])
    c0 = th["c0_closed"] if c is None else th["c0_tilde"][str(c)]["0.01"]
    A = sk / c0
    for n in [1000, 10000]:
        rng = np.random.default_rng(seed_of(f"alpha0_{key}_{n}"))
        R = 4000
        a = np.array([S.qmad_fit(rng.standard_normal(n), c)[2] for _ in range(R)])
        v = n ** (1 / 6) * a
        fin = np.isfinite(v)
        p = [0.1, 0.25, 0.5, 0.75, 0.9]
        lim = np.cbrt(A * norm.ppf(p))
        emp = np.quantile(np.where(fin, v, np.sign(v) * 1e9), p)
        kh = np.array([0.0])
        out[f"{key}_{n}"] = dict(A=A, emp=emp.tolist(), lim=lim.tolist(), bnd=float(1 - fin.mean()))
        print(key, n, np.round(emp, 3), np.round(lim, 3), 1 - fin.mean(), flush=True)
json.dump(out, open("results/alpha0.json", "w"), indent=1)
