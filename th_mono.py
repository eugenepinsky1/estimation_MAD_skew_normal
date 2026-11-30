"""Proposition 1: c0, kappa', monotonicity verification, range of kappa-tilde, sigma_kappa at 0."""
import json, numpy as np
import snlib as S, theory_core as T
from scipy.stats import norm

out = {}
z = norm.ppf(0.75)
c0 = (4 - np.pi) / (6 * np.pi) * (z * z + 4 * z * norm.pdf(z) - 1)
out["c0_closed"] = c0
out["c0_check"] = {str(a): T.kappa_of(a) / a ** 3 for a in [0.2, 0.1, 0.05, 0.02, 0.01]}

# dkappa/dtheta on a fine grid (closed form), theta = atan(alpha)
th = np.linspace(1e-4, np.pi / 2 - 1e-4, 20001)
g = np.array([T.kappa_prime_closed(np.tan(t))[0] * (1 + np.tan(t) ** 2) for t in th])
h = th[1] - th[0]
g2 = np.abs(np.diff(g, 2)) / h ** 2
r = g / np.sin(th) ** 2  # g ~ 3 c0 tan^2 theta (1+tan^2) near 0
out["mono_qmad"] = dict(N=len(th), min_g=float(g.min()), argmin_theta=float(th[g.argmin()]),
                        min_g_over_sin2=float(r.min()), max_abs_g2=float(g2.max()),
                        lower_bound_on_cells=float(g.min() - h * h * g2.max() / 8),
                        g_at_end=float(g[-1]), g_at_start=float(g[0]),
                        all_pos=bool(np.all(g > 0)))
# boundary constant: kappa_max - kappa(alpha) ~ C / alpha
for a in [50, 100, 200, 400]:
    out.setdefault("boundary_C", {})[str(a)] = float((S.table().kmax - T.kappa_of(a)) * a)

# kappa-tilde: range and monotonicity for several c
rng = {}
for c in [0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 1.0, 1.2, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0]:
    tab = S.ShapeTable(c, N=8001)
    dk = np.diff(tab.kap)
    M = S.SQ2OPI
    rng[str(c)] = dict(kmax=float(tab.kmax), mono=bool(np.all(dk[1:] > 0)), min_dk=float(dk[1:].min()),
                       bound=float(4 * M * c / (1 - 4 * M * c)) if 4 * M * c < 1 else None,
                       max_abs_kappa=float(np.abs(tab.kap).max()))
out["ktilde_range"] = rng
# threshold c at which kappa-tilde_max = kappa_max
from scipy.optimize import brentq
f = lambda c: S.ShapeTable(c, N=11).kmax - S.table().kmax
out["c_threshold"] = brentq(f, 0.05, 1.0, xtol=1e-6)

# Bowley and L-skewness monotone?
B = S.bowley_table(); L = S.ltable()
out["bowley_mono"] = bool(np.all(np.diff(B.b[:-50]) > 0))
out["t3_mono"] = bool(np.all(np.diff(L.t3[:-5]) > 0))

# sigma_kappa^2 (asymptotic variance of sqrt(n) kappa-hat) as function of alpha
sk = {}
for c in [None, 1.0, 1.2]:
    key = "qmad" if c is None else f"wq{c}"
    sk[key] = {str(a): float(T.avar_qmad(a, c)[3, 3]) for a in [0, 0.5, 1, 2, 3, 5, 8]}
out["sigma_kappa2"] = sk
out["c0_tilde"] = {str(c): {str(a): T.kappa_of(a, c) / a ** 3 for a in [0.05, 0.02, 0.01]} for c in [1.0, 1.2]}
json.dump(out, open("results/th_mono.json", "w"), indent=1)
print(json.dumps(out, indent=1))
