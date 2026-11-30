"""Normalised derivative r(theta) = (dkappa/dtheta) / (sin^2 theta cos theta) and a cell bound."""
import json, numpy as np
import snlib as S

def kprime_vec(al):
    xi, D = S.quart_consts(al)
    f = S.f0(xi, al[:, None])
    dxi = -S.dF0_dal(xi, al[:, None]) / f
    dD = (2 * S.P - 1) * dxi + S.dH_dal(xi, al[:, None])
    k = (D[:, 2] - D[:, 0]) / D[:, 1]
    return ((dD[:, 2] - dD[:, 0]) - k * dD[:, 1]) / D[:, 1], k

out = {}
N = 200001
th = np.linspace(0, np.pi / 2, N)[1:-1]
al = np.tan(th)
kp, k = kprime_vec(al)
g = kp * (1 + al ** 2)
r = g / (np.sin(th) ** 2 * np.cos(th))
h = th[1] - th[0]
r2 = np.abs(np.diff(r, 2)) / h ** 2
out["qmad"] = dict(N=N, r_min=float(r.min()), theta_at_min=float(th[r.argmin()]), r_at_0=float(r[0]), r_at_end=float(r[-1]),
                   max_abs_r2=float(r2.max()), cell_lower_bound=float(r.min() - h * h * r2.max() / 8))
# WQ-MAD c in {0.5, 0.75, 1, 1.25, 1.5, 2}: finite differences on a fine theta grid
for c in [0.5, 0.75, 1.0, 1.2, 1.25, 1.5, 2.0]:
    N2 = 40001
    t2 = np.linspace(0, np.pi / 2, N2)
    a2 = np.append(np.tan(t2[:-1]), np.inf)
    xi, D = S.quart_consts(a2, c)
    kt = (D[:, 2] - D[:, 0]) / D[:, 1]
    hh = t2[1] - t2[0]
    g2 = (kt[2:] - kt[:-2]) / (2 * hh)
    tt = t2[1:-1]
    rr = g2 / (np.sin(tt) ** 2 * np.cos(tt))
    sel = (tt > 0.01) & (tt < np.pi / 2 - 0.01)  # finite differences unreliable at the ends
    rd = np.abs(np.diff(rr[sel], 2)) / hh ** 2
    out[f"wq{c}"] = dict(N=N2, r_min=float(rr[sel].min()), r_first=float(rr[sel][0]), r_last=float(rr[sel][-1]),
                         max_abs_r2=float(rd.max()), cell_lower_bound=float(rr[sel].min() - hh * hh * rd.max() / 8),
                         all_pos=bool(np.all(g2 > 0)))
json.dump(out, open("results/th_mono2.json", "w"), indent=1)
print(json.dumps(out, indent=1))
