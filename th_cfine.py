import json, sys, time, numpy as np
import snlib as S, theory_core as T
from th_main import dd
CF = [0.25, 0.5, 0.75, 0.9, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.5, 2.0, 3.0, None]
als = [0.5, 1, 2, 3, 5]
epss = [0.01, 0.025, 0.05, 0.10]
out = dict(c=CF, al=als, eps=epss, var={}, bias={})
for c in CF:
    t0 = time.time()
    for al in als:
        V = T.avar_qmad(al, c)
        xi, _ = T.consts(al)
        iqr = xi[2] - xi[0]
        out["var"][f"{c}_{al}"] = dict(s=V[1, 1], d=V[2, 2] * dd(al) ** 2, m=V[0, 0])
        xs = np.concatenate([np.linspace(xi[0] - 15 * iqr, xi[2] + 15 * iqr, 241), np.linspace(xi[0], xi[2], 121)])
        for e in epss:
            B = np.array([[*(lambda r: (r[0], r[1] - 1, r[3] - al / np.sqrt(1 + al * al)))(T.func_qmad(al, e, float(x), c)[0])] for x in xs])
            out["bias"][f"{c}_{al}_{e}"] = dict(m=float(np.max(np.abs(B[:, 0]))), s=float(np.max(np.abs(B[:, 1]))), d=float(np.max(np.abs(B[:, 2]))))
    print(c, round(time.time() - t0), flush=True)
json.dump(out, open("results/cfine.json", "w"), indent=1)
