"""Effect of tail contamination on sample shape measures (Table of Section 7)."""
import json, numpy as np
from scipy.stats import skewnorm
import snlib as S
from sim import contaminate, seed_of
from ais_rep import shape_measures

out = {}
for kd, e in [("none", 0), ("L", 0.01), ("L", 0.05), ("R", 0.01), ("R", 0.05)]:
    rng = np.random.default_rng(seed_of(f"shapes_{kd}_{e}"))
    A = []
    for r in range(1000):
        y = contaminate(skewnorm.rvs(3, size=500, random_state=rng), 3, e, kd, 5.0, rng)
        A.append(shape_measures(y))
    out[f"{kd}_{e}"] = {k: (float(np.mean([a[k] for a in A])), float(np.std([a[k] for a in A]))) for k in A[0]}
    print(kd, e, {k: round(v[0], 3) for k, v in out[f"{kd}_{e}"].items()}, flush=True)
json.dump(out, open("results/shapes.json", "w"), indent=1)
