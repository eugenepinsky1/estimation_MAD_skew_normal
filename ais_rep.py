"""AIS body-mass-index application (Section 8).

Data: dataset `ais` of the R package sn, version 2.1.3 (CRAN mirror on GitHub,
commit 3fef8aaf), exported to ais_sn.csv with the original row numbers.

1. Fits and bootstrap on the original data.
2. The three fixed decimal-point scenarios of the original submission
   (records 189 and 126 divided by 10; records 189, 126, 182 and 138 divided by 10;
   records 189 and 126 multiplied by 10).
3. The same scenarios repeated over 1000 random choices of the corrupted records.
"""
import json, time, numpy as np, pandas as pd
import snlib as S
from sim import seed_of, METH

df = pd.read_csv("ais_sn.csv")
Y = df["BMI"].to_numpy(float)
ROW = df["row"].to_numpy()
FIX2 = [189, 126]
FIX4 = [189, 126, 182, 138]


def fit_all(y):
    return {m: S.METHODS[m](y) for m in METH}


def w1(a, b):
    return S.w1_sn(a, b[0] + b[1] * S.std_quantiles(b[2]))


def corrupt(rows, op):
    y = Y.copy()
    idx = [int(np.where(ROW == r)[0][0]) for r in rows]
    y[idx] = y[idx] / 10 if op == "div" else y[idx] * 10
    return y


def shape_measures(y):
    from mis import mad_kurt_sample
    mu, sd = y.mean(), y.std()
    g1 = ((y - mu) ** 3).mean() / sd ** 3
    b2 = ((y - mu) ** 4).mean() / sd ** 4
    l1, l2, l3 = S.sample_lmoments(y)
    x = np.sort(y); n = len(x); i = np.arange(n)
    b3 = np.sum(i * (i - 1) * (i - 2) * x) / (n * (n - 1) * (n - 2) * (n - 3))
    b1 = np.sum(i * x) / (n * (n - 1)); b2_ = np.sum(i * (i - 1) * x) / (n * (n - 1) * (n - 2)); b0 = x.mean()
    l4 = 20 * b3 - 30 * b2_ + 12 * b1 - b0
    Q = S.quartiles(y)
    H = np.mean(np.abs(y - Q[1]))
    G = (mu - Q[1]) / H
    return dict(g1=g1, b2=b2, t3=l3 / l2, t4=l4 / l2, G=G, K=mad_kurt_sample(y), kappa=S.kappa_hat(y),
                bowley=(Q[2] + Q[0] - 2 * Q[1]) / (Q[2] - Q[0]))


def main():
    out = {}
    base = fit_all(Y)
    out["fits"] = {m: v.tolist() for m, v in base.items()}
    out["summary"] = dict(n=len(Y), mean=Y.mean(), sd=Y.std(ddof=1), q=S.quartiles(Y).tolist(), min=Y.min(), max=Y.max())
    # bootstrap
    rng = np.random.default_rng(seed_of("ais_boot"))
    B = 500
    bs = {m: [] for m in METH}
    for b in range(B):
        yb = Y[rng.integers(0, len(Y), len(Y))]
        for m in METH:
            bs[m].append(S.METHODS[m](yb))
    out["boot"] = {}
    for m in METH:
        A = np.array(bs[m])
        out["boot"][m] = dict(se_m=float(A[:, 0].std(ddof=1)), se_s=float(A[:, 1].std(ddof=1)), se_d=float(A[:, 3].std(ddof=1)),
                              sign_agree=float(np.mean(np.sign(A[:, 3]) == np.sign(base[m][3]))) * 100)
    # fixed scenarios
    ref = base["MLE"]
    scen = {"div2": (FIX2, "div"), "div4": (FIX4, "div"), "mul2": (FIX2, "mul")}
    out["fixed"] = {}
    out["shapes"] = {"orig": shape_measures(Y)}
    for k, (rows, op) in scen.items():
        y = corrupt(rows, op)
        f = fit_all(y)
        out["fixed"][k] = {m: dict(est=f[m].tolist(), drift=w1(f[m], base[m]), to_ref=w1(f[m], ref)) for m in METH}
        out["fixed"][k]["values"] = [float(Y[ROW == r][0]) for r in rows]
        out["shapes"][k] = shape_measures(y)
    # repeated random draws
    NR = 1000
    out["random"] = {}
    for k, (nrec, op) in {"div2": (2, "div"), "div4": (4, "div"), "mul2": (2, "mul")}.items():
        rng = np.random.default_rng(seed_of("ais_rand_" + k))
        rec = {m: dict(neg=[], drift=[], to_ref=[], d=[]) for m in METH}
        t0 = time.time()
        for r in range(NR):
            rows = rng.choice(ROW, nrec, replace=False)
            y = corrupt(rows, op)
            f = fit_all(y)
            for m in METH:
                rec[m]["neg"].append(f[m][3] < 0)
                rec[m]["drift"].append(w1(f[m], base[m]))
                rec[m]["to_ref"].append(w1(f[m], ref))
                rec[m]["d"].append(f[m][3])
        summ = {}
        for m in METH:
            dr = np.array(rec[m]["drift"]); tr = np.array(rec[m]["to_ref"]); dd = np.array(rec[m]["d"])
            summ[m] = dict(neg=100 * float(np.mean(rec[m]["neg"])), drift_med=float(np.median(dr)),
                           drift_q90=float(np.quantile(dr, 0.9)), toref_med=float(np.median(tr)),
                           toref_q90=float(np.quantile(tr, 0.9)), d_med=float(np.median(dd)))
        out["random"][k] = summ
        print(k, f"{time.time() - t0:.0f}s", {m: (round(v["neg"], 1), round(v["drift_med"], 3)) for m, v in summ.items()}, flush=True)
    json.dump(out, open("results/ais.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    o = main()
    for m in METH:
        print(m, np.round(o["fits"][m], 3), o["boot"][m])
    for k in o["fixed"]:
        print(k, {m: (round(v["est"][3], 3), round(v["drift"], 3)) for m, v in o["fixed"][k].items() if m != "values"})
