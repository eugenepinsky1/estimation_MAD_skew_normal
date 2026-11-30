"""Performance measures from the raw simulation output (results/raw/*.npz)."""
import os, glob, json, numpy as np

RAW = "results/raw/"


def load(key):
    fn = RAW + key + ".npz"
    if not os.path.exists(fn):
        return None
    d = np.load(fn, allow_pickle=True)
    return dict(est=d["est"], methods=list(d["methods"]), al=float(d["al"]), n=int(d["n"]), eps=float(d["eps"]),
                kind=str(d["kind"]), R=int(d["R"]))


def measures(d):
    """Per-method summary; est[..., :] = (m, s, alpha, delta, W1)."""
    E = d["est"]
    al = d["al"]
    dt = al / np.sqrt(1 + al * al)
    out = {}
    for i, m in enumerate(d["methods"]):
        e = E[:, i, :]
        ok = np.isfinite(e[:, 0]) & np.isfinite(e[:, 1])
        mm, ss, aa, dd, w = e[ok].T
        r = dict(fail=100 * (1 - ok.mean()))
        r["bias_m"], r["bias_s"], r["bias_d"] = mm.mean(), (ss - 1).mean(), (dd - dt).mean()
        r["rmse_m"] = np.sqrt(np.mean(mm ** 2))
        r["rmse_s"] = np.sqrt(np.mean((ss - 1) ** 2))
        r["rmse_d"] = np.sqrt(np.mean((dd - dt) ** 2))
        r["wrong"] = 100 * np.mean(~(aa > 0)) if al > 0 else np.nan
        r["mae_a"] = np.median(np.abs(aa - al))
        r["w1"] = w.mean()
        r["w1_se"] = w.std(ddof=1) / np.sqrt(len(w))
        r["bnd"] = 100 * np.mean((np.abs(dd) >= 1 - 1e-12) | (np.abs(aa) >= 99.999))
        out[m] = r
    return out


def paired(d, ref="WQ-MAD", others=("Q-MAD", "QM", "MLE", "Scr+MLE", "MDPDE", "LM", "WQ-MAD1")):
    """Paired differences (ref - other) of W1 and squared errors, with Monte Carlo SEs."""
    E = d["est"]
    M = d["methods"]
    al = d["al"]
    dt = al / np.sqrt(1 + al * al)
    i0 = M.index(ref)
    res = {}
    for o in others:
        j = M.index(o)
        ok = np.all(np.isfinite(E[:, [i0, j], :2]), axis=(1, 2))
        a, b = E[ok, i0, :], E[ok, j, :]
        dw = a[:, 4] - b[:, 4]
        ds = (a[:, 1] - 1) ** 2 - (b[:, 1] - 1) ** 2
        dd = (a[:, 3] - dt) ** 2 - (b[:, 3] - dt) ** 2
        n = ok.sum()
        res[o] = dict(dw=dw.mean(), dw_se=dw.std(ddof=1) / np.sqrt(n), ds=ds.mean(), ds_se=ds.std(ddof=1) / np.sqrt(n),
                      dd=dd.mean(), dd_se=dd.std(ddof=1) / np.sqrt(n))
    return res


def summary_all():
    out = {}
    for fn in sorted(glob.glob(RAW + "*.npz")):
        key = os.path.basename(fn)[:-4]
        if key.startswith(("mis_", "smoke")):
            continue
        d = load(key)
        out[key] = dict(meta=dict(al=d["al"], n=d["n"], eps=d["eps"], kind=d["kind"], R=d["R"]), m=measures(d),
                        p=paired(d) if "WQ-MAD" in d["methods"] else {})
    json.dump(out, open("results/sim_summary.json", "w"), indent=1, default=float)
    import csv
    with open("simulation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["fail", "bias_m", "bias_s", "bias_d", "rmse_m", "rmse_s", "rmse_d", "wrong", "mae_a", "w1", "w1_se", "bnd"]
        w.writerow(["config", "alpha", "n", "eps", "kind", "R", "method"] + cols + ["dW1_vs_WQMAD", "dW1_se"])
        for key, v in out.items():
            for m, r in v["m"].items():
                p = {} if m == "WQ-MAD" else v["p"].get(m, {})
                w.writerow([key, v["meta"]["al"], v["meta"]["n"], v["meta"]["eps"], v["meta"]["kind"], v["meta"]["R"], m]
                           + [f"{r[c]:.6g}" for c in cols] + [f"{-p['dw']:.6g}" if p else "", f"{p['dw_se']:.6g}" if p else ""])
    return out


if __name__ == "__main__":
    o = summary_all()
    print(len(o), "configurations")
