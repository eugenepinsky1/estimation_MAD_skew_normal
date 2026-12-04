"""Round 2 (R1, comment 2): MDPDE (beta = 0.5) from single starting values.

Samples are regenerated with the seeds of the main simulation, so they are the
samples of Table 9 (n = 500, left-tail outliers at k = 5 IQRs)."""
import json, time, numpy as np
from scipy.optimize import minimize
from scipy.stats import skewnorm
import snlib as S
from sim import contaminate, seed_of

STARTS = ["WQ-MAD", "MLE", "Symmetric", "QM"]


def start_values(y):
    Q = S.quartiles(y)
    md = np.median(np.abs(y - Q[1]))
    return {"WQ-MAD": S.wqmad_fit(y), "MLE": S.ml_fit(y), "Symmetric": np.array([Q[1], 1.4826 * md, 0.0, 0.0]),
            "QM": S.qm_fit(y)}


def run_one(y, st, T, beta=0.5):
    a0 = st[2] if np.isfinite(st[2]) else np.sign(st[2]) * S.ALIM
    x0 = np.array([st[0], np.log(st[1]), np.clip(np.arctan(a0), -S.THLIM, S.THLIM)])
    r = minimize(S._dpd_obj, x0, args=(y, beta, T), jac=True, method="L-BFGS-B",
                 bounds=[(None, None), (None, None), (-S.THLIM, S.THLIM)], options=dict(maxiter=500, gtol=1e-9))
    m, ls, th = r.x
    return dict(ok=bool(r.success), nit=int(r.nit), nfev=int(r.nfev), fun=float(r.fun),
                est=np.array([m, np.exp(ls), np.tan(th), np.sin(th)]))


def main(R=500):
    T = S.dpd_table(0.5)
    out = {}
    for al in [3, 1]:
        ref = S.ref_quantiles_sn(0, 1, al)
        for e in [0, 0.01, 0.025, 0.05, 0.10]:
            kind = "none" if e == 0 else "L"
            key = f"main_a{al}_n500_e{e}_{kind}" if e else f"main_a{al}_n500_e0_none"
            rng = np.random.default_rng(seed_of(key))
            rec = {s: dict(ok=[], nit=[], nfev=[], gap=[], w1=[], wrong=[], local=[]) for s in STARTS + ["Default"]}
            t0 = time.time()
            for r in range(R):
                y = skewnorm.rvs(al, size=500, random_state=rng)
                y = contaminate(y, al, e, kind, 5.0, rng)
                sv = start_values(y)
                res = {s: run_one(y, sv[s], T) for s in STARTS}
                three = min((res[s] for s in ["WQ-MAD", "QM", "Symmetric"]), key=lambda v: v["fun"])
                res["Default"] = dict(three, nit=sum(res[s]["nit"] for s in ["WQ-MAD", "QM", "Symmetric"]),
                                      nfev=sum(res[s]["nfev"] for s in ["WQ-MAD", "QM", "Symmetric"]),
                                      ok=all(res[s]["ok"] for s in ["WQ-MAD", "QM", "Symmetric"]))
                best = min(v["fun"] for v in res.values())
                for s, v in res.items():
                    q = rec[s]
                    q["ok"].append(v["ok"]); q["nit"].append(v["nit"]); q["nfev"].append(v["nfev"])
                    gap = v["fun"] - best
                    q["gap"].append(gap)
                    q["local"].append(gap > 1e-7 * max(1.0, abs(best)))
                    q["w1"].append(S.w1_sn(v["est"], ref)); q["wrong"].append(not (v["est"][2] > 0))
            summ = {}
            for s in STARTS + ["Default"]:
                q = rec[s]
                summ[s] = dict(conv=100 * np.mean(q["ok"]), nit_med=float(np.median(q["nit"])),
                               nit_q90=float(np.quantile(q["nit"], 0.9)), nfev_med=float(np.median(q["nfev"])),
                               local=100 * np.mean(q["local"]), w1=float(np.mean(q["w1"])), wrong=100 * np.mean(q["wrong"]))
            out[f"a{al}_e{e}"] = summ
            print(al, e, f"{time.time() - t0:.0f}s", {s: (round(v['conv'], 1), v['nit_med'], round(v['local'], 1), round(v['w1'], 4), round(v['wrong'], 1)) for s, v in summ.items()}, flush=True)
    json.dump(out, open("results/r2_mdpde_init.json", "w"), indent=1)


if __name__ == "__main__":
    main()
