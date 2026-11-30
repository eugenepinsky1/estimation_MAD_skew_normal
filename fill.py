"""Compute the numbers quoted in the text of Section 7 and check the comparative claims."""
import json, numpy as np

O = json.load(open("results/sim_summary.json"))
C = json.load(open("results/coverage.json"))
MS = json.load(open("results/misspec.json"))
P = json.load(open("results/plug_sim.json"))
k = lambda al, n, e, kd: f"main_a{al}_n{n}_e{e}_{kd}" if e else f"main_a{al}_n{n}_e0_none"
m = lambda key, meth, meas: O[key]["m"][meth][meas]
F = {}
F["mleL1"] = f"{m(k(3, 500, 0.01, 'L'), 'MLE', 'wrong'):.0f}"
F["lmL1"] = f"{m(k(3, 500, 0.01, 'L'), 'LM', 'wrong'):.0f}"
rat = [m(k(3, 500, 0.05, kd), mm, "w1") / m(k(3, 500, 0.05, kd), "WQ-MAD", "w1") for kd in "LRB" for mm in ["MLE", "MoM", "LM"]]
F["nonrob"] = (min(rat), max(rat))
ws = [m(k(1, 500, e, kd), mm, "wrong") for kd in "LRB" for e in [0.01, 0.025, 0.05, 0.1] for mm in ["Scr+MLE", "MDPDE"]]
F["scrmdpdeA1"] = f"{max(ws):.0f}"
cnt = tot = 0
for al in [0.5, 1, 3, 5]:
    for kd in "LRB":
        for e in [0.01, 0.025, 0.05, 0.1]:
            tot += 1
            cnt += m(k(al, 500, e, kd), "WQ-MAD", "rmse_d") < m(k(al, 500, e, kd), "QM", "rmse_d")
F["wqqmdelta"] = f"{cnt}"
F["wqqmdelta_tot"] = tot
cnt = tot = 0
for al in [1, 3, 5]:
    for n in [100, 250, 500, 1000]:
        for kd in "LRB":
            for e in [0.01, 0.025, 0.05, 0.1]:
                key = k(al, n, e, kd)
                tot += 1
                cnt += m(key, "Q-MAD", "w1") < min(m(key, x, "w1") for x in ["MLE", "MoM", "LM"])
F["qmadwins"] = f"{cnt}"
F["qmadwins_tot"] = tot
for mm, nm in [("WQ-MAD", "wqL10"), ("Q-MAD", "qmadL10"), ("QM", "qmL10")]:
    F[nm] = f"{m(k(3, 500, 0.1, 'L'), mm, 'wrong'):.1f}"
F["weakmle"] = f"{m(k(0.5, 500, 0, 'none'), 'MLE', 'rmse_d'):.2f}"
F["weakwq"] = f"{m(k(0.5, 500, 0, 'none'), 'WQ-MAD', 'rmse_d'):.2f}"
for mm, nm in [("WQ-MAD", "distk1"), ("MLE", "distk1mle"), ("MDPDE", "distk1md")]:
    F[nm] = f"{O['dist_a1_L_k1']['m'][mm]['wrong']:.0f}\\%"
F["kdet"] = (100 * MS["ST5"]["1000"]["K_gt"], 100 * MS["SL"]["1000"]["K_gt"])
kc = [100 * C[f"cov_a{al}_n{n}_none"][mm]["0.95"]["k"] for al in [0, 0.1, 0.5, 1, 3, 5, 8] for n in [100, 250, 500, 1000, 2000] for mm in ["Q-MAD", "WQ-MAD"]]
F["kcovrange"] = (min(kc), max(kc))
reach = None
for n in [100, 250, 500, 1000, 2000]:
    r = C[f"cov_a3_n{n}_none"]["WQ-MAD"]["0.95"]
    if r["m"] >= 0.935 and r["s"] >= 0.935:
        reach = n
        break
F["covnreach"] = reach
F["cov_a3"] = {n: (C[f"cov_a3_n{n}_none"]["WQ-MAD"]["0.95"]["m"], C[f"cov_a3_n{n}_none"]["WQ-MAD"]["0.95"]["s"], C[f"cov_a3_n{n}_none"]["WQ-MAD"]["0.95"]["a"]) for n in [100, 250, 500, 1000, 2000]}
F["cov_a0_m"] = [C[f"cov_a0_n{n}_none"][mm]["0.95"]["m"] for n in [100, 250, 500, 1000, 2000] for mm in ["Q-MAD", "WQ-MAD", "MLE"]]
print(json.dumps(F, indent=1, default=str))

# ---- checks of comparative claims
print("\nCHECK (a): MDPDE and Scr+MLE best W1 in every contaminated config at alpha=3 (all n)")
bad = []
for n in [100, 250, 500, 1000]:
    for kd in "LRB":
        for e in [0.01, 0.025, 0.05, 0.1]:
            key = k(3, n, e, kd)
            w = {x: m(key, x, "w1") for x in O[key]["m"]}
            best2 = sorted(w, key=w.get)[:2]
            if set(best2) != {"MDPDE", "Scr+MLE"}:
                bad.append((key, best2))
            for x in ["MDPDE", "Scr+MLE"]:
                p = O[key]["p"][x]
                if n == 500 and p["dw"] / p["dw_se"] < 25:
                    bad.append((key, x, "z<25", p["dw"] / p["dw_se"]))
print(bad)
print("ranges n=500 e=0.05:", [(kd, round(m(k(3, 500, 0.05, kd), 'Scr+MLE', 'w1'), 3), round(m(k(3, 500, 0.05, kd), 'MDPDE', 'w1'), 3), round(m(k(3, 500, 0.05, kd), 'WQ-MAD', 'w1'), 3)) for kd in "LRB"])
print("\nCHECK (b): QM vs WQ-MAD paired dW1 (WQ - QM) at n=500, z-scores")
for al in [0.5, 1, 3, 5]:
    row = []
    for kd in ["none"] + list("LRB"):
        for e in ([0] if kd == "none" else [0.01, 0.025, 0.05, 0.1]):
            p = O[k(al, 500, e, kd)]["p"]["QM"]
            row.append(f"{kd}{e}:{p['dw'] / p['dw_se']:+.0f}")
    print(al, " ".join(row))
print("\nCHECK (c): clean W1 ranking alpha=3 n=500:", sorted(((round(v['w1'], 4), x) for x, v in O[k(3, 500, 0, 'none')]['m'].items())))
print("\nWQ vs WQ1 dW1 alpha=3 n=500 e=0.05:", [round(O[k(3, 500, 0.05, kd)]['p']['WQ-MAD1']['dw'], 4) for kd in "LRB"])
print("\nalpha=1 n=500 wrong sign Scr/MDPDE:", [(kd, e, m(k(1, 500, e, kd), 'Scr+MLE', 'wrong'), m(k(1, 500, e, kd), 'MDPDE', 'wrong')) for kd in "LRB" for e in [0.01, 0.05, 0.1]])
print("\nweak alpha<=0.5 contaminated wrong-sign:", [(al, kd, {x: round(m(k(al, 500, 0.05, kd), x, 'wrong'), 0) for x in ['WQ-MAD', 'QM', 'MLE', 'Scr+MLE', 'MDPDE']}) for al in [0.5] for kd in "LR"])
print("\nboundary clean a3 n500:", {x: m(k(3, 500, 0, 'none'), x, 'bnd') for x in ['Q-MAD', 'WQ-MAD', 'QM']})
print("\nplug:", json.dumps(P, indent=0)[:3000])
