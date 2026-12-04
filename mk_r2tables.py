"""Round-2 tables: MDPDE starting values (main text) and coverage/length/unbounded (supplement)."""
import json, numpy as np
import os
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "tables") + os.sep
os.makedirs(T, exist_ok=True)
d = json.load(open("results/r2_mdpde_init.json"))
eps = [0, 0.01, 0.025, 0.05, 0.1]
starts = [("WQ-MAD", "\\mbox{WQ-MAD}"), ("QM", "QM"), ("Symmetric", "Symmetric"), ("MLE", "MLE"),
          ("Default", "Three starts")]
L = [r"\begin{table}[H]",
     r"\XRev{\caption{MDPDE ($\beta=0.5$) from different starting values, on the samples of Tables~\ref{tab:mainA} and~\ref{tab:mainC} ($n=500$, left-tail outliers at $k=5$ IQRs, 500 replications). Each cell gives the percentage of samples in which the start leads to a local minimum, i.e.\ an objective value larger than the smallest one reached from the four single starts, followed by the percentage of samples with the wrong sign of $\hat\alpha$. Symmetric: $(\hat Q_2,\,1.4826\,\mathrm{MAD},\,0)$. Three starts: \mbox{WQ-MAD}, QM and symmetric, keeping the smallest objective (the implementation used throughout the paper). It.: median number of L-BFGS-B iterations over the five contamination levels (for three starts, summed over the starts). All runs converged.\label{tab:mdpdeinit}}",
     r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\small",
     r"\begin{tabularx}{\textwidth}{clCCCCCc}", r"\toprule",
     r"$\alpha$ & Start & $\varepsilon=0$ & $0.01$ & $0.025$ & $0.05$ & $0.10$ & It.\\", r"\midrule"]
for al in [3, 1]:
    for i, (s, lab) in enumerate(starts):
        cells = [str(al) if i == 0 else "", lab]
        its = []
        for e in eps:
            r = d[f"a{al}_e{e}"][s]
            cells.append(f"{r['local']:.0f}\\,/\\,{r['wrong']:.0f}")
            its.append(r["nit_med"])
        cells.append(f"{min(its):.0f}--{max(its):.0f}")
        L.append(" & ".join(cells) + r"\\")
    if al == 3:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabularx}}", r"\end{table}"]
open(T + "mdpdeinit.tex", "w").write("\n".join(L))

c = json.load(open("results/r2_cov2.json"))
L = [r"\begin{table}[H]",
     r"\caption{Nominal $95\%$ intervals based on \mbox{WQ-MAD} ($c=1.2$), with and without contamination ($5\%$ of outliers at $k=5$ IQRs in the left (L) or right (R) tail; 1000 replications; same samples as Table~17 of the paper). $\kappa$: coverage (\%) of the $\kappa$-inverted interval for $\alpha$; Unb.: percentage of samples in which that interval is unbounded (it reaches $\pm\kappa_{\max}$, so one endpoint for $\alpha$ is $\pm\infty$); $L_\delta$: its median length on the $\delta$ scale (the full range is $2$); $s$: coverage (\%) of the Wald interval for $s$; $L_s$: its median length.\label{tab:Scov}}",
     r"\footnotesize\setlength{\tabcolsep}{2.2pt}",
     r"\begin{tabular}{cc" + "rrrrr" * 3 + "}", r"\toprule",
     r" & & \multicolumn{5}{c}{\textbf{Clean}} & \multicolumn{5}{c}{\textbf{L, 5\%}} & \multicolumn{5}{c}{\textbf{R, 5\%}}\\",
     r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}\cmidrule(lr){13-17}",
     r"$\alpha$ & $n$ & " + " & ".join([r"$\kappa$ & Unb. & $L_\delta$ & $s$ & $L_s$"] * 3) + r"\\", r"\midrule"]
for al in [0, 0.1, 0.5, 1, 3, 5, 8]:
    for n in [100, 250, 500, 1000, 2000]:
        cells = [str(al) if n == 100 else "", str(n)]
        for kd in ["none", "L", "R"]:
            v = c[f"cov_a{al}_n{n}_{kd}"]["WQ-MAD"]
            cells += [f"{v['cov_k']:.1f}", f"{v['unb']:.1f}", f"{v['len_d']:.2f}", f"{v['cov_s']:.1f}", f"{v['len_s']:.3f}"]
        L.append(" & ".join(cells) + r"\\")
    if al != 8:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(T + "Scov.tex", "w").write("\n".join(L))
print("ok")
