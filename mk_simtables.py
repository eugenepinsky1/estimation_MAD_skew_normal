"""Tables and figures from the simulation summaries."""
import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from figs import st, save, STY
from mk_tables import W, pct

O = json.load(open("results/sim_summary.json"))
M8 = ["Q-MAD", "WQ-MAD", "QM", "MoM", "LM", "MLE", "Scr+MLE", "MDPDE"]
HDR = {"Q-MAD": "\\mbox{Q-MAD}", "WQ-MAD": "\\mbox{WQ-MAD}", "WQ-MAD1": "\\mbox{WQ-MAD}$_1$", "Scr+MLE": "Scr+MLE"}
h = lambda m: HDR.get(m, m)
ABBR = ("Abbreviations: \\mbox{Q-MAD}, quartile-MAD estimator; \\mbox{WQ-MAD}, winsorized \\mbox{Q-MAD} ($c=\\cstar$); "
        "QM, quartile matching; MoM, method of moments; LM, L-moment estimator; MLE, maximum likelihood estimator; "
        "Scr+MLE, MLE after removing points outside Tukey's outer fences; MDPDE, minimum density power divergence estimator ($\\beta=0.5$).")


def key(al, n, e, kind):
    return f"main_a{al}_n{n}_e{e}_{kind}" if e else f"main_a{al}_n{n}_e0_none"


def fmt(x, k=3):
    return "---" if x is None or not np.isfinite(x) else f"{x:.{k}f}"


def bold_row(vals, k=3, lower=True):
    s = [fmt(v, k) for v in vals]
    fin = [v for v in vals if v is not None and np.isfinite(v)]
    if not fin:
        return s
    b = min(fin) if lower else max(fin)
    return [r"\textbf{" + x + "}" if v is not None and np.isfinite(v) and f"{v:.{k}f}" == f"{b:.{k}f}" else x for x, v in zip(s, vals)]


def two_block_table(name, label, caption, al, n, m1, m2, k1=3, k2=3, wrap="WRev"):
    confs = [(0, "none")] + [(e, kd) for kd in ["R", "L", "B"] for e in [0.01, 0.025, 0.05, 0.1]]
    L = [r"\begin{table}[H]", f"\\{wrap}{{\\caption{{{caption} {ABBR}\\label{{{label}}}}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{1.6pt}",
         r"\begin{tabularx}{\fulllength}{cc" + "C" * 16 + "}", r"\toprule",
         f" & & \\multicolumn{{8}}{{c}}{{\\textbf{{{m1[1]}}}}} & \\multicolumn{{8}}{{c}}{{\\textbf{{{m2[1]}}}}}\\\\",
         r"\cmidrule(lr){3-10}\cmidrule(lr){11-18}",
         "Type & $\\varepsilon$ & " + " & ".join(h(m) for m in M8) + " & " + " & ".join(h(m) for m in M8) + r"\\", r"\midrule"]
    for i, (e, kd) in enumerate(confs):
        k_ = key(al, n, e, kd)
        if k_ not in O:
            continue
        r = O[k_]["m"]
        v1 = [r[m][m1[0]] for m in M8]
        v2 = [r[m][m2[0]] for m in M8]
        if al == 0 and m2[0] == "wrong":
            v2 = [np.nan] * 8
        row = ["---" if kd == "none" else kd, f"{e:g}"] + bold_row(v1, k1) + bold_row(v2, k2)
        L.append(" & ".join(row) + r"\\")
        if kd == "none" or (e == 0.1 and kd != "B"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W(name, "\n".join(L))


def t_main():
    two_block_table("mainA.tex", "tab:mainA",
                    "Mean Wasserstein-1 distance between the fitted and the true distribution, and percentage of samples with the wrong sign of $\\hat\\alpha$; $n=500$, $\\alpha=3$, outliers at $k=5$ IQRs, 500 replications. Contamination: R right tail, L left tail, B both tails. The smallest value in each row and block is in bold. Paired Monte Carlo standard errors of the differences in mean $W_1$ are at most $0.002$ (Table~\\ref{tab:paired}).",
                    3, 500, ("w1", "Mean $W_1$"), ("wrong", "Wrong sign of $\\hat\\alpha$ (\\%)"), 3, 1)
    two_block_table("mainB.tex", "tab:mainB",
                    "RMSE of the scale estimate and of $\\hat\\delta=\\hat\\alpha/\\sqrt{1+\\hat\\alpha^2}$; $n=500$, $\\alpha=3$, outliers at $k=5$ IQRs, 500 replications. The smallest value in each row and block is in bold.",
                    3, 500, ("rmse_s", "RMSE of $\\hat s$"), ("rmse_d", "RMSE of $\\hat\\delta$"), 3, 3)
    two_block_table("mainC.tex", "tab:mainC",
                    "Weak skewness: mean Wasserstein-1 distance and percentage of samples with the wrong sign of $\\hat\\alpha$; $n=500$, $\\alpha=1$, outliers at $k=5$ IQRs, 500 replications. The smallest value in each row and block is in bold.",
                    1, 500, ("w1", "Mean $W_1$"), ("wrong", "Wrong sign of $\\hat\\alpha$ (\\%)"), 3, 1)


def t_weak():
    """alpha in {0, 0.5}: RMSE of delta, boundary frequency, W1."""
    L = [r"\begin{table}[H]", r"\XRev{\caption{Near symmetry: RMSE of $\hat\delta$, percentage of samples at the boundary ($|\hat\delta|=1$, or $|\hat\alpha|=100$ for the MLE-type methods), and mean $W_1$; $\alpha\in\{0,0.5\}$, $n=500$, 500 replications; clean data and $5\%$ of outliers at $k=5$ IQRs. " + ABBR + r"\label{tab:weak}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{1.6pt}", r"\begin{tabularx}{\fulllength}{ccc" + "C" * 8 + "}", r"\toprule",
         "$\\alpha$ & Data & Measure & " + " & ".join(h(m) for m in M8) + r"\\", r"\midrule"]
    for al in [0, 0.5]:
        for e, kd in [(0, "none"), (0.05, "L"), (0.05, "R")]:
            k_ = key(al, 500, e, kd)
            if k_ not in O:
                continue
            r = O[k_]["m"]
            lab = "clean" if kd == "none" else f"{kd}, 5\\%"
            for meas, ml, k in [("rmse_d", "RMSE $\\hat\\delta$", 3), ("bnd", "boundary (\\%)", 1), ("w1", "mean $W_1$", 3)]:
                vals = [r[m][meas] for m in M8]
                cells = bold_row(vals, k) if meas != "bnd" else [fmt(v, 1) for v in vals]
                L.append(" & ".join([str(al) if (e == 0 and meas == "rmse_d") else "", lab if meas == "rmse_d" else "", ml] + cells) + r"\\")
            L.append(r"\midrule" if not (al == 0.5 and kd == "R") else "")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("weak.tex", "\n".join(L))


def t_boundary():
    """Boundary frequency for the quartile methods by alpha and n."""
    meth = ["Q-MAD", "WQ-MAD", "QM", "LM", "MoM", "MLE"]
    L = [r"\begin{table}[H]", r"\XRev{\caption{Percentage of samples in which the shape estimate is at the boundary ($|\hat\delta|=1$; for MLE, $|\hat\alpha|=100$), by $\alpha$, $n$ and contamination ($5\%$ of outliers at $k=5$ IQRs; 500 replications).\label{tab:bnd}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{1.6pt}", r"\begin{tabularx}{\fulllength}{cc" + "C" * 18 + "}", r"\toprule",
         r" & & \multicolumn{6}{c}{\textbf{Clean}} & \multicolumn{6}{c}{\textbf{L, 5\%}} & \multicolumn{6}{c}{\textbf{R, 5\%}}\\",
         r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}\cmidrule(lr){15-20}",
         "$\\alpha$ & $n$ & " + " & ".join([h(m) for m in meth] * 3) + r"\\", r"\midrule"]
    for al in [0, 0.5, 1, 3, 5]:
        for n in [100, 250, 500, 1000]:
            cells = [str(al) if n == 100 else "", str(n)]
            for e, kd in [(0, "none"), (0.05, "L"), (0.05, "R")]:
                k_ = key(al, n, e, kd)
                cells += [fmt(O[k_]["m"][m]["bnd"], 1) if k_ in O else "" for m in meth]
            L.append(" & ".join(cells) + r"\\")
        if al != 5:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("bnd.tex", "\n".join(L))


def t_paired():
    """Regime-specific paired differences in mean W1: WQ-MAD minus competitor (x1000), with MC SE."""
    comp = ["QM", "WQ-MAD1", "MDPDE", "Scr+MLE", "Q-MAD", "MLE"]
    L = [r"\begin{table}[H]", r"\WRev{\caption{Regime-specific paired comparisons at $n=500$ (outliers at $k=5$ IQRs, 500 replications): difference in mean $W_1$, \mbox{WQ-MAD} minus the competitor, multiplied by $1000$, with its paired Monte Carlo standard error in parentheses. Negative values favor \mbox{WQ-MAD}. Differences larger than two standard errors in absolute value are in bold.\label{tab:paired}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{1.6pt}", r"\begin{tabularx}{\fulllength}{ccc" + "C" * len(comp) + "}", r"\toprule",
         "$\\alpha$ & Type & $\\varepsilon$ & " + " & ".join("vs " + h(m) for m in comp) + r"\\", r"\midrule"]
    for al in [0.5, 1, 3, 5]:
        first = True
        for e, kd in [(0, "none")] + [(e, kd) for kd in ["L", "R", "B"] for e in [0.01, 0.05, 0.1]]:
            k_ = key(al, 500, e, kd)
            if k_ not in O:
                continue
            p = O[k_]["p"]
            cells = [str(al) if first else "", "---" if kd == "none" else kd, f"{e:g}"]
            first = False
            for m in comp:
                d, se = 1000 * p[m]["dw"], 1000 * p[m]["dw_se"]
                s = f"{d:.1f} ({se:.1f})"
                if abs(d) > 2 * se:
                    s = r"\textbf{" + f"{d:.1f}" + "}" + f" ({se:.1f})"
                cells.append(s)
            L.append(" & ".join(cells) + r"\\")
        if al != 5:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("paired.tex", "\n".join(L))


def t_app():
    """Appendix: mean W1 and RMSE of delta, all n, for each alpha (clean and 5% contamination)."""
    blocks = []
    for al in [0, 0.5, 1, 3, 5]:
        L = [r"\begin{table}[H]", f"\\caption{{Mean $W_1$ distance and RMSE of $\\hat\\delta$ for $\\alpha={al}$, all sample sizes; clean data and $\\varepsilon=0.05$ with outliers at $k=5$ IQRs (R right, L left, B both tails); 500 replications. The smallest value in each row and block is in bold. {ABBR}\\label{{tab:app{str(al).replace('.', '')}}}}}",
             r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
             r"\scriptsize\setlength{\tabcolsep}{1.6pt}", r"\begin{tabularx}{\fulllength}{cc" + "C" * 16 + "}", r"\toprule",
             r" & & \multicolumn{8}{c}{\textbf{Mean $W_1$}} & \multicolumn{8}{c}{\textbf{RMSE of $\hat\delta$}}\\",
             r"\cmidrule(lr){3-10}\cmidrule(lr){11-18}",
             "Data & $n$ & " + " & ".join(h(m) for m in M8) * 1 + " & " + " & ".join(h(m) for m in M8) + r"\\", r"\midrule"]
        for e, kd in [(0, "none"), (0.05, "R"), (0.05, "L"), (0.05, "B")]:
            for n in [100, 250, 500, 1000]:
                k_ = key(al, n, e, kd)
                if k_ not in O:
                    continue
                r = O[k_]["m"]
                row = [("Clean" if kd == "none" else kd) if n == 100 else "", str(n)] + bold_row([r[m]["w1"] for m in M8]) + bold_row([r[m]["rmse_d"] for m in M8])
                L.append(" & ".join(row) + r"\\")
            if kd != "B":
                L.append(r"\midrule")
        L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
        blocks.append("\n".join(L))
    W("app.tex", "\n\n".join(blocks))


def t_dist():
    pass


def fig_eps(al=3, n=500):
    eps = [0, .01, .025, .05, .10]
    mets = [("w1", r"mean $W_1$"), ("rmse_s", r"RMSE of $\hat s$"), ("rmse_d", r"RMSE of $\hat\delta$")]
    kinds = [("R", "right tail"), ("L", "left tail"), ("B", "both tails")]
    fig, ax = plt.subplots(3, 3, figsize=(7.2, 6.4), sharex=True)
    for j, (kd, kl) in enumerate(kinds):
        res = [O[key(al, n, e, kd)]["m"] for e in eps]
        for i, (mk, ml) in enumerate(mets):
            a = ax[i, j]
            for m in M8:
                a.plot(eps, [r[m][mk] for r in res], **st(m, marker=True))
            if i == 0:
                a.set_title(kl)
            if j == 0:
                a.set_ylabel(ml)
            if i == 2:
                a.set_xlabel(r"contamination fraction $\varepsilon$")
            a.set_yscale("log")
    hh, ll = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, f"fig_eps_a{al}")


def fig_dist():
    ks = [0.5, 1, 2, 3, 5, 7.5, 10, 15, 20]
    mets = [("w1", r"mean $W_1$"), ("rmse_s", r"RMSE of $\hat s$"), ("wrong", r"wrong sign (%)")]
    fig, ax = plt.subplots(4, 3, figsize=(7.2, 8.4), sharex=True)
    row = 0
    for al in [3, 1]:
        for kd, lab in [("R", "right"), ("L", "left")]:
            res = [O[f"dist_a{al}_{kd}_k{k}"]["m"] for k in ks]
            for a, (mk, ml) in zip(ax[row], mets):
                for m in M8:
                    a.plot(ks, [r[m][mk] for r in res], **st(m, marker=True))
                if row == 0:
                    a.set_title(ml)
                if mk != "wrong":
                    a.set_yscale("log")
            ax[row, 0].set_ylabel(f"$\\alpha={al}$, {lab}-tail")
            row += 1
    for a in ax[-1]:
        a.set_xlabel(r"outlier distance $k$ (IQRs)")
    hh, ll = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "fig_dist")


def t_ovl():
    L = [r"\begin{table}[H]", r"\WRev{\caption{Overlapping and dispersed contamination ($n=500$, 500 replications): mean $W_1$ distance to the true distribution and, in the second block, percentage of samples with the wrong sign of $\hat\alpha$. S3: contaminants from $3\,\mathrm{SN}(0,1,\alpha)$; Nw: from $N(q_2,(2\,\mathrm{IQR})^2)$; Mir: from the mirror image $\mathrm{SN}(0,1,-\alpha)$ shifted to have its median at $q_1$. The smallest value in each row and block is in bold. " + ABBR + r"\label{tab:ovl}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{1.6pt}", r"\begin{tabularx}{\fulllength}{ccc" + "C" * 16 + "}", r"\toprule",
         r" & & & \multicolumn{8}{c}{\textbf{Mean $W_1$}} & \multicolumn{8}{c}{\textbf{Wrong sign of $\hat\alpha$ (\%)}}\\",
         r"\cmidrule(lr){4-11}\cmidrule(lr){12-19}",
         "$\\alpha$ & Type & $\\varepsilon$ & " + " & ".join(h(m) for m in M8) + " & " + " & ".join(h(m) for m in M8) + r"\\", r"\midrule"]
    for al in [3, 1]:
        for kd in ["S3", "Nw", "Mir"]:
            for e in [0.05, 0.1, 0.2]:
                k_ = f"ovl_a{al}_{kd}_e{e}"
                if k_ not in O:
                    continue
                r = O[k_]["m"]
                row = [str(al) if (kd == "S3" and e == 0.05) else "", kd if e == 0.05 else "", f"{e:g}"] + bold_row([r[m]["w1"] for m in M8]) + bold_row([r[m]["wrong"] for m in M8], 1)
                L.append(" & ".join(row) + r"\\")
            if not (al == 1 and kd == "Mir"):
                L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("ovl.tex", "\n".join(L))




M9 = ["Q-MAD", "WQ-MAD", "QM", "MoM", "LM", "MLE", "Scr+MLE", "MDPDE"]


def t_ais():
    a = json.load(open("results/ais.json"))
    L = [r"\begin{table}[H]", r"\caption{Skew-normal fits to the BMI of $202$ AIS athletes. Bootstrap standard errors (500 resamples) are in parentheses. The last column is the percentage of bootstrap resamples in which $\sgn\hat\alpha$ agrees with the estimate from the full sample. \WRev{No observation lies outside Tukey's outer fences, so Scr+MLE coincides with MLE on these data; its bootstrap standard errors differ because some resamples are screened.} " + ABBR + r"\label{tab:ais}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\small",
         r"\begin{tabularx}{\textwidth}{lCCCCC}", r"\toprule",
         r"Method & $\hat m$ & $\hat s$ & $\hat\alpha$ & $\hat\delta$ & Sign agreement (\%)\\", r"\midrule"]
    for m in M9:
        f, b = a["fits"][m], a["boot"][m]
        row = f"{h(m)} & {f[0]:.2f} ({b['se_m']:.2f}) & {f[1]:.2f} ({b['se_s']:.2f}) & ${f[2]:.2f}$ & {f[3]:.3f} ({b['se_d']:.3f}) & {b['sign_agree']:.1f}"
        if m in ("Scr+MLE", "MDPDE"):
            row = " & ".join(r"\WRev{" + c + "}" for c in row.split(" & "))
        elif m == "WQ-MAD":
            row = " & ".join(r"\XRev{" + c + "}" for c in row.split(" & "))
        L.append(row + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    W("ais.tex", "\n".join(L))
    # fixed scenarios
    L = [r"\begin{table}[H]", r"\caption{Sensitivity of the BMI fits to decimal-point errors \YRev{in fixed records} (records 189 and 126 of \texttt{sn::ais}, BMI $25.21$ and $25.61$; for four values, also records 182 and 138, BMI $25.37$ and $22.44$). For each scenario: the estimated $\delta$ and the $W_1$ distance between the fit on the corrupted data and the same method's fit on the original data (Table~\ref{tab:ais}). The original fits all have $\hat\delta>0$. " + ABBR + r"\label{tab:aissens}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\small",
         r"\begin{tabularx}{\textwidth}{lCCCCCC}", r"\toprule",
         r" & \multicolumn{2}{c}{\textbf{2 values $\div10$}} & \multicolumn{2}{c}{\textbf{4 values $\div10$}} & \multicolumn{2}{c}{\textbf{2 values $\times10$}}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Method & $\hat\delta$ & $W_1$ & $\hat\delta$ & $W_1$ & $\hat\delta$ & $W_1$\\", r"\midrule"]
    for m in M9:
        c = []
        for k in ["div2", "div4", "mul2"]:
            r = a["fixed"][k][m]
            c += [f"{r['est'][3]:.3f}", f"{r['drift']:.3f}"]
        row = h(m) + " & " + " & ".join(c)
        if m in ("Scr+MLE", "MDPDE"):
            row = " & ".join(r"\WRev{" + x + "}" for x in row.split(" & "))
        elif m == "WQ-MAD":
            row = " & ".join(r"\XRev{" + x + "}" for x in row.split(" & "))
        L.append(row + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    W("aissens.tex", "\n".join(L))
    # random draws
    L = [r"\begin{table}[H]", r"\ZRev{\caption{Decimal-point errors in randomly chosen records: $1000$ random draws of the corrupted records for each scenario. For each method: the percentage of draws with $\hat\delta<0$, and the median and $90\%$ quantile of the $W_1$ distance between the fit on the corrupted data and the same method's fit on the original data. " + ABBR + r"\label{tab:aisrand}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\small",
         r"\begin{tabularx}{\fulllength}{lCCCCCCCCC}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{2 values $\div10$}} & \multicolumn{3}{c}{\textbf{4 values $\div10$}} & \multicolumn{3}{c}{\textbf{2 values $\times10$}}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
         r"Method & $\hat\delta<0$ (\%) & med.\ $W_1$ & $q_{0.9}$ $W_1$ & $\hat\delta<0$ (\%) & med.\ $W_1$ & $q_{0.9}$ $W_1$ & $\hat\delta<0$ (\%) & med.\ $W_1$ & $q_{0.9}$ $W_1$\\", r"\midrule"]
    for m in M9:
        c = [h(m)]
        for k in ["div2", "div4", "mul2"]:
            r = a["random"][k][m]
            c += [f"{r['neg']:.1f}", f"{r['drift_med']:.3f}", f"{r['drift_q90']:.3f}"]
        L.append(" & ".join(c) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("aisrand.tex", "\n".join(L))
    # shape measures
    s = a["shapes"]
    names = [("g1", "Pearson skewness $\\gamma_1$", 2), ("t3", "L-skewness $\\tau_3$", 3), ("G", "MAD skewness $G$", 3),
             ("kappa", "Quartile-MAD skewness $\\kappa$", 3), ("bowley", "Bowley skewness $b$", 3), None,
             ("b2", "Pearson kurtosis $\\beta_2$", 2), ("t4", "L-kurtosis $\\tau_4$", 3), ("K", "MAD kurtosis $K$", 3)]
    L = [r"\begin{table}[H]", r"\caption{Sample shape measures of the AIS BMI data before and after the decimal-point errors of Table~\ref{tab:aissens}.\label{tab:aisshapes}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\begin{tabularx}{\textwidth}{lCCCC}", r"\toprule",
         r"Measure & Original & 2 values $\div10$ & 4 values $\div10$ & 2 values $\times10$\\", r"\midrule"]
    for nm in names:
        if nm is None:
            L.append(r"\midrule"); continue
        k, lab, d = nm
        L.append(lab + " & " + " & ".join(f"{s[sc][k]:.{d}f}" for sc in ["orig", "div2", "div4", "mul2"]) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    W("aisshapes.tex", "\n".join(L))


def fig_ais():
    import pandas as pd
    from scipy.stats import skewnorm
    a = json.load(open("results/ais.json"))
    y = pd.read_csv("ais_sn.csv")["BMI"].to_numpy()
    x = np.linspace(14, 36, 600)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for a_, (fits, title) in zip(ax, [(a["fits"], "original data ($n=202$)"),
                                      ({m: v["est"] for m, v in a["fixed"]["div2"].items() if m != "values"}, "two decimal-point errors (1%)")]):
        a_.hist(y, bins=np.arange(16, 35.5, 1), density=True, color="#d9d9d9", edgecolor="white")
        for m in M9:
            th = fits[m]
            al = th[2] if np.isfinite(th[2]) else np.sign(th[2]) * 1e4
            a_.plot(x, skewnorm.pdf(x, al, loc=th[0], scale=th[1]), **st(m))
        a_.set_title(title); a_.set_xlabel("BMI (kg/m$^2$)")
    ax[0].set_ylabel("density")
    hh, ll = ax[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig_ais")


def t_shapes():
    s = json.load(open("results/shapes.json"))
    pop = dict(g1="0.67", t3="0.119", G="0.165", kappa="0.060", bowley="0.104", b2="3.52", t4="0.125", K="0.595")
    names = [("g1", "Pearson skewness $\\gamma_1$", 2), ("t3", "L-skewness $\\tau_3$", 3), ("G", "MAD skewness $G$", 3),
             ("kappa", "Quartile-MAD skewness $\\kappa$", 3), ("bowley", "Bowley skewness $b$", 3), None,
             ("b2", "Pearson kurtosis $\\beta_2$", 2), ("t4", "L-kurtosis $\\tau_4$", 3), ("K", "MAD kurtosis $K$", 3)]
    L = [r"\begin{table}[H]", r"\caption{Effect of tail contamination on sample shape measures: mean (standard deviation) over $1000$ samples of size $n=500$ from $\mathrm{SN}(0,1,3)$, with a fraction $\varepsilon$ of the observations replaced by outliers $5$ IQRs beyond the lower (L) or upper (R) quartile. The first column gives the population value. \WRev{Recomputed with the released code.}\label{tab:shapes}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\small",
         r"\begin{tabularx}{\fulllength}{lCCCCCC}", r"\toprule",
         r"Measure & Population & Clean & L, $\varepsilon=0.01$ & L, $\varepsilon=0.05$ & R, $\varepsilon=0.01$ & R, $\varepsilon=0.05$\\", r"\midrule"]
    for nm in names:
        if nm is None:
            L.append(r"\midrule"); continue
        k, lab, d = nm
        cells = [lab, pop[k]] + [f"{s[sc][k][0]:.{d}f} ({s[sc][k][1]:.{d}f})" for sc in ["none_0", "L_0.01", "L_0.05", "R_0.01", "R_0.05"]]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
    W("shapes.tex", "\n".join(L))




def t_mis():
    d = json.load(open("results/misspec.json"))
    M = d["methods"]
    idx = [M.index(m) for m in M8]
    names = {"ST5": "skew-$t$, $\\nu=5$", "ST10": "skew-$t$, $\\nu=10$", "SL": "skew-Laplace", "Mix": "normal mixture",
             "LN": "log-normal", "SN3": "$\\mathrm{SN}(0,1,3)$"}
    L = [r"\begin{table}[H]", r"\XRev{\caption{Misspecified models: mean $W_1$ distance between the fitted skew-normal and the data-generating distribution $G$ (500 replications). Floor: the smallest $W_1$ attainable by any skew-normal (the $W_1$ projection of $G$). $K$: population MAD kurtosis of $G$ (skew-normal range $0.573$--$0.597$); $\hat K>0.597$: percentage of samples whose MAD kurtosis exceeds the skew-normal range. Skew-$t$ and skew-Laplace have $\alpha=3$; the normal mixture is $0.8N(0,1)+0.2N(1.5,1.5^2)$; the log-normal is $(e^{0.25Z}-1)/0.25$. The smallest value in each row is in bold. " + ABBR + r"\label{tab:mis}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{2pt}", r"\begin{tabularx}{\fulllength}{lcCCC" + "C" * 8 + "}", r"\toprule",
         "$G$ & $n$ & Floor & $K$ & $\\hat K>0.597$ & " + " & ".join(h(m) for m in M8) + r"\\", r"\midrule"]
    for k, nm in names.items():
        for n in ["250", "1000"]:
            r = d[k][n]
            w = [r["w1"][i] for i in idx]
            row = [nm if n == "250" else "", n, f"{d[k]['floor']:.3f}" if n == "250" else "", f"{d[k]['K']:.3f}" if n == "250" else "", f"{100 * r['K_gt']:.0f}"] + bold_row(w)
            L.append(" & ".join(row) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("mis.tex", "\n".join(L))


def t_cov():
    c = json.load(open("results/coverage.json"))
    L = [r"\begin{table}[H]", r"\XRev{\caption{Empirical coverage (\%) of nominal $95\%$ confidence intervals, clean data, 1000 replications. Wald intervals for $m$, $s$, $\alpha$ use the model-based asymptotic covariance at $\hat\alpha$ (Theorem~\ref{thm:asym}; for MLE, the inverse Fisher information); a boundary estimate counts as non-covering for $\alpha$. $\kappa$-inv.: the interval of Theorem~\ref{thm:zero}(d). Coverage at the $90\%$ level, interval lengths and contaminated data are in the file \texttt{coverage.json} of the repository and are summarized in the text. The Monte Carlo standard error of a coverage near $95\%$ is $0.7$ percentage points.\label{tab:cov}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\scriptsize\setlength{\tabcolsep}{2pt}", r"\begin{tabularx}{\fulllength}{cc" + "C" * 11 + "}", r"\toprule",
         r" & & \multicolumn{4}{c}{\textbf{\mbox{Q-MAD}}} & \multicolumn{4}{c}{\textbf{\mbox{WQ-MAD}}} & \multicolumn{3}{c}{\textbf{MLE}}\\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-13}",
         r"$\alpha$ & $n$ & $m$ & $s$ & $\alpha$ & $\kappa$-inv. & $m$ & $s$ & $\alpha$ & $\kappa$-inv. & $m$ & $s$ & $\alpha$\\", r"\midrule"]
    for al in [0, 0.5, 1, 3, 5, 8]:
        for n in [100, 250, 500, 1000, 2000]:
            r = c.get(f"cov_a{al}_n{n}_none")
            if r is None:
                continue
            g = lambda m, k: f"{100 * r[m]['0.95'][k]:.1f}"
            row = [str(al) if n == 100 else "", str(n)] + [g("Q-MAD", k) for k in ["m", "s", "a", "k"]] + [g("WQ-MAD", k) for k in ["m", "s", "a", "k"]] + [g("MLE", k) for k in ["m", "s", "a"]]
            L.append(" & ".join(row) + r"\\")
        if al != 8:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("cov.tex", "\n".join(L))


def fig_cov():
    c = json.load(open("results/coverage.json"))
    ns = [100, 250, 500, 1000, 2000]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    cols = {0: "#1f77b4", 0.5: "#2ca02c", 1: "#ff7f0e", 3: "#d62728", 8: "#9467bd"}
    for a_, (kd, t) in zip(ax, [("none", "clean"), ("L", "5% left-tail outliers"), ("R", "5% right-tail outliers")]):
        for al, col in cols.items():
            v = [100 * c[f"cov_a{al}_n{n}_{kd}"]["WQ-MAD"]["0.95"]["k"] for n in ns if f"cov_a{al}_n{n}_{kd}" in c]
            a_.plot(ns[:len(v)], v, color=col, marker="o", ms=3, label=f"$\\alpha={al}$")
            v = [100 * c[f"cov_a{al}_n{n}_{kd}"]["WQ-MAD"]["0.95"]["s"] for n in ns if f"cov_a{al}_n{n}_{kd}" in c]
            a_.plot(ns[:len(v)], v, color=col, marker="s", ms=3, ls="--")
        a_.axhline(95, color="#999", lw=0.8)
        a_.set_xscale("log"); a_.set_xticks(ns); a_.set_xticklabels([str(n) for n in ns])
        a_.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a_.set_title(t); a_.set_xlabel("$n$")
    ax[0].set_ylabel("coverage (%)")
    ax[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_cov")


def t_plug():
    p = json.load(open("results/plug_sim.json"))
    L = [r"\begin{table}[H]", r"\caption{Clean data (\YRev{200} replications): plug-in estimator~\eqref{eq:plugin} and \mbox{Q-MAD}. \YRev{Root: percentage of samples in which the plug-in system has at least one exact root (otherwise the least-squares solution is used). Located: the true-branch solution (reached from the true parameter) is among the solutions found from 14 starting values. Selected: the quartile-consistency rule selects it. Wrong sign: percentage of samples with $\sgn\hat\alpha\neq\sgn\alpha$ for the selected solution, for the true-branch solution, and for \mbox{Q-MAD}.}\label{tab:plug}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}", r"\small",
         r"\begin{tabularx}{\textwidth}{cc" + "C" * 8 + "}", r"\toprule",
         r" & & & & & \multicolumn{3}{c}{\textbf{Wrong sign (\%)}} & \multicolumn{2}{c}{\textbf{RMSE of $\hat\delta$}}\\",
         r"\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"$n$ & $\alpha$ & Root & Located & Selected & Selected & True branch & \mbox{Q-MAD} & Plug-in & \mbox{Q-MAD}\\", r"\midrule"]
    for n in [100, 500, 2000]:
        for al in [1, 2, 3, 5]:
            r = p.get(f"plug_n{n}_a{al}")
            if r is None:
                continue
            row = [str(n), str(al)] + [f"{r[k]:.1f}" for k in ["has_root", "found", "selected", "wrong_sel", "wrong_oracle", "qmad_wrong"]] + [f"{r['rmse_d_plug']:.3f}", f"{r['rmse_d_qmad']:.3f}"]
            L.append(" & ".join(row) + r"\\")
        if n != 2000:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    W("plug.tex", "\n".join(L))


if __name__ == "__main__":
    import sys
    for a in sys.argv[1:]:
        globals()[a]()
