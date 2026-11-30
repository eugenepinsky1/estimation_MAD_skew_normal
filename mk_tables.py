"""Write LaTeX tables and number macros for the revised manuscript into output/tables (and output/numbers.tex)."""
import os, json, numpy as np
import snlib as S

R = "results/"
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "tables")
os.makedirs(T, exist_ok=True)
J = lambda f: json.load(open(R + f))


def W(name, s):
    open(os.path.join(T, name), "w").write(s)


def sci(x):
    if x < 100:
        return f"{x:.2f}"
    if x < 1000:
        return f"{x:.0f}"
    e = int(np.floor(np.log10(x)))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"


def mac(m, s):
    return s if m is None else f"\\{m}{{{s}}}"


# ------------------------------------------------------------------ avar
def t_avar():
    rows = J("avar.json")
    meth = [("Q-MAD", "\\mbox{Q-MAD}"), ("WQ-MAD", "\\mbox{WQ-MAD}"), ("QM", "QM"), ("MoM", "MoM"), ("LM", "LM"),
            ("MLE", "MLE"), ("MDPDE", "MDPDE")]
    L = [r"\begin{table}[H]",
         r"\caption{Asymptotic variances ($n\times$variance) at $\mathrm{SN}(0,1,\alpha)$ and asymptotic relative efficiency with respect to MLE (ARE $=$ MLE variance / variance). \mbox{Q-MAD}: quartile-MAD estimator; \mbox{WQ-MAD}: winsorized \mbox{Q-MAD} with \XRev{$c=\cstar$} (Section~\ref{sec:choosec}); QM: quartile matching; MoM: method of moments; LM: L-moment estimator; MLE: maximum likelihood estimator; \WRev{MDPDE: minimum density power divergence estimator with $\beta=0.5$. Rows for $\alpha=0.5$ are new.}\label{tab:avar}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\small",
         r"\begin{tabularx}{\textwidth}{ccCCCCCC}", r"\toprule",
         r" & & \multicolumn{3}{c}{\textbf{Asymptotic variance}} & \multicolumn{3}{c}{\textbf{ARE}}\\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"$\alpha$ & Method & $m$ & $s$ & $\alpha$ & $m$ & $s$ & $\alpha$\\", r"\midrule"]
    for r in rows:
        for k, lab in meth:
            v = r[k]
            are = [r["MLE"][i] / v[i] for i in range(3)]
            m = None
            if r["al"] == 0.5:
                m = "XRev"
            elif k == "MDPDE":
                m = "WRev"
            elif k == "WQ-MAD":
                m = "XRev"
            first = (str(r["al"]) if k == "Q-MAD" else "")
            cells = [first, lab] + [sci(x) for x in v] + [f"{a:.3f}" for a in are]
            L.append(" & ".join(mac(m, c) if c else c for c in cells) + r"\\")
        if r is not rows[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    W("avar.tex", "\n".join(L))


# -------------------------------------------------------------- c tables
def cvals():
    g = J("cfine.json")
    out = {}
    for c in g["c"]:
        key = "None" if c is None else str(c)
        out[key] = {}
        for al in [1, 3, 5]:
            v = g["var"][f"{key}_{al}"]
            out[key][al] = (v["s"], v["d"] * (1 + al * al) ** 3)
    return out


def t_c():
    v = cvals()
    rows = [("0.5", "0.5"), ("0.75", "0.75"), ("1.0", "1"), ("1.2", "\\cstar"), ("1.25", "1.25"), ("1.5", "1.5"),
            ("2.0", "2"), ("3.0", "3"), ("None", "$\\infty$")]
    L = [r"\begin{table}[H]",
         r"\caption{Asymptotic variances ($n\times$variance) of the \mbox{WQ-MAD} estimators of $s$ and $\alpha$ for several truncation constants $c$; $c=\infty$ is \mbox{Q-MAD}.\label{tab:c}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\begin{tabularx}{\textwidth}{cCCCCCC}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{Scale $s$}} & \multicolumn{3}{c}{\textbf{Shape $\alpha$}}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"$c$ & $\alpha=1$ & $\alpha=3$ & $\alpha=5$ & $\alpha=1$ & $\alpha=3$ & $\alpha=5$\\", r"\midrule"]
    for k, lab in rows:
        s = [v[k][a][0] for a in [1, 3, 5]]
        a_ = [v[k][a][1] for a in [1, 3, 5]]
        cells = [lab] + [f"{x:.3g}" if x < 100 else f"{x:.0f}" for x in s] + [f"{x:.0f}" for x in a_]
        m = "XRev" if k == "1.2" else None
        L.append(" & ".join(mac(m, c) for c in cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    W("c.tex", "\n".join(L))


def t_cregret():
    import figs
    C, out = figs.regrets()
    show = ["0.25", "0.5", "0.75", "0.9", "1.0", "1.05", "1.1", "1.15", "1.2", "1.25", "1.3", "1.4", "1.5", "2.0", "3.0", "None"]
    L = [r"\begin{table}[H]",
         r"\XRev{\caption{Choice of the truncation constant. For each $c$: the largest and the average ratio $\mathrm{MSE}_n(c)/\min_{c'}\mathrm{MSE}_n(c')$ over $\alpha\in\{0.5,1,2,3,5\}$, $\varepsilon\in\{0.01,0.025,0.05,0.10\}$ and $n\in\{100,500,1000\}$, for the scale, for the shape $\delta$, and for their sum (Section~\ref{sec:choosec}). The smallest value in each column is in bold; $c=\infty$ is \mbox{Q-MAD}.\label{tab:cregret}}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\small",
         r"\begin{tabularx}{\textwidth}{cCCCCCC}", r"\toprule",
         r" & \multicolumn{2}{c}{\textbf{Scale $s$}} & \multicolumn{2}{c}{\textbf{Shape $\delta$}} & \multicolumn{2}{c}{\textbf{$s$ and $\delta$}}\\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"$c$ & worst & mean & worst & mean & worst & mean\\", r"\midrule"]
    best = {}
    for t in ["s", "d", "sd"]:
        for j in range(2):
            best[(t, j)] = min(out[(t, k)][j] for k in show)
    for k in show:
        cells = ["$\\infty$" if k == "None" else ("\\cstar" if k == "1.2" else k.rstrip("0").rstrip(".") if "." in k else k)]
        for t in ["s", "d", "sd"]:
            for j in range(2):
                x = out[(t, k)][j]
                s_ = f"{x:.2f}" if x < 100 else f"{x:.0f}"
                if abs(x - best[(t, j)]) < 5e-3:
                    s_ = r"\textbf{" + s_ + "}"
                cells.append(s_)
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}}", r"\end{table}"]
    W("cregret.tex", "\n".join(L))
    return out


def t_krange():
    k = J("th_mono.json")["ktilde_range"]
    vals = [k[c]["kmax"] for c in ["0.1", "0.25", "0.5", "0.75", "1.0", "1.2", "1.5", "2.0", "3.0"]] + [S.table().kmax]
    W("krange_row.tex", " & ".join(f"{v:.4f}" for v in vals))


def pct(e):
    if e is None:
        return "$>40$"
    if e < 3e-4:
        return "$<0.03$"
    return f"{100 * e:.2f}" if e < 0.1 else f"{100 * e:.1f}"


def t_signfrac():
    s = J("sign.json")
    b = J("boundary.json")
    als = [0.25, 0.5, 1, 1.5, 2, 3, 5, 8]
    meth = ["Q-MAD", "WQ-MAD", "WQ-MAD1", "QM", "LM", "MLE", "Scr+MLE", "MDPDE"]
    hdr = ["\\mbox{Q-MAD}", "\\mbox{WQ-MAD}", "\\mbox{WQ-MAD}$_1$", "QM", "LM", "MLE", "Scr+MLE", "MDPDE"]
    L = [r"\begin{table}[H]",
         r"\ZRev{\caption{Contamination fraction (\%) at which the fitted skewness changes sign, $\varepsilon^\ast(\alpha)$, for a point mass $k$ IQRs below the lower quartile of $\mathrm{SN}(0,1,\alpha)$ (asymptotic functionals); and fraction $\varepsilon_b(\alpha)$ (\%) at which remote right-tail outliers drive the shape estimate to the half-normal boundary (Proposition~\ref{prop:boundary}; independent of the distance for $k\ge2$). \mbox{WQ-MAD}: $c=\cstar$; \mbox{WQ-MAD}$_1$: $c=1$. $>40$: no sign change for $\varepsilon\le0.4$; ---: not computed.\label{tab:signfrac}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}",
         r"\newcolumntype{C}{>{\centering\arraybackslash}X}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabularx}{\fulllength}{cCCCCCCCCCCC}", r"\toprule",
         r" & \multicolumn{8}{c}{\textbf{$\varepsilon^\ast$, outliers $k=5$ IQRs below $q_1$}} & \multicolumn{3}{c}{\textbf{$\varepsilon_b$, right tail}}\\",
         r"\cmidrule(lr){2-9}\cmidrule(lr){10-12}",
         r"$\alpha$ & " + " & ".join(hdr) + r" & \mbox{WQ-MAD} & \mbox{WQ-MAD}$_1$ & QM\\", r"\midrule"]
    for a in als:
        cells = [str(a)] + [pct(s.get(f"{m}_{a}_k5")) for m in meth]
        for key in [f"1.2_{a}", f"1.0_{a}", f"QM_{a}"]:
            cells.append(pct(b[key]["5"]) if key in b else "---")
        L.append(" & ".join(cells) + r"\\")
    L += [r"\midrule", r" & \multicolumn{8}{c}{\textbf{$\varepsilon^\ast$, outliers $k=1$ IQR below $q_1$}} & & & \\", r"\midrule"]
    for a in als:
        cells = [str(a)] + [pct(s.get(f"{m}_{a}_k1")) for m in meth] + ["", "", ""]
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}}", r"\end{table}"]
    W("signfrac.tex", "\n".join(L))


def numbers(regret):
    th = J("th_mono.json")
    t2 = J("th_mono2.json")
    b = J("boundary.json")
    sk = th["sigma_kappa2"]["wq1.2"]["0"]
    c0t = th["c0_tilde"]["1.2"]["0.01"]
    A = np.sqrt(sk) / c0t
    N = dict(cstar="1.2", rminq=f"{t2['qmad']['r_min']:.5f}", rendq=f"{t2['qmad']['r_at_end']:.4f}",
             Ctwo=f"{t2['qmad']['r_at_end'] / 2:.4f}", cthr=f"{th['c_threshold']:.3f}", ctildezero=f"{c0t:.5f}",
             rminw=f"{t2['wq1.2']['r_min']:.4f}", kmaxwq=f"{th['ktilde_range']['1.2']['kmax']:.4f}",
             sigkwzero=f"{sk:.4f}", Awq=f"{A:.1f}", effzero=f"{(A / 11.24) ** 2:.1f}",
             regretstar=f"{regret[('sd', '1.2')][0]:.2f}", regretstarmean=f"{regret[('sd', '1.2')][1]:.2f}",
             regretone=f"{regret[('sd', '1.0')][0]:.2f}",
             epsbthree=f"{100 * b['1.2_3']['5']:.1f}\\%", epsbone=f"{100 * b['1.2_1']['5']:.1f}\\%")
    W("../numbers.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items()) + "\n")
    print(N)


if __name__ == "__main__":
    t_avar(); t_c(); reg = t_cregret(); t_krange(); t_signfrac(); numbers(reg)
