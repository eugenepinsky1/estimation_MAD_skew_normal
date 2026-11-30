"""Figures for the revised manuscript. Usage: python figs.py name [name ...]"""
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "figures")
os.makedirs(FD, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "mathtext.fontset": "dejavuserif"})
STY = {
    "Q-MAD": dict(color="#1f77b4", ls="-", marker="o"),
    "WQ-MAD": dict(color="#d62728", ls="-", marker="s", lw=1.8),
    "WQ-MAD1": dict(color="#f4a6a6", ls="--", marker="s"),
    "QM": dict(color="#2ca02c", ls="--", marker="^"),
    "MoM": dict(color="#9467bd", ls=":", marker="v"),
    "LM": dict(color="#ff7f0e", ls="-.", marker="D"),
    "MLE": dict(color="#222222", ls="-", marker="x"),
    "Scr+MLE": dict(color="#8c564b", ls="--", marker="P"),
    "MDPDE": dict(color="#17becf", ls="-", marker="*"),
}
LAB = {"WQ-MAD": "WQ-MAD ($c$=1.2)", "WQ-MAD1": "WQ-MAD ($c$=1)", "MDPDE": "MDPDE ($\\beta$=0.5)"}
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def st(m, marker=False, ms=3):
    d = dict(STY[m])
    if not marker:
        d.pop("marker")
    else:
        d["ms"] = ms
    d["label"] = LAB.get(m, m)
    return d


def save(fig, name):
    fig.savefig(os.path.join(FD, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(R, name + ".png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_if():
    c = json.load(open(f"{R}/if_curves.json"))
    y = np.array(c["y"])
    names = [r"location $m$", r"scale $s$", r"shape $\alpha$"]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for m in ["Q-MAD", "WQ-MAD", "QM", "MoM", "LM", "MLE", "MDPDE"]:
        I = np.array(c[m], dtype=float)
        for i in range(3):
            ax[i].plot(y, I[i], **st(m))
    lim = [(-12, 12), (-10, 60), (-400, 400)]
    for i in range(3):
        ax[i].set_ylim(*lim[i]); ax[i].set_title(names[i]); ax[i].set_xlabel(r"contaminating point $y$")
        ax[i].axhline(0, color="#999", lw=0.6)
    ax[0].set_ylabel("influence function")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_if")


def fig_bias():
    B = json.load(open(f"{R}/bias_curves.json"))
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.8))
    for row, al in enumerate(["1", "3"]):
        x = np.array(B[al]["x"])
        a = float(al)
        tru = [0, 1, None, a / np.sqrt(1 + a * a)]
        for m in ["Q-MAD", "WQ-MAD", "QM", "MoM", "LM", "MLE", "Scr+MLE", "MDPDE"]:
            v = np.array(B[al]["B"][m], dtype=float)
            for k, j in enumerate([0, 1, 3]):
                ax[row, k].plot(x, v[:, j] - tru[j], **st(m))
        for k, t in enumerate([r"$m$", r"$s$", r"$\delta$"]):
            ax[row, k].axhline(0, color="#999", lw=0.6)
            ax[row, k].set_title(f"bias of {t}, $\\alpha={al}$")
            if row == 1:
                ax[row, k].set_xlabel(r"outlier position $x$")
        ax[row, 0].set_ylim(-3, 4); ax[row, 1].set_ylim(-0.5, 4.5); ax[row, 2].set_ylim(-2.05, 0.6 if al == "1" else 0.2)
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig_bias")


def fig_sign():
    s = json.load(open(f"{R}/sign.json"))
    als = [0.25, 0.5, 1, 1.5, 2, 3, 5, 8]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for a_, k in zip(ax, ["k5", "k1"]):
        for m in ["Q-MAD", "WQ-MAD", "WQ-MAD1", "QM", "LM", "MoM", "MLE", "Scr+MLE", "MDPDE"]:
            v = [s.get(f"{m}_{a}_{k}") for a in als]
            xs = [a for a, e in zip(als, v) if e is not None]
            ys = [100 * e for e in v if e is not None]
            if xs:
                a_.plot(xs, ys, **st(m, marker=True))
        a_.set_xscale("log"); a_.set_yscale("log")
        a_.set_xticks(als); a_.set_xticklabels([str(a) for a in als])
        a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a_.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        a_.set_xlabel(r"shape $\alpha$")
        a_.set_title(f"outliers {k[1:]} IQR{'s' if k != 'k1' else ''} below $q_1$")
    ax[0].set_ylabel(r"$\varepsilon^\ast$ (%)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "fig_sign")


def regrets():
    g = json.load(open(f"{R}/cfine.json"))
    C = g["c"]
    keys = lambda c: "None" if c is None else str(c)
    def crit(c, al, e, n, t):
        v = g["var"][f"{keys(c)}_{al}"]; b = g["bias"][f"{keys(c)}_{al}_{e}"]
        if t == "sd":
            return b["s"] ** 2 + v["s"] / n + b["d"] ** 2 + v["d"] / n
        return b[t] ** 2 + v[t] / n
    out = {}
    for t in ["s", "d", "sd"]:
        for c in C:
            regs = [crit(c, al, e, n, t) / min(crit(cc, al, e, n, t) for cc in C)
                    for n in [100, 500, 1000] for e in g["eps"] for al in g["al"]]
            out[(t, keys(c))] = (max(regs), float(np.mean(regs)))
    return C, out


def fig_c():
    C, out = regrets()
    cf = [c for c in C if c is not None]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for t, lab, col in [("sd", "scale + shape", "#d62728"), ("s", "scale", "#1f77b4"), ("d", r"shape $\delta$", "#2ca02c")]:
        ax[0].plot(cf, [out[(t, str(c))][0] for c in cf], color=col, marker="o", ms=3, label=lab)
        ax[1].plot(cf, [out[(t, str(c))][1] for c in cf], color=col, marker="o", ms=3, label=lab)
    for a_, tt in zip(ax, ["worst-case MSE ratio", "average MSE ratio"]):
        a_.set_yscale("log"); a_.set_xlabel("truncation constant $c$"); a_.set_title(tt)
        a_.axvline(1.2, color="#999", lw=0.8, ls="--"); a_.axhline(1, color="#999", lw=0.6)
    ax[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_c")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()["fig_" + n]()
