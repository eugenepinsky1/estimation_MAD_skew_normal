"""Influence functions, asymptotic covariances and population functionals."""
import numpy as np
from scipy.optimize import minimize, brentq
from numpy.polynomial.legendre import leggauss
import snlib as S

GLX, GLW = leggauss(120)


def quad_nodes(al, breaks=(), lo=None, hi=None):
    """Gauss-Legendre nodes/weights on [lo, hi] split at the given breakpoints."""
    if lo is None:
        lo = -9.0 if al < 20 else -2.0
    if hi is None:
        hi = 9.0
    extra = []
    if al > 1:
        extra = [-4.0 / al, -2.0 / al, -1.0 / al, 0.0, 1.0 / al, 2.0 / al]
    b = sorted(set([lo, hi] + [x for x in list(breaks) + extra if lo < x < hi]))
    X, W = [], []
    for u, v in zip(b[:-1], b[1:]):
        X.append(0.5 * (v - u) * GLX + 0.5 * (u + v))
        W.append(0.5 * (v - u) * GLW)
    return np.concatenate(X), np.concatenate(W)


def consts(al, c=None):
    xi, D = S.quart_consts(np.array([al]), c)
    return xi[0], D[0]


def kappa_of(al, c=None):
    xi, D = consts(al, c)
    return (D[2] - D[0]) / D[1]


def kappa_prime_closed(al):
    """Closed-form kappa'(alpha) for Q-MAD (Proposition 1)."""
    xi, D = consts(al)
    f = S.f0(xi, al)
    dxi = -S.dF0_dal(xi, al) / f
    dD = (2 * S.P - 1) * dxi + S.dH_dal(xi, al)
    k = (D[2] - D[0]) / D[1]
    return ((dD[2] - dD[0]) - k * dD[1]) / D[1], dD, dxi


def num_derivs(al, c=None, h=1e-5):
    """Numerical derivatives of xi_j, D_j, kappa in alpha."""
    xp, Dp = consts(al + h, c)
    xm, Dm = consts(al - h, c)
    dxi = (xp - xm) / (2 * h)
    dD = (Dp - Dm) / (2 * h)
    kp = ((Dp[2] - Dp[0]) / Dp[1] - (Dm[2] - Dm[0]) / Dm[1]) / (2 * h)
    return dxi, dD, kp


def if_qmad(y, al, c=None):
    """Influence function of (Q-MAD or WQ-MAD) at SN(0,1,al); rows m, s, alpha, kappa."""
    xi, D = consts(al, c)
    f = S.f0(xi, al)
    IFQ = np.array([(p - (y <= x)) / fx for p, x, fx in zip(S.P, xi, f)])
    if c is None:
        IFd = np.array([np.abs(y - xi[j]) - D[j] + (2 * S.P[j] - 1) * IFQ[j] for j in range(3)])
    else:
        tau = c * (xi[2] - xi[0])
        IFd = []
        for j in range(3):
            aj = 2 * S.P[j] - S.F0(xi[j] + tau, al) - S.F0(xi[j] - tau, al)
            bj = 1 - S.F0(xi[j] + tau, al) + S.F0(xi[j] - tau, al)
            IFd.append(np.minimum(np.abs(y - xi[j]), tau) - D[j] + aj * IFQ[j] + bj * c * (IFQ[2] - IFQ[0]))
        IFd = np.array(IFd)
    k = (D[2] - D[0]) / D[1]
    IFk = (IFd[2] - IFd[0] - k * IFd[1]) / D[1]
    dxi, dD, kp = num_derivs(al, c)
    if abs(kp) < 1e-14:
        IFa = np.full_like(y, np.nan)
    else:
        IFa = IFk / kp
    IFs = (IFd[1] - dD[1] * IFa) / D[1]
    IFm = IFQ[1] - xi[1] * IFs - dxi[1] * IFa
    return np.array([IFm, IFs, IFa, IFk])


def breaks_qmad(al, c=None):
    xi, _ = consts(al, c)
    b = list(xi)
    if c is not None:
        tau = c * (xi[2] - xi[0])
        b += list(xi + tau) + list(xi - tau)
    return b


def avar_qmad(al, c=None):
    y, w = quad_nodes(al, breaks_qmad(al, c))
    I = if_qmad(y, al, c)
    fw = w * S.f0(y, al)
    V = (I * fw) @ I.T
    return V  # 4x4: m, s, alpha, kappa


# ----------------------------------------------------------------- MLE
def score(y, al, m=0.0, s=1.0):
    z = (y - m) / s
    w = S._w(al * z)
    return np.array([(z - al * w) / s, (-1 + z * z - al * z * w) / s, z * w])


def fisher(al):
    y, w = quad_nodes(al)
    u = score(y, al)
    return (u * (w * S.f0(y, al))) @ u.T


def if_ml(y, al):
    return np.linalg.solve(fisher(al), score(y, al))


def avar_ml(al):
    return np.linalg.inv(fisher(al))


# ---------------------------------------------------------------- MDPDE
def mdpde_mats(al, beta):
    y, w = quad_nodes(al)
    f = S.f0(y, al)
    u = score(y, al)
    J = (u * (w * f ** (1 + beta))) @ u.T
    xi = u @ (w * f ** (1 + beta))
    K = (u * (w * f ** (1 + 2 * beta))) @ u.T - np.outer(xi, xi)
    return J, K, xi


def if_mdpde(y, al, beta):
    J, K, xi = mdpde_mats(al, beta)
    return np.linalg.solve(J, score(y, al) * S.f0(y, al) ** beta - xi[:, None])


def avar_mdpde(al, beta):
    J, K, xi = mdpde_mats(al, beta)
    Ji = np.linalg.inv(J)
    return Ji @ K @ Ji


# ------------------------------------------- generic delta-method estimators
def _jac(g, v, h=1e-6):
    v = np.asarray(v, float)
    g0 = g(v)
    J = np.zeros((len(g0), len(v)))
    for i in range(len(v)):
        e = np.zeros_like(v)
        e[i] = h * max(1, abs(v[i]))
        J[:, i] = (g(v + e) - g(v - e)) / (2 * e[i])
    return J


def _theta3(est):
    return np.array(est[:3])


def g_qm(Q):
    y = None
    T = S.bowley_table()
    b = (Q[2] + Q[0] - 2 * Q[1]) / (Q[2] - Q[0])
    th = float(T._b2th(abs(b)))
    sgn = np.sign(b)
    s = (Q[2] - Q[0]) / float(T._iqr(th))
    m = Q[1] - sgn * s * float(T._xi2(th))
    return np.array([m, s, sgn * np.tan(th)])


def if_qm(y, al):
    xi, _ = consts(al)
    f = S.f0(xi, al)
    IFQ = np.array([(p - (y <= x)) / fx for p, x, fx in zip(S.P, xi, f)])
    return _jac(g_qm, xi) @ IFQ


def g_mom(r):
    m1, m2, m3 = r
    var = m2 - m1 ** 2
    mu3 = m3 - 3 * m1 * m2 + 2 * m1 ** 3
    g = mu3 / var ** 1.5
    rr = np.cbrt(2 * abs(g) / (4 - np.pi))
    d = np.sign(g) * rr / np.sqrt(1 + rr * rr) / S.SQ2OPI
    s = np.sqrt(var) / np.sqrt(1 - 2 * d * d / np.pi)
    m = m1 - s * d * S.SQ2OPI
    return np.array([m, s, d / np.sqrt(1 - d * d)])


def raw_moments(al):
    d = al / np.sqrt(1 + al ** 2)
    m1 = S.SQ2OPI * d
    m2 = 1.0
    m3 = S.SQ2OPI * d * (3 - d * d)
    return np.array([m1, m2, m3])


def if_mom(y, al):
    r = raw_moments(al)
    R = np.array([y - r[0], y ** 2 - r[1], y ** 3 - r[2]])
    return _jac(g_mom, r) @ R


def lmom_pop_full(al):
    l2, l3 = S._lmom_pop(al)
    d = al / np.sqrt(1 + al ** 2)
    return np.array([S.SQ2OPI * d, l2, l3])


def g_lm(l):
    T = S.ltable()
    t3 = l[2] / l[1]
    th = float(T._t2th(abs(t3)))
    sgn = np.sign(t3)
    s = l[1] / float(T._l2(th))
    m = l[0] - s * S.SQ2OPI * sgn * np.sin(th)
    return np.array([m, s, sgn * np.tan(th)])


def if_lm(y, al):
    from scipy.integrate import cumulative_trapezoid
    t = np.linspace(-12, 14, 52001)
    F = S.F0(t, min(al, S.AMAX))
    h2, h3 = 1 - 2 * F, -6 * F ** 2 + 6 * F - 1
    C2 = np.trapezoid(F * h2, t)
    C3 = np.trapezoid(F * h3, t)
    c2 = cumulative_trapezoid(h2, t, initial=0)
    c3 = cumulative_trapezoid(h3, t, initial=0)
    A2, A3 = c2[-1] - c2, c3[-1] - c3  # int_y^end h
    IF1 = y - S.SQ2OPI * al / np.sqrt(1 + al ** 2)
    IF2 = np.interp(y, t, A2) - C2
    IF3 = np.interp(y, t, A3) - C3
    L = lmom_pop_full(al)
    return _jac(g_lm, L) @ np.array([IF1, IF2, IF3])


def avar_generic(iff, al, breaks=()):
    y, w = quad_nodes(al, breaks, lo=-10, hi=12)
    I = iff(y, al)
    return (I * (w * S.f0(y, al))) @ I.T


# ================================================= population functionals
def mix_quantile(p, al, eps, x):
    """Quantile of (1-eps) SN(0,1,al) + eps Delta_x."""
    G = lambda q: (1 - eps) * S.F0(q, al) + eps * (x <= q) - p
    # point mass: check whether p falls in the jump
    Fx = (1 - eps) * S.F0(x, al)
    if Fx <= p <= Fx + eps:
        return x
    if p < Fx:
        return float(S.ppf0(np.array([p / (1 - eps)]), np.array([al]))[0])
    return float(S.ppf0(np.array([(p - eps) / (1 - eps)]), np.array([al]))[0])


def mixQ(al, eps, x):
    return np.array([mix_quantile(p, al, eps, x) for p in S.P])


def func_qmad(al, eps, x, c=None):
    Q = mixQ(al, eps, x)
    alc = min(al, S.AMAX)
    if c is None:
        d = np.array([(1 - eps) * S.H(q, alc) + eps * abs(x - q) for q in Q])
    else:
        t = c * (Q[2] - Q[0])
        d = np.array([(1 - eps) * S.Hwin(q, t, alc) + eps * min(abs(x - q), t) for q in Q])
    k = (d[2] - d[0]) / d[1]
    tab = S.table(c)
    sgn = 1.0 if k >= 0 else -1.0
    th = tab.theta_of_kappa(k)
    return S._finish(th, sgn, d[1], Q[1], tab), k


def func_qm(al, eps, x):
    Q = mixQ(al, eps, x)
    iqr = Q[2] - Q[0]
    b = (Q[2] + Q[0] - 2 * Q[1]) / iqr
    T = S.bowley_table()
    sgn = 1.0 if b >= 0 else -1.0
    th = np.pi / 2 if abs(b) >= T.bmax else float(T._b2th(abs(b)))
    s = iqr / float(T._iqr(th))
    m = Q[1] - sgn * s * float(T._xi2(th))
    return np.array([m, s, sgn * np.tan(th), sgn * np.sin(th)])


def func_mom(al, eps, x):
    r = (1 - eps) * raw_moments(al) + eps * np.array([x, x * x, x ** 3])
    m1, m2, m3 = r
    var = m2 - m1 ** 2
    g = (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / var ** 1.5
    if abs(g) >= S.G1MAX:
        d = np.sign(g)
    else:
        rr = np.cbrt(2 * abs(g) / (4 - np.pi))
        d = np.sign(g) * rr / np.sqrt(1 + rr * rr) / S.SQ2OPI
    s = np.sqrt(var / (1 - 2 * d * d / np.pi))
    m = m1 - s * d * S.SQ2OPI
    return np.array([m, s, d / np.sqrt(1 - d * d) if abs(d) < 1 else np.sign(d) * np.inf, d])


def func_lm(al, eps, x):
    lo, hi = min(-10, x - 1), max(12, x + 1)
    xs, w = quad_nodes(al, [x], lo=lo, hi=hi)
    G = (1 - eps) * S.F0(xs, al) + eps * (xs >= x)
    l1 = (1 - eps) * S.SQ2OPI * al / np.sqrt(1 + al ** 2) + eps * x
    l2 = np.sum(w * G * (1 - G))
    l3 = np.sum(w * G * (1 - G) * (2 * G - 1))
    T = S.ltable()
    t3 = l3 / l2
    sgn = 1.0 if t3 >= 0 else -1.0
    th = np.pi / 2 if abs(t3) >= T.t3max else float(T._t2th(abs(t3)))
    s = l2 / float(T._l2(th))
    d = sgn * np.sin(th)
    return np.array([l1 - s * S.SQ2OPI * d, s, sgn * np.tan(th), d])


def _wnll(par, y, wt):
    m, ls, a = par
    s = np.exp(ls)
    z = (y - m) / s
    ll = -ls - 0.5 * z * z + S.log_ndtr(a * z)
    w = S._w(a * z)
    g = np.array([np.sum(wt * (z / s - a * w / s)), np.sum(wt * (-1 + z * z - a * z * w)), np.sum(wt * z * w)])
    return -np.sum(wt * ll), -g


def func_ml(al, eps, x, starts=None, trunc=None):
    yq, wq = quad_nodes(al, lo=-10, hi=12)
    wt = (1 - eps) * wq * S.f0(yq, al)
    if trunc is not None:
        keep = (yq >= trunc[0]) & (yq <= trunc[1])
        wt = wt * keep
        inc = trunc[0] <= x <= trunc[1]
    else:
        inc = True
    y = np.append(yq, x)
    wt = np.append(wt, eps if inc else 0.0)
    wt = wt / wt.sum()
    if starts is None:
        starts = [(0, 0, al), (0, 0, -al), (x * eps, 0.5, 0), (-1, 0.5, 3), (1, 0.5, -3)]
    best = None
    for st in starts:
        r = minimize(_wnll, np.array(st, float), args=(y, wt), jac=True, method="L-BFGS-B",
                     bounds=[(None, None), (-5, 5), (-S.ALIM, S.ALIM)])
        if best is None or r.fun < best.fun:
            best = r
    m, ls, a = best.x
    return np.array([m, np.exp(ls), a, a / np.sqrt(1 + a * a)]), best.x


def func_scr_ml(al, eps, x, k=3.0, starts=None):
    Q = mixQ(al, eps, x)
    iqr = Q[2] - Q[0]
    return func_ml(al, eps, x, starts=starts, trunc=(Q[0] - k * iqr, Q[2] + k * iqr))


def _wdpd(par, y, wt, beta, T):
    m, ls, th = par
    s = np.exp(ls)
    a = np.tan(th)
    z = (y - m) / s
    logf = np.log(2) - ls - 0.5 * z * z - 0.5 * np.log(2 * np.pi) + S.log_ndtr(a * z)
    fb = np.exp(beta * logf)
    w = S._w(a * z)
    sm = z / s - a * w / s
    sls = -1 + z * z - a * z * w
    sa = z * w
    g = float(T.spl(th))
    dg = float(T.dspl(th))
    sb = np.exp(-beta * ls)
    c = 1 + 1 / beta
    obj = sb * g - c * np.sum(wt * fb)
    grad = np.array([-c * beta * np.sum(wt * fb * sm), -beta * sb * g - c * beta * np.sum(wt * fb * sls),
                     sb * dg - c * beta * np.sum(wt * fb * sa) * (1 + a * a)])
    return obj, grad


def func_mdpde(al, eps, x, beta=0.5, starts=None):
    T = S.dpd_table(beta)
    yq, wq = quad_nodes(al, lo=-10, hi=12)
    wt = np.append((1 - eps) * wq * S.f0(yq, al), eps)
    y = np.append(yq, x)
    if starts is None:
        starts = [(0, 0, np.arctan(al)), (0, 0, -np.arctan(al)), (0, 0, 0.0)]
    best = None
    for st in starts:
        r = minimize(_wdpd, np.array(st, float), args=(y, wt, beta, T), jac=True, method="L-BFGS-B",
                     bounds=[(None, None), (-5, 5), (-S.THLIM, S.THLIM)])
        if best is None or r.fun < best.fun:
            best = r
    m, ls, th = best.x
    return np.array([m, np.exp(ls), np.tan(th), np.sin(th)]), best.x
