"""Core closed forms and estimators for the skew-normal MAD paper.

Conventions
-----------
* SN(m, s, alpha); standard variable X ~ SN(0, 1, alpha); delta = alpha / sqrt(1 + alpha^2).
* Shape tables are indexed by the angle theta = arctan(alpha) in [0, pi/2],
  so delta = sin(theta).  theta = pi/2 is the half-normal limit.
* Every estimator returns a numpy array (m, s, alpha, delta).  alpha may be +-inf
  (half-normal boundary); delta is then +-1.  A degenerate sample (zero IQR or
  zero MAD about the median) returns NaNs.
"""
import numpy as np
from scipy.special import owens_t, ndtr, ndtri, log_ndtr
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import minimize, brentq
from scipy import integrate

SQ2PI = np.sqrt(2 * np.pi)
SQ2OPI = np.sqrt(2 / np.pi)
P = np.array([0.25, 0.5, 0.75])
AMAX = 1e8  # numerical stand-in for alpha = infinity
CSTAR = 1.2  # default truncation constant of WQ-MAD (minimax asymptotic MSE, Section 6)


def phi(x):
    return np.exp(-0.5 * x * x) / SQ2PI


def Phi(x):
    return ndtr(x)


def F0(x, al):
    """Standard skew-normal cdf."""
    al = np.clip(al, -AMAX, AMAX)
    return Phi(x) - 2 * owens_t(x, al)


def f0(x, al):
    return 2 * phi(x) * Phi(al * x)


def _mono_pchip(v, th):
    """PCHIP inverse th(v) using the strictly increasing part of v."""
    keep = np.concatenate([[True], np.diff(np.maximum.accumulate(v)) > 0])
    vv, tt = v[keep], th[keep]
    return PchipInterpolator(vv, tt)


def ppf0(p, al, x0=None, iters=60):
    """Standard skew-normal quantile, vectorised safeguarded Newton."""
    p = np.asarray(p, float)
    al = np.clip(np.asarray(al, float) * np.ones_like(p), -AMAX, AMAX)
    d = al / np.sqrt(1 + al ** 2)
    if x0 is None:
        # start: mixture of normal and half-normal quantiles
        hn = np.where(al >= 0, ndtri((1 + p) / 2), -ndtri((2 - p) / 2))
        x = (1 - d ** 2) * ndtri(p) + d ** 2 * hn
    else:
        x = np.array(x0, float) * np.ones_like(p)
    lo = np.full_like(p, -40.0)
    hi = np.full_like(p, 40.0)
    for _ in range(iters):
        Fx = F0(x, al) - p
        lo = np.where(Fx < 0, x, lo)
        hi = np.where(Fx > 0, x, hi)
        fx = f0(x, al)
        step = Fx / np.maximum(fx, 1e-300)
        xn = x - step
        bad = (xn < lo) | (xn > hi) | ~np.isfinite(xn)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        if np.all(np.abs(xn - x) < 1e-14 * (1 + np.abs(x))):
            x = xn
            break
        x = xn
    return x


def H(a, al):
    """E|X - a| for X ~ SN(0,1,al) (eq. (3) of the paper)."""
    al = np.clip(al, -AMAX, AMAX)
    d = al / np.sqrt(1 + al ** 2)
    return (a * (2 * F0(a, al) - 1) + 4 * phi(a) * Phi(al * a)
            - SQ2OPI * d * (2 * Phi(a * np.sqrt(1 + al ** 2)) - 1))


def dH_dal(a, al):
    return SQ2OPI * (1 - 2 * Phi(a * np.sqrt(1 + al ** 2))) / (1 + al ** 2) ** 1.5


def dF0_dal(x, al):
    return -np.exp(-0.5 * x * x * (1 + al ** 2)) / (np.pi * (1 + al ** 2))


def Hwin(a, t, al):
    """E min(|X-a|, t) (Lemma: winsorized MAD)."""
    return t + H(a, al) - 0.5 * (H(a + t, al) + H(a - t, al))


# ---------------------------------------------------------------- half-normal
def _hn_H(a):
    a = np.asarray(a, float)
    # E| |Z| - a |; for a < 0 it is E|Z| - a
    return np.where(a >= 0, a * (4 * Phi(a) - 3) + 4 * phi(a) - SQ2OPI, SQ2OPI - a)


HN_XI = ndtri((1 + P) / 2)


def quart_consts(al, c=None):
    """Quartiles xi_j and (winsorized) quartile MADs D_j for alpha >= 0 array."""
    al = np.atleast_1d(np.asarray(al, float))
    xi = np.stack([ppf0(np.full_like(al, p), al) for p in P], axis=-1)
    inf = ~np.isfinite(al) | (al >= AMAX)
    if np.any(inf):
        xi[inf] = HN_XI
    alc = np.where(inf, AMAX, al)
    if c is None:
        D = np.stack([H(xi[:, j], alc) for j in range(3)], axis=-1)
    else:
        tau = c * (xi[:, 2] - xi[:, 0])
        D = np.stack([Hwin(xi[:, j], tau, alc) for j in range(3)], axis=-1)
    return xi, D


class ShapeTable:
    """Tabulated xi_j(alpha), D_j(alpha) and kappa(alpha) on theta = atan(alpha) in [0, pi/2]."""

    def __init__(self, c=None, N=6001):
        self.c = c
        th = np.linspace(0, np.pi / 2, N)
        al = np.tan(th[:-1])
        al = np.append(al, np.inf)
        xi, D = quart_consts(al, c)
        self.th, self.xi, self.D = th, xi, D
        self.kap = (D[:, 2] - D[:, 0]) / D[:, 1]
        self.kmax = self.kap[-1]
        self.mono = bool(np.all(np.diff(self.kap) > 0))
        self._k2th = _mono_pchip(self.kap, th)
        self._D2 = CubicSpline(th, D[:, 1])
        self._xi2 = CubicSpline(th, xi[:, 1])

    def theta_of_kappa(self, k):
        """Inverse of kappa on [0, kmax); returns pi/2 at or beyond the boundary."""
        k = np.abs(k)
        if k >= self.kmax:
            return np.pi / 2
        if self._k2th is not None:
            return float(self._k2th(k))
        # non-monotone table: smallest root
        i = np.argmax(self.kap >= k)
        return float(np.interp(k, self.kap[i - 1:i + 1], self.th[i - 1:i + 1]))

    def D2(self, th):
        return float(self._D2(th))

    def xi2(self, th):
        return float(self._xi2(th))


_TABLES = {}


def table(c=None):
    key = None if c is None else round(float(c), 6)
    if key not in _TABLES:
        _TABLES[key] = ShapeTable(c)
    return _TABLES[key]


def _finish(th, sign, scale_stat, Q2, tab):
    a = np.tan(th) if th < np.pi / 2 - 1e-12 else np.inf
    D2 = tab.D2(th)
    xi2 = tab.xi2(th)
    s = scale_stat / D2
    m = Q2 - sign * s * xi2
    al = sign * a
    d = sign * np.sin(th)
    return np.array([m, s, al, d])


NANS = np.array([np.nan] * 4)


def quartiles(y):
    return np.percentile(y, [25, 50, 75])  # type 7 (Hyndman & Fan)


def qmad_fit(y, c=None):
    """Q-MAD (c=None) or WQ-MAD with truncation constant c."""
    y = np.asarray(y, float)
    Q = quartiles(y)
    if c is None:
        dev = np.abs(y[:, None] - Q[None, :])
    else:
        t = c * (Q[2] - Q[0])
        if t <= 0:
            return NANS.copy()
        dev = np.minimum(np.abs(y[:, None] - Q[None, :]), t)
    d = dev.mean(axis=0)
    if d[1] <= 0:
        return NANS.copy()
    k = (d[2] - d[0]) / d[1]
    tab = table(c)
    sign = 1.0 if k >= 0 else -1.0
    th = tab.theta_of_kappa(k)
    return _finish(th, sign, d[1], Q[1], tab)


def kappa_hat(y, c=None):
    y = np.asarray(y, float)
    Q = quartiles(y)
    if c is None:
        dev = np.abs(y[:, None] - Q[None, :])
    else:
        dev = np.minimum(np.abs(y[:, None] - Q[None, :]), c * (Q[2] - Q[0]))
    d = dev.mean(axis=0)
    return (d[2] - d[0]) / d[1]


def wqmad_fit(y, c=CSTAR):
    return qmad_fit(y, c)


# ------------------------------------------------------------ quartile matching
class _BowleyTable:
    def __init__(self, N=6001):
        th = np.linspace(0, np.pi / 2, N)
        al = np.append(np.tan(th[:-1]), np.inf)
        xi, _ = quart_consts(al)
        self.th, self.xi = th, xi
        self.b = (xi[:, 2] + xi[:, 0] - 2 * xi[:, 1]) / (xi[:, 2] - xi[:, 0])
        self.bmax = self.b[-1]
        self._b2th = _mono_pchip(self.b, th)
        self._iqr = CubicSpline(th, xi[:, 2] - xi[:, 0])
        self._xi2 = CubicSpline(th, xi[:, 1])


_BT = None


def bowley_table():
    global _BT
    if _BT is None:
        _BT = _BowleyTable()
    return _BT


def qm_fit(y):
    y = np.asarray(y, float)
    Q = quartiles(y)
    iqr = Q[2] - Q[0]
    if iqr <= 0:
        return NANS.copy()
    b = (Q[2] + Q[0] - 2 * Q[1]) / iqr
    T = bowley_table()
    sign = 1.0 if b >= 0 else -1.0
    th = np.pi / 2 if abs(b) >= T.bmax else float(T._b2th(abs(b)))
    s = iqr / float(T._iqr(th))
    m = Q[1] - sign * s * float(T._xi2(th))
    a = np.tan(th) if th < np.pi / 2 - 1e-12 else np.inf
    return np.array([m, s, sign * a, sign * np.sin(th)])


# ------------------------------------------------------------- method of moments
G1MAX = 0.5 * (4 - np.pi) * (SQ2OPI) ** 3 / (1 - 2 / np.pi) ** 1.5


def mom_fit(y):
    y = np.asarray(y, float)
    mu, sd = y.mean(), y.std()
    g = ((y - mu) ** 3).mean() / sd ** 3
    if abs(g) >= G1MAX:
        d = np.sign(g)
    else:
        r = np.cbrt(2 * abs(g) / (4 - np.pi))  # = mu_z / sigma_z
        muz = r / np.sqrt(1 + r * r)          # mu_z = delta*sqrt(2/pi)
        d = np.sign(g) * muz / SQ2OPI
    d = float(np.clip(d, -1, 1))
    s = sd / np.sqrt(1 - 2 * d * d / np.pi)
    m = mu - s * d * SQ2OPI
    a = d / np.sqrt(1 - d * d) if abs(d) < 1 else np.sign(d) * np.inf
    return np.array([m, s, a, d])


# ------------------------------------------------------------------ L-moments
def _lmom_pop(al):
    """lambda_2 and lambda_3 of SN(0,1,al) by quadrature."""
    alc = min(al, AMAX)
    lo = -10 if al < 50 else -1e-9
    f2 = lambda x: F0(x, alc) * (1 - F0(x, alc))
    f3 = lambda x: F0(x, alc) * (1 - F0(x, alc)) * (2 * F0(x, alc) - 1)
    if al >= AMAX or not np.isfinite(al):
        f2 = lambda x: (2 * Phi(x) - 1) * (2 - 2 * Phi(x))
        f3 = lambda x: (2 * Phi(x) - 1) * (2 - 2 * Phi(x)) * (4 * Phi(x) - 3)
        lo = 0.0
    l2 = integrate.quad(f2, lo, 12, limit=200, epsabs=1e-13)[0]
    l3 = integrate.quad(f3, lo, 12, limit=200, epsabs=1e-13)[0]
    return l2, l3


class _LTable:
    def __init__(self, N=1201):
        th = np.linspace(0, np.pi / 2, N)
        al = np.append(np.tan(th[:-1]), np.inf)
        L = np.array([_lmom_pop(a) for a in al])
        self.th, self.l2 = th, L[:, 0]
        self.t3 = L[:, 1] / L[:, 0]
        self.t3max = self.t3[-1]
        self._t2th = _mono_pchip(self.t3, th)
        self._l2 = CubicSpline(th, self.l2)


_LT = None


def ltable():
    global _LT
    if _LT is None:
        import os, pickle
        fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_ltable.pkl")
        if os.path.exists(fn):
            _LT = pickle.load(open(fn, "rb"))
        else:
            _LT = _LTable()
            pickle.dump(_LT, open(fn, "wb"))
    return _LT


def sample_lmoments(y):
    x = np.sort(np.asarray(y, float))
    n = len(x)
    i = np.arange(n)
    b0 = x.mean()
    b1 = np.sum(i * x) / (n * (n - 1))
    b2 = np.sum(i * (i - 1) * x) / (n * (n - 1) * (n - 2))
    return b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0


def lm_fit(y):
    l1, l2, l3 = sample_lmoments(y)
    if l2 <= 0:
        return NANS.copy()
    t3 = l3 / l2
    T = ltable()
    sign = 1.0 if t3 >= 0 else -1.0
    th = np.pi / 2 if abs(t3) >= T.t3max else float(T._t2th(abs(t3)))
    s = l2 / float(T._l2(th))
    d = sign * np.sin(th)
    m = l1 - s * SQ2OPI * d
    a = np.tan(th) if th < np.pi / 2 - 1e-12 else np.inf
    return np.array([m, s, sign * a, d])


# ------------------------------------------------------------------------ MLE
ALIM = 100.0


def _w(t):
    # phi(t)/Phi(t), stable
    with np.errstate(over='ignore'):
        return np.exp(-0.5 * t * t - log_ndtr(t)) / SQ2PI


def _nll(par, y):
    m, ls, a = par
    s = np.exp(ls)
    z = (y - m) / s
    ll = -ls - 0.5 * z * z + log_ndtr(a * z)
    w = _w(a * z)
    g_m = np.sum(z / s - a * w / s)
    g_ls = np.sum(-1 + z * z - a * z * w)
    g_a = np.sum(z * w)
    return -np.sum(ll), -np.array([g_m, g_ls, g_a])


def _start(est):
    m, s, a, d = est
    if not np.all(np.isfinite([m, s])) or s <= 0:
        return None
    a = float(np.clip(a if np.isfinite(a) else np.sign(a) * ALIM, -ALIM, ALIM))
    return np.array([m, np.log(s), a])


def ml_fit(y, starts=None):
    y = np.asarray(y, float)
    if starts is None:
        mu, sd = y.mean(), y.std()
        starts = [qmad_fit(y), mom_fit(y), np.array([mu - sd, sd * 1.4, 2.0, 0]),
                  np.array([mu + sd, sd * 1.4, -2.0, 0])]
    best = None
    for st in starts:
        x0 = _start(st)
        if x0 is None:
            continue
        r = minimize(_nll, x0, args=(y,), jac=True, method="L-BFGS-B",
                     bounds=[(None, None), (None, None), (-ALIM, ALIM)],
                     options=dict(maxiter=500, gtol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    m, ls, a = best.x
    return np.array([m, np.exp(ls), a, a / np.sqrt(1 + a * a)])


def screen_ml_fit(y, k=3.0):
    """Remove points outside Tukey's outer fences [Q1 - k IQR, Q3 + k IQR], then MLE."""
    y = np.asarray(y, float)
    Q = quartiles(y)
    iqr = Q[2] - Q[0]
    keep = (y >= Q[0] - k * iqr) & (y <= Q[2] + k * iqr)
    return ml_fit(y[keep])


# ---------------------------------------------------------------------- MDPDE
class _DPDTable:
    """g(theta) = int f0(x; tan theta)^(1+beta) dx on theta in [-pi/2, pi/2]."""

    def __init__(self, beta, N=801):
        self.beta = beta
        th = np.linspace(0, np.pi / 2, N)
        x = np.linspace(-12, 12, 24001)
        dx = x[1] - x[0]
        g = []
        for t in th:
            a = np.tan(t) if t < np.pi / 2 - 1e-12 else AMAX
            g.append(np.sum(f0(x, a) ** (1 + beta)) * dx)
        g = np.array(g)
        thf = np.concatenate([-th[::-1], th[1:]])
        gf = np.concatenate([g[::-1], g[1:]])
        self.spl = CubicSpline(thf, gf)
        self.dspl = self.spl.derivative()


_DT = {}


def dpd_table(beta):
    if beta not in _DT:
        import os, pickle
        fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"cache_dpd_{beta}.pkl")
        if os.path.exists(fn):
            _DT[beta] = pickle.load(open(fn, "rb"))
        else:
            _DT[beta] = _DPDTable(beta)
            pickle.dump(_DT[beta], open(fn, "wb"))
    return _DT[beta]


THLIM = np.arctan(ALIM)


def _dpd_obj(par, y, beta, T):
    m, ls, th = par
    s = np.exp(ls)
    a = np.tan(th)
    z = (y - m) / s
    logf = np.log(2) - ls - 0.5 * z * z - 0.5 * np.log(2 * np.pi) + log_ndtr(a * z)
    fb = np.exp(beta * logf)
    w = _w(a * z)
    sm = z / s - a * w / s
    sls = -1 + z * z - a * z * w
    sa = z * w
    g = float(T.spl(th))
    dg = float(T.dspl(th))
    sb = np.exp(-beta * ls)
    c = (1 + 1 / beta)
    obj = sb * g - c * fb.mean()
    grad = np.array([
        -c * beta * np.mean(fb * sm),
        -beta * sb * g - c * beta * np.mean(fb * sls),
        sb * dg - c * beta * np.mean(fb * sa) * (1 + a * a),
    ])
    return obj, grad


def mdpde_fit(y, beta=0.5, starts=None):
    y = np.asarray(y, float)
    T = dpd_table(beta)
    if starts is None:
        Q = quartiles(y)
        md = np.median(np.abs(y - Q[1]))
        starts = [wqmad_fit(y), qm_fit(y), np.array([Q[1], 1.48 * md, 0.0, 0.0])]
    best = None
    for st in starts:
        if not np.all(np.isfinite(st[:2])) or st[1] <= 0:
            continue
        a0 = st[2] if np.isfinite(st[2]) else np.sign(st[2]) * ALIM
        x0 = np.array([st[0], np.log(st[1]), np.clip(np.arctan(a0), -THLIM, THLIM)])
        r = minimize(_dpd_obj, x0, args=(y, beta, T), jac=True, method="L-BFGS-B",
                     bounds=[(None, None), (None, None), (-THLIM, THLIM)],
                     options=dict(maxiter=500, gtol=1e-9))
        if best is None or r.fun < best.fun:
            best = r
    m, ls, th = best.x
    a = np.tan(th)
    return np.array([m, np.exp(ls), a, np.sin(th)])


# -------------------------------------------------------------- W1 distances
NU = 2000
_U = (np.arange(NU) + 0.5) / NU
_QT = None


def _qtab():
    global _QT
    import os, pickle
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_qtab.pkl")
    if _QT is None and os.path.exists(fn):
        _QT = pickle.load(open(fn, "rb"))
    if _QT is None:
        th = np.linspace(0, np.pi / 2, 1601)
        al = np.append(np.tan(th[:-1]), AMAX)
        Z = np.array([ppf0(_U, np.full(NU, a)) for a in al])
        Z[-1] = ndtri((1 + _U) / 2)
        _QT = (th, Z)
        pickle.dump(_QT, open(fn, "wb"))
    return _QT


def std_quantiles(al):
    """xi(u; al) on the grid _U, from table + 3 Newton steps."""
    th, Z = _qtab()
    sign = 1.0 if al >= 0 else -1.0
    t = np.arctan(abs(al)) if np.isfinite(al) else np.pi / 2
    if t >= th[-2]:
        z = ndtri((1 + _U) / 2)
    else:
        i = min(int(t / (th[1] - th[0])), len(th) - 2)
        w = (t - th[i]) / (th[i + 1] - th[i])
        x0 = (1 - w) * Z[i] + w * Z[i + 1]
        z = ppf0(_U, np.full(NU, abs(al)), x0=x0, iters=4)
    return z if sign > 0 else -z[::-1]


def sn_ppf(u, m, s, al):
    return m + s * std_quantiles(al)


def w1_sn(est, ref_q):
    """W1 between fitted SN(est) and a reference given by its quantiles on _U."""
    m, s, a, d = est
    if not np.all(np.isfinite([m, s])):
        return np.nan
    q = m + s * std_quantiles(a)
    return np.mean(np.abs(q - ref_q))


def ref_quantiles_sn(m, s, al):
    return m + s * std_quantiles(al)


METHODS = {
    "Q-MAD": qmad_fit,
    "WQ-MAD": wqmad_fit,
    "WQ-MAD1": lambda y: qmad_fit(y, 1.0),
    "QM": qm_fit,
    "MoM": mom_fit,
    "LM": lm_fit,
    "MLE": ml_fit,
    "Scr+MLE": screen_ml_fit,
    "MDPDE": mdpde_fit,
}
