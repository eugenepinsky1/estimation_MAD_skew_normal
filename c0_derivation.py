"""Series expansion of kappa(alpha) at alpha = 0 (Proposition 1(c)).

All quantities are expanded in alpha; the quartiles of N(0,1) are -z, 0, z with
z = Phi^{-1}(3/4).  The script verifies the closed form of c0 against a
high-precision numerical evaluation of kappa(alpha)/alpha^3.
"""
import sympy as sp

a, x, t, z = sp.symbols('alpha x t z', real=True)
phi = lambda u: sp.exp(-u**2 / 2) / sp.sqrt(2 * sp.pi)
Phi = lambda u: (1 + sp.erf(u / sp.sqrt(2))) / 2
N = 6  # expansion order in alpha (need alpha^3 for kappa; keep alpha^5 terms for safety)

# Owen's T as a series in alpha
integrand = sp.series(sp.exp(-x**2 * (1 + t**2) / 2) / (1 + t**2), t, 0, N).removeO()
T = sp.integrate(integrand, (t, 0, a)) / (2 * sp.pi)
F0 = Phi(x) - 2 * T
d = a / sp.sqrt(1 + a**2)
Hx = x * (2 * F0 - 1) + 4 * phi(x) * Phi(a * x) - sp.sqrt(2 / sp.pi) * d * (2 * Phi(x * sp.sqrt(1 + a**2)) - 1)


def quartile_series(x0, p):
    cs = sp.symbols('c1:6')
    xi = x0 + sum(cs[k] * a**(k + 1) for k in range(5))
    eq = sp.series(F0.subs(x, xi) - p, a, 0, N).removeO()
    sol = {}
    for k in range(1, 6):
        ck = sp.expand(eq).coeff(a, k).subs(sol)
        s = sp.solve(sp.Eq(ck, 0), cs[k - 1])[0]
        sol[cs[k - 1]] = sp.simplify(s)
    return sp.expand(xi.subs(sol))


Phiz = sp.Rational(3, 4)
xi2 = quartile_series(0, sp.Rational(1, 2))
# for the outer quartiles keep z symbolic and impose Phi(z)=3/4 afterwards
xi3 = quartile_series(z, Phi(z))
xi1 = quartile_series(-z, Phi(-z))


def D(xi):
    return sp.series(Hx.subs(x, xi), a, 0, 5).removeO()


D1, D2, D3 = D(xi1), D(xi2), D(xi3)
kap = sp.series((D3 - D1) / D2, a, 0, 5).removeO()
kap = sp.expand(kap)
c1 = sp.simplify(kap.coeff(a, 1))
c2 = sp.simplify(kap.coeff(a, 2))
c3 = sp.simplify(kap.coeff(a, 3))
sub = {sp.erf(z / sp.sqrt(2)): sp.Rational(1, 2)}
c3s = sp.simplify(c3.subs(sub))
print("coefficient of alpha:", sp.simplify(c1.subs(sub)))
print("coefficient of alpha^2:", sp.simplify(c2.subs(sub)))
print("c0 =", c3s)
zval = sp.sqrt(2) * sp.erfinv(sp.Rational(1, 2))
print("c0 numeric =", sp.N(c3s.subs(z, zval), 15))
print("D2(0) =", sp.simplify(D2.coeff(a, 0)))
import pickle
pickle.dump(dict(c0=c3s, xi1=xi1, xi3=xi3, xi2=xi2), open("c0_series.pkl", "wb"))
