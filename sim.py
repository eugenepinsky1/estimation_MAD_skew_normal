"""Monte Carlo experiments.  Usage: python sim.py EXPERIMENT [EXPERIMENT ...]

Every configuration has its own seed, BASE_SEED + crc32(config key), and the
per-replicate estimates are written to results/raw/<key>.npz.  The number of
outliers in a sample of size n is fixed at round(eps * n) (they replace the
first round(eps * n) observations of an i.i.d. sample), except in the
experiment 'random_count', where it is Binomial(n, eps).
"""
import os, sys, json, time, zlib, numpy as np
from scipy.stats import skewnorm
import snlib as S

BASE_SEED = 20261127
RAW = "results/raw/"
os.makedirs(RAW, exist_ok=True)
METH = ["Q-MAD", "WQ-MAD", "WQ-MAD1", "QM", "MoM", "LM", "MLE", "Scr+MLE", "MDPDE"]


def seed_of(key):
    return BASE_SEED + zlib.crc32(key.encode())


def pop_quartiles(al):
    xi, _ = S.quart_consts(np.array([abs(al)]))
    xi = xi[0]
    return xi if al >= 0 else -xi[::-1]


def contaminate(y, al, eps, kind, k, rng, random_count=False):
    n = len(y)
    if eps == 0 or kind == "none":
        return y
    nout = rng.binomial(n, eps) if random_count else int(round(eps * n))
    if nout == 0:
        return y
    q1, q2, q3 = pop_quartiles(al)
    iqr = q3 - q1
    y = y.copy()
    if kind in ("R", "L", "B"):
        u = np.abs(rng.normal(0, 0.25 * iqr, nout))
        side = {"R": np.ones(nout), "L": -np.ones(nout), "B": rng.choice([-1.0, 1.0], nout)}[kind]
        out = np.where(side > 0, q3 + k * iqr + u, q1 - k * iqr - u)
    elif kind == "S3":  # same shape, three times the scale: overlaps the bulk
        out = 3 * skewnorm.rvs(al, size=nout, random_state=rng)
    elif kind == "Nw":  # wide symmetric normal centred at the median
        out = rng.normal(q2, 2 * iqr, nout)
    elif kind == "Mir":  # mirror-image component SN(0,1,-alpha) shifted to the lower quartile
        out = skewnorm.rvs(-al, size=nout, random_state=rng) + (q1 - pop_quartiles(-al)[1])
    else:
        raise ValueError(kind)
    y[:nout] = out
    return y


def fit_all(y, ref_q, methods=METH):
    E = np.full((len(methods), 5), np.nan)
    for i, mth in enumerate(methods):
        try:
            est = S.METHODS[mth](y)
        except Exception:
            est = np.full(4, np.nan)
        E[i, :4] = est
        E[i, 4] = S.w1_sn(est, ref_q)
    return E


def run_config(key, al, n, eps, kind, k=5.0, R=500, methods=METH, random_count=False, force=False):
    fn = RAW + key + ".npz"
    if os.path.exists(fn) and not force:
        return
    rng = np.random.default_rng(seed_of(key))
    ref_q = S.ref_quantiles_sn(0, 1, al)
    out = np.zeros((R, len(methods), 5))
    t0 = time.time()
    for r in range(R):
        y = skewnorm.rvs(al, size=n, random_state=rng)
        y = contaminate(y, al, eps, kind, k, rng, random_count)
        out[r] = fit_all(y, ref_q, methods)
    np.savez_compressed(fn, est=out, methods=np.array(methods), al=al, n=n, eps=eps, kind=kind, k=k, R=R,
                        seed=seed_of(key))
    print(f"{key}: {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------- experiment grids
def configs_main():
    C = []
    for al in [3, 1, 5, 0.5, 0]:
        for n in [500, 100, 250, 1000]:
            C.append((f"main_a{al}_n{n}_e0_none", al, n, 0.0, "none", 5.0))
            for kind in ["R", "L", "B"]:
                for e in [0.01, 0.025, 0.05, 0.10]:
                    C.append((f"main_a{al}_n{n}_e{e}_{kind}", al, n, e, kind, 5.0))
    return C


def configs_dist():
    C = []
    for al in [3, 1]:
        for kind in ["R", "L"]:
            for k in [0.5, 1, 2, 3, 5, 7.5, 10, 15, 20]:
                C.append((f"dist_a{al}_{kind}_k{k}", al, 500, 0.05, kind, float(k)))
    return C


def configs_overlap():
    C = []
    for al in [3, 1]:
        for kind in ["S3", "Nw", "Mir"]:
            for e in [0.05, 0.10, 0.20]:
                C.append((f"ovl_a{al}_{kind}_e{e}", al, 500, e, kind, 0.0))
    return C


def configs_random_count():
    C = []
    for al in [3, 1]:
        for kind in ["L", "R"]:
            for e in [0.01, 0.05]:
                C.append((f"rc_a{al}_n500_e{e}_{kind}", al, 500, e, kind, 5.0))
    return C


def run(configs, R=500, **kw):
    for c in configs:
        key, al, n, e, kind, k = c
        run_config(key, al, n, e, kind, k, R=R, **kw)


if __name__ == "__main__":
    meta = dict(numpy=np.__version__, scipy=__import__("scipy").__version__, python=sys.version, base_seed=BASE_SEED)
    json.dump(meta, open("results/versions.json", "w"), indent=1)
    for ex in sys.argv[1:]:
        if ex == "main":
            run(configs_main())
        elif ex == "dist":
            run(configs_dist(), R=1000)
        elif ex == "overlap":
            run(configs_overlap())
        elif ex == "random_count":
            run(configs_random_count(), random_count=True)
        elif ex == "reverse":  # second worker: all experiments in reverse order
            allc = [(c, 500, {}) for c in configs_main()] + [(c, 1000, {}) for c in configs_dist()] + \
                   [(c, 500, {}) for c in configs_overlap()] + [(c, 500, dict(random_count=True)) for c in configs_random_count()]
            for c, R, kw in reversed(allc):
                key, al, n, e, kind, k = c
                if os.path.exists(RAW + key + ".npz") or os.path.exists(RAW + key + ".lock"):
                    continue
                open(RAW + key + ".lock", "w").close()
                run_config(key, al, n, e, kind, k, R=R, **kw)
                os.remove(RAW + key + ".lock")
        elif ex == "smoke":
            run_config("smoke", 3, 500, 0.05, "L", 5.0, R=20, force=True)
