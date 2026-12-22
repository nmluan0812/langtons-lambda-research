"""Numba kernel for single-seed spreading (hashed rules and annealed control, 1D/2D).
Hashed results match spread.spread exactly (tested). 1D is run as a 1 x S lattice."""
import numpy as np
from numba import njit
from lambdaca import NBHD

_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_G, _S30, _S27, _S31, _S11 = (np.uint64(x) for x in (0x9E3779B97F4A7C15, 30, 27, 31, 11))


@njit(cache=True, inline="always")
def _mix(h):
    h = (h ^ (h >> _S30)) * _M1
    h = (h ^ (h >> _S27)) * _M2
    return h ^ (h >> _S31)


@njit(cache=True)
def _run(offs, K, lam, seeds, s0s, T, ncap, cps, annealed, skew, rng_seed):
    n, no = seeds.shape[0], offs.shape[0]
    ry, rx = np.abs(offs[:, 0]).max(), np.abs(offs[:, 1]).max()
    SY, SX = 2 * ry * (T + 1) + 3, 2 * rx * (T + 1) + 3
    cy, cx = SY // 2, SX // 2
    g, g2 = np.zeros((SY, SX), np.uint32), np.zeros((SY, SX), np.uint32)
    vals = np.zeros(no, np.uint32)
    died = np.empty(n, np.int64)
    Ncp = np.zeros((n, cps.shape[0]), np.int64)
    Scp = np.zeros((n, cps.shape[0]), np.int64)
    Nrow = np.zeros(T + 1, np.int64)
    Srow = np.zeros(T + 1, np.int64)
    np.random.seed(rng_seed)
    scale = 1.0 / 9007199254740992.0
    for i in range(n):
        g[cy, cx] = s0s[i]
        ylo = yhi = cy
        xlo = xhi = cx
        Nrow[:] = 0
        Srow[:] = 0
        Nrow[0] = 1
        died[i] = T + 1
        for t in range(1, T + 1):
            cnt, rr, nylo, nyhi, nxlo, nxhi = 0, 0, SY, -1, SX, -1
            for y in range(ylo - ry, yhi + ry + 1):
                for x in range(xlo - rx, xhi + rx + 1):
                    quiet = True
                    for k in range(no):
                        vals[k] = g[y + offs[k, 0], x + offs[k, 1]]
                        if vals[k] != 0:
                            quiet = False
                    out = 0
                    if not quiet:
                        if annealed:
                            if np.random.random() < lam:
                                out = 1
                        else:
                            h = np.uint64(seeds[i])
                            for k in range(no):
                                h = _mix(h ^ (np.uint64(vals[k]) + _G))
                            if float(h >> _S11) * scale < lam:
                                v = float(_mix(h ^ _G) >> _S11) * scale
                                if skew:
                                    v = v * v * v
                                out = 1 + int(v * (K - 1))
                    g2[y, x] = out
                    if out != 0:
                        cnt += 1
                        rr += (y - cy) ** 2 + (x - cx) ** 2
                        nylo, nyhi = min(nylo, y), max(nyhi, y)
                        nxlo, nxhi = min(nxlo, x), max(nxhi, x)
            for y in range(ylo, yhi + 1):
                for x in range(xlo, xhi + 1):
                    g[y, x] = 0
            g, g2 = g2, g
            if cnt == 0:
                died[i] = t
                break
            Nrow[t] = cnt
            Srow[t] = rr
            ylo, yhi, xlo, xhi = nylo, nyhi, nxlo, nxhi
            if cnt > ncap:
                Nrow[t:] = cnt
                Srow[t:] = rr
                break
        for y in range(ylo, yhi + 1):
            for x in range(xlo, xhi + 1):
                g[y, x] = 0
        for j in range(cps.shape[0]):
            Ncp[i, j] = Nrow[cps[j]]
            Scp[i, j] = Srow[cps[j]]
    return died, Ncp, Scp


def checkpoints(T):
    return [2**k for k in range(int(np.log2(T)) + 1)]


def fast_trials(nbhd, K, lam, trials, T, ncap=20000, annealed=False, skew=False, seed=0, r2=False):
    """Returns (died, Ncp, cps, rule_seeds, s0s); died = T+1 means survived.
    With r2=True a sixth item is appended: sum of squared distances of active cells from the seed at each
    checkpoint (lower bound for runs that hit the active-cell cap)."""
    offs = np.array([(0,) + o if len(o) == 1 else o for o in NBHD[nbhd]], dtype=np.int64)
    rng = np.random.default_rng([seed, list(NBHD).index(nbhd), K, int(round(lam * 1e6)), annealed])
    seeds = rng.integers(0, 2**32, trials).astype(np.uint64)
    s0s = np.ones(trials, np.uint32) if annealed else rng.integers(1, max(K, 2), trials).astype(np.uint32)
    cps = np.array(checkpoints(T), np.int64)
    died, Ncp, Scp = _run(offs, K, lam, seeds, s0s, T, ncap, cps, annealed, skew, int(rng.integers(2**31)))
    return (died, Ncp, cps, seeds, s0s, Scp) if r2 else (died, Ncp, cps, seeds, s0s)
