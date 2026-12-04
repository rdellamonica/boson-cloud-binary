#!/usr/bin/env python3
"""
get_initial_state_molecular_fast.py: the molecular (dressed) initial state of
get_initial_state_molecular.py, computed on a coarse uniform radial grid and
interpolated onto the simulation's grid.

The state is the eigenstate of the rotating-frame Hamiltonian

    H_rot(R) = -nabla^2 / (2 mu) - mu M1 / |x - x1| - mu M2 / |x - x2| - Omega(R) L_z

(COM frame, binary on the x axis, the same conventions as get_initial_state_molecular.py:
x1 = +M2 R / M, x2 = -M1 R / M, Omega < 0 for counter-rotating orbits) that the
atom (n, l, m) of the primary turns into when the binary is brought adiabatically
from R_asym down to R0. Solving it on the simulation's grid (N ~ 5000, l_max = 16:
1.4 million unknowns with dense angular coupling) does not finish; here:

  * the radial grid is uniform and coarse (--dr, default 2 M1, out to --L-coarse),
    which resolves the primary's 2p (Bohr radius 1/(mu^2 M1) = 25 for mu = 0.2) and
    the secondary's own levels (Bohr radius 1/(mu^2 M2));
  * the unknowns are ordered radius-major, so H is block tridiagonal with dense
    nm x nm blocks and scalar off-diagonal blocks; the shift-invert solve is a
    block Thomas factorisation (nr dense inverses of nm x nm, a few seconds for
    l_max = 16) instead of a sparse LU with catastrophic fill-in;
  * the Gaunt coefficients come from an exact (integer-factorial) Racah formula
    with a cache and the selection rules applied first, instead of sympy's wigner_3j;
  * --lmax-coarse can lower the number of modes (default: the simulation's l_max);
  * the final U_lm(r) are interpolated (cubic spline) onto the simulation's radial
    nodes, modes above the coarse l_max are zero, and the state is normalised like
    get_initial_state_COM_fast.py (simulation.initial_norm, default 1; the solver
    multiplies by sqrt(M_c / mu) itself).

Use it with ramp_periods = 0 (the state is already the comoving, dressed state).

    python get_initial_state_molecular_fast.py --config config.toml --output initial.bin
    python get_initial_state_molecular_fast.py --config config.toml --output initial.bin \\
        --dr 1.5 --lmax-coarse 12 --R-asym 700 --steps 40

Diagnostics go to <output>.continuation.csv: R, Omega, E_rot, step overlap,
residual, spectral gap, the probability within 4 secondary Bohr radii of the
secondary and the overlap with the bare atom at that R.
"""

import argparse
import csv
import math
import struct
import sys
import time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as sla
from scipy.interpolate import CubicSpline
from scipy.special import eval_genlaguerre, gammaln, roots_legendre, sph_harm_y

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radial_grid import radial_grid, node_weights, write_modesbin_header  # noqa: E402


# ----------------------------------------------------------------------------
# Wigner 3j / Gaunt coefficients: exact Racah formula, cached
# ----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _fact(n):
    return math.factorial(n)


@lru_cache(maxsize=None)
def wigner3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol for integer arguments (exact rational arithmetic, then float)."""
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    if m1 == m2 == m3 == 0 and (j1 + j2 + j3) % 2:
        return 0.0
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    s = Fraction(0)
    for t in range(t_min, t_max + 1):
        den = (_fact(t) * _fact(j3 - j2 + t + m1) * _fact(j3 - j1 + t - m2)
               * _fact(j1 + j2 - j3 - t) * _fact(j1 - t - m1) * _fact(j2 - t + m2))
        s += Fraction((-1) ** t, den)
    tri = Fraction(_fact(j1 + j2 - j3) * _fact(j1 - j2 + j3) * _fact(-j1 + j2 + j3), _fact(j1 + j2 + j3 + 1))
    pre = (tri * _fact(j1 + m1) * _fact(j1 - m1) * _fact(j2 + m2) * _fact(j2 - m2)
           * _fact(j3 + m3) * _fact(j3 - m3))
    sign = -1 if (j1 - j2 - m3) % 2 else 1
    # sqrt of an exact rational, then times the exact sum: float at the end only
    return sign * math.sqrt(pre.numerator / pre.denominator) * float(s)


def gaunt_star(l, m, L, M, lp, mp):
    """int dOmega Y_lm^* Y_LM Y_l'm' (the convention of get_initial_state_molecular.py)."""
    if -m + M + mp != 0 or abs(M) > L or (l + L + lp) % 2 or lp < abs(l - L) or lp > l + L:
        return 0.0
    a = wigner3j(l, L, lp, 0, 0, 0)
    if a == 0.0:
        return 0.0
    b = wigner3j(l, L, lp, -m, M, mp)
    return (-1.0) ** m * math.sqrt((2 * l + 1) * (2 * L + 1) * (2 * lp + 1) / (4 * math.pi)) * a * b


def angular_matrices(modes, Lmax):
    """C[L][i, j] = conj(Y_LM(pi/2, 0)) gaunt*(l m, L M, l' m'), M = m - m' (source on +x).
    The source on -x (phi = pi) is (-1)^M times this. All real."""
    nm = len(modes)
    C = np.zeros((Lmax + 1, nm, nm))
    S = np.zeros((nm, nm))  # (-1)^(m - m')
    ms = np.array([m for _, m in modes])
    S[:] = (-1.0) ** np.abs(ms[:, None] - ms[None, :])
    for i, (l, m) in enumerate(modes):
        for j, (lp, mp) in enumerate(modes):
            M = m - mp
            for L in range(max(abs(l - lp), abs(M)), min(l + lp, Lmax) + 1):
                if (l + lp + L) % 2 or (L + M) % 2:  # Y_LM(pi/2, 0) = 0 for odd L + M
                    continue
                g = gaunt_star(l, m, L, M, lp, mp)
                if g:
                    C[L, i, j] = float(np.real(sph_harm_y(L, M, math.pi / 2, 0.0))) * g
    C = 0.5 * (C + C.transpose(0, 2, 1))
    return C, S


# ----------------------------------------------------------------------------
# Block-tridiagonal Hamiltonian on a uniform grid
# ----------------------------------------------------------------------------

class BlockHamiltonian:
    """H_rot on r_i = i h (i = 1..nr), Dirichlet at 0 and (nr+1) h, radius-major ordering:
    x[i, k] = U_k(r_i). Diagonal blocks A_i (nm x nm, dense), off-diagonal t * identity."""

    def __init__(self, p, modes, h, nr):
        self.p, self.modes, self.h, self.nr = p, modes, h, nr
        self.nm = len(modes)
        self.r = h * np.arange(1, nr + 1)
        mu = p["mu"]
        self.t = -1.0 / (2.0 * mu * h * h)
        ls = np.array([l for l, _ in modes], float)
        self.ms = np.array([m for _, m in modes], float)
        self.diag0 = (1.0 / (mu * h * h)) + ls[None, :] * (ls[None, :] + 1) / (2 * mu * self.r[:, None] ** 2)
        self.Lmax = 2 * max(l for l, _ in modes)
        t0 = time.time()
        self.C, self.S = angular_matrices(modes, self.Lmax)
        print(f"  angular matrices for L = 0..{self.Lmax}: {time.time() - t0:.1f} s")
        self.A = None

    def fL(self, a, L):
        rmin = np.minimum(self.r, abs(a))
        rmax = np.maximum(self.r, abs(a))
        return rmin**L / rmax ** (L + 1)

    def build(self, R):
        p = self.p
        Mt = p["M1"] + p["M2"]
        x1, x2 = p["M2"] / Mt * R, -p["M1"] / Mt * R
        Om = (-1.0 if p["counter"] else 1.0) * math.sqrt(Mt / R**3)
        Ls = np.arange(self.Lmax + 1)
        fac = 4 * np.pi / (2 * Ls + 1)
        F1 = np.stack([-p["mu"] * p["M1"] * fac[L] * self.fL(x1, L) for L in Ls], axis=1)  # nr x nL
        F2 = np.stack([-p["mu"] * p["M2"] * fac[L] * self.fL(x2, L) for L in Ls], axis=1)
        nm = self.nm
        Cf = self.C.reshape(len(Ls), nm * nm)
        A = (F1 @ Cf).reshape(self.nr, nm, nm) + (F2 @ Cf).reshape(self.nr, nm, nm) * self.S[None]
        idx = np.arange(nm)
        A[:, idx, idx] += self.diag0 - Om * self.ms[None, :]
        self.A, self.Omega, self.R = A, Om, R
        return Om

    def matvec(self, x):
        X = x.reshape(self.nr, self.nm)
        Y = np.einsum("ijk,ik->ij", self.A, X)
        Y[1:] += self.t * X[:-1]
        Y[:-1] += self.t * X[1:]
        return Y.reshape(-1)

    def factor(self, sigma):
        """Block Thomas factorisation of H - sigma: Sinv[i] = S_i^{-1}."""
        nm, t = self.nm, self.t
        I = np.eye(nm)
        Sinv = np.empty_like(self.A)
        prev = None
        for i in range(self.nr):
            Si = self.A[i] - sigma * I
            if prev is not None:
                Si = Si - (t * t) * prev
            Sinv[i] = la.inv(Si, overwrite_a=True, check_finite=False)
            prev = Sinv[i]
        self.Sinv = Sinv

    def solve(self, b):
        B = b.reshape(self.nr, self.nm)
        g = np.empty_like(B)
        t = self.t
        g[0] = self.Sinv[0] @ B[0]
        for i in range(1, self.nr):
            g[i] = self.Sinv[i] @ (B[i] - t * g[i - 1])
        x = np.empty_like(B)
        x[-1] = g[-1]
        for i in range(self.nr - 2, -1, -1):
            x[i] = g[i] - t * (self.Sinv[i] @ x[i + 1])
        return x.reshape(-1)

    def eig_near(self, sigma, k, v0=None, tol=1e-10):
        n = self.nr * self.nm
        self.factor(sigma)
        Aop = sla.LinearOperator((n, n), matvec=self.matvec, dtype=float)
        OPinv = sla.LinearOperator((n, n), matvec=self.solve, dtype=float)
        vals, vecs = sla.eigsh(Aop, k=k, sigma=sigma, OPinv=OPinv, which="LM", tol=tol, v0=v0, maxiter=5000)
        o = np.argsort(vals)
        return vals[o], vecs[:, o]


# ----------------------------------------------------------------------------
# The primary's atom, projected onto the modes about the COM
# ----------------------------------------------------------------------------

def hydrogenic_R(r, n, l, mu, M):
    a = 1.0 / (mu * mu * M)
    x = 2 * r / (n * a)
    lognorm = 0.5 * (3 * np.log(2 / (n * a)) + gammaln(n - l) - np.log(2 * n) - gammaln(n + l + 1))
    return np.exp(lognorm - x / 2) * x**l * eval_genlaguerre(n - l - 1, 2 * l + 1, x)


def atom_on_modes(r, modes, n, l, m, mu, M, center_x, ntheta=None, nphi=None):
    """U_lm(r) (radius-major: nr x nm) of the hydrogenic (n l m) about a hole at (center_x, 0, 0)."""
    lmax = max(ll for ll, _ in modes)
    ntheta = ntheta or 2 * lmax + 24
    nphi = nphi or 4 * lmax + 48
    xg, wg = roots_legendre(ntheta)
    th = np.arccos(xg)
    ph = 2 * np.pi * np.arange(nphi) / nphi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    ux, uy, uz = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)
    Y = np.stack([sph_harm_y(ll, mm, TH, PH) for ll, mm in modes])  # nm x nt x np
    W = (wg[:, None] * (2 * np.pi / nphi)) * np.ones_like(PH)
    U = np.zeros((len(r), len(modes)), complex)
    for i, ri in enumerate(r):
        dx, dy, dz = ri * ux - center_x, ri * uy, ri * uz
        rho = np.sqrt(dx * dx + dy * dy + dz * dz)
        tha = np.arccos(np.clip(dz / np.maximum(rho, 1e-300), -1, 1))
        pha = np.arctan2(dy, dx)
        psi = hydrogenic_R(rho, n, l, mu, M) * sph_harm_y(l, m, tha, pha)
        U[i] = ri * np.einsum("kab,ab->k", np.conj(Y), psi * W)
    return U


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def load(path):
    with open(path, "rb") as f:
        c = tomllib.load(f)
    b, a, s = c["binary"], c["atom"], c["simulation"]
    p = dict(M1=float(b.get("M1", 1.0)), q=float(b["q"]), R0=float(b["R"]), counter=bool(b.get("counter", False)),
             mu=float(a["mu"]), n=int(a["n"]), l=int(a["l"]), m=int(a["m"]), lmax=int(s["l_max"]),
             frame=str(b.get("frame", "com")), initial_norm=float(s.get("initial_norm", 1.0)))
    p["M2"] = p["q"] * p["M1"]
    mi = c.get("molecular_init", {})
    return c, p, mi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", default="initial.bin")
    ap.add_argument("--dr", type=float, default=None, help="coarse radial spacing (default 2.0, or molecular_init.dr)")
    ap.add_argument("--L-coarse", type=float, default=None, help="coarse box (default R_asym + 20 primary Bohr radii)")
    ap.add_argument("--lmax-coarse", type=int, default=None, help="modes l <= this in the solve (default: simulation l_max)")
    ap.add_argument("--R-asym", type=float, default=None, help="start of the continuation (default max(1.8 R0, R0 + 300))")
    ap.add_argument("--steps", type=int, default=None, help="continuation steps, geometric in R (default 30)")
    ap.add_argument("--nev", type=int, default=12, help="eigenpairs per solve")
    ap.add_argument("--min-overlap", type=float, default=0.9, help="step overlap below which a step is halved")
    args = ap.parse_args()

    c, p, mi = load(args.config)
    if p["frame"] != "com":
        print("warning: the state is built in the COM frame; binary.frame is", p["frame"])
    dr = args.dr or float(mi.get("dr", 2.0))
    lc = min(args.lmax_coarse if args.lmax_coarse is not None else int(mi.get("lmax_coarse", p["lmax"])), p["lmax"])
    R0 = p["R0"]
    Rasym = args.R_asym or float(mi.get("R_asym", max(1.8 * R0, R0 + 300.0)))
    steps = args.steps or int(mi.get("continuation_steps", 30))
    a1 = 1.0 / (p["mu"] ** 2 * p["M1"])
    a2 = 1.0 / (p["mu"] ** 2 * p["M2"])
    Lc = args.L_coarse or float(mi.get("L_coarse", Rasym + 20 * a1 + 6 * a2))
    nr = int(round(Lc / dr)) - 1
    modes = [(l, m) for l in range(lc + 1) for m in range(-l, l + 1)]
    print(f"coarse grid: dr = {dr}, L = {Lc:.0f}, {nr} radii; {len(modes)} modes (l <= {lc}); "
          f"{nr * len(modes)} unknowns; R: {Rasym:g} -> {R0:g} in {steps} steps")

    t0 = time.time()
    H = BlockHamiltonian(p, modes, dr, nr)
    r = H.r
    mem = nr * len(modes) ** 2 * 8 * 2 / 1e9
    print(f"  block storage ~{mem:.2f} GB")

    def atom_at(R):
        x1 = p["M2"] / (p["M1"] + p["M2"]) * R
        U = atom_on_modes(r, modes, p["n"], p["l"], p["m"], p["mu"], p["M1"], x1)
        return U

    def secondary_capture(v, R):
        x2 = -p["M1"] / (p["M1"] + p["M2"]) * R
        # probability in a ball of radius rb = min(2 a2, R/3) about the secondary (|psi|^2 quadrature;
        # the eigenvectors have sum |U|^2 = 1, i.e. int |U|^2 dr = dr)
        rb = min(2 * a2, R / 3)
        U = v.reshape(nr, len(modes))
        lmax = lc
        xg, wg = roots_legendre(2 * lmax + 16)
        th = np.arccos(xg)
        nph = 4 * lmax + 32
        ph = 2 * np.pi * np.arange(nph) / nph
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        Y = np.stack([sph_harm_y(ll, mm, TH, PH) for ll, mm in modes])
        W = wg[:, None] * (2 * np.pi / nph)
        inside = 0.0
        sel = np.where(np.abs(r - abs(x2)) < rb)[0]
        for i in sel:
            psi = np.einsum("k,kab->ab", U[i], Y) / r[i]
            d2 = (r[i] * np.sin(TH) * np.cos(PH) - x2) ** 2 + (r[i] * np.sin(TH) * np.sin(PH)) ** 2 + (r[i] * np.cos(TH)) ** 2
            inside += np.sum(np.abs(psi) ** 2 * (d2 < rb * rb) * W) * r[i] ** 2
        return float(inside)

    # H is real symmetric in this basis (sources on the x axis); the displaced atom is real too.
    hist = []
    En = None
    Rs = list(np.geomspace(Rasym, R0, steps))
    ref = atom_at(Rasym).reshape(-1)
    ref /= np.linalg.norm(ref)
    v = None
    Rprev = None
    i = 0
    while i < len(Rs):
        R = float(Rs[i])
        Om = H.build(R)
        if En is None:
            # first solve: centre the window on the atom's Rayleigh quotient
            HrefR = H.matvec(ref.real.copy()) + 1j * H.matvec(ref.imag.copy())
            sigma = float(np.real(np.vdot(ref, HrefR)))
        elif len(hist) >= 2:  # linear prediction of the branch's energy
            Ra, Ea, Rb_, Eb = hist[-2]["R"], hist[-2]["E_rot"], hist[-1]["R"], hist[-1]["E_rot"]
            sigma = Eb + (Eb - Ea) / (Rb_ - Ra) * (R - Rb_)
        else:
            sigma = En
        t1 = time.time()
        vals, vecs = H.eig_near(sigma, args.nev, v0=None)
        # complex reference vs real eigenvectors: overlap with the span of degenerate pairs
        ov_each = np.abs(vecs.T @ ref) ** 2
        j = int(np.argmax(ov_each))
        # if the selected level is (near-)degenerate, keep the complex combination in the
        # degenerate subspace closest to the reference
        deg = np.where(np.abs(vals - vals[j]) < 1e-9 * max(1.0, abs(vals[j])) + 1e-12)[0]
        sub = vecs[:, deg]
        coef = sub.T @ ref
        state = sub @ coef
        ov = float(np.linalg.norm(coef) ** 2)
        state = state / np.linalg.norm(state)
        if Rprev is not None and ov < args.min_overlap and len(Rs) < 8 * steps:
            Rs.insert(i, math.sqrt(Rprev * R))  # halve the step (geometrically) and retry
            print(f"  R = {R:8.2f}: step overlap {ov:.4f} < {args.min_overlap}; inserting R = {Rs[i]:.2f}")
            continue
        E = float(vals[j])
        g = np.abs(vals - E)
        g[deg] = np.inf
        gap = float(np.min(g)) if np.isfinite(g).any() else float("nan")
        Hs = H.matvec(state.real.copy()) + 1j * H.matvec(state.imag.copy())
        res = float(np.linalg.norm(Hs - E * state) / np.linalg.norm(Hs))
        last = i == len(Rs) - 1
        if Rprev is None or last:  # the bare-atom overlap only at the ends (the projection costs seconds)
            atom = atom_at(R).reshape(-1)
            atom /= np.linalg.norm(atom)
            a_ov = float(abs(np.vdot(atom, state)) ** 2)
        else:
            a_ov = float("nan")
        cap2 = secondary_capture(state, R)
        hist.append(dict(R=R, Omega=Om, E_rot=E, step_overlap=ov, residual=res, gap=gap,
                         P_near_secondary=cap2, atom_overlap=a_ov, degeneracy=len(deg)))
        print(f"  R = {R:8.2f}  E = {E:+.8e}  overlap {ov:.6f}  residual {res:.1e}  gap {gap:.2e}  "
              f"P(sec) {cap2:.2e}  <atom> {a_ov:.5f}  [{time.time() - t1:.1f} s]")
        ref, En, Rprev = state, E, R
        i += 1

    # Interpolate onto the simulation's grid.
    U = ref.reshape(nr, len(modes))
    r_sim = radial_grid(c)
    rr = np.concatenate(([0.0], r, [(nr + 1) * dr]))
    U_full = {}
    for k, (l, m) in enumerate(modes):
        col = np.concatenate(([0.0], U[:, k], [0.0]))
        if np.max(np.abs(col)) < 1e-14:
            continue
        sre = CubicSpline(rr, col.real)(np.clip(r_sim, 0, rr[-1]))
        sim = CubicSpline(rr, col.imag)(np.clip(r_sim, 0, rr[-1]))
        u = sre + 1j * sim
        u[r_sim > rr[-1]] = 0.0
        U_full[(l, m)] = u
    w = node_weights(r_sim)
    norm = sum(float(np.sum(w * np.abs(u) ** 2)) for u in U_full.values())
    fac = math.sqrt(p["initial_norm"] / norm)
    all_modes = [(l, m) for l in range(p["lmax"] + 1) for m in range(-l, l + 1)]
    with open(args.output, "wb") as f:
        write_modesbin_header(f, r_sim, len(all_modes))
        zero = np.zeros_like(r_sim)
        for (l, m) in all_modes:
            u = U_full.get((l, m))
            u = zero.astype(complex) if u is None else u * fac
            f.write(struct.pack("<ii", l, m))
            f.write(np.asarray(u.real, "<f8").tobytes())
            f.write(np.asarray(u.imag, "<f8").tobytes())
    csv_path = str(args.output) + ".continuation.csv"
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(hist[0]))
        wr.writeheader()
        wr.writerows(hist)
    print(f"saved {len(all_modes)} modes x {len(r_sim)} radial points to {args.output} "
          f"(norm {p['initial_norm']}); diagnostics in {csv_path}; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
