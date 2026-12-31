"""Leading-log QCD (Yang-Mills) kinetic theory for arbitrary uniaxial conformal flows.

Gluon distribution f(p, u) (u = cosine to the special axis), small-angle elastic
scattering at leading-logarithmic accuracy (Fokker-Planck / Landau form with Bose
enhancement; cf. Mueller 2000, Blaizot-Gelis-Liao-McLerran-Venugopalan 2012):

    C[f] = xi * div_p [ I_a grad_p f + I_b p_hat f (1 + f) ]
    I_a = int d^3p/(2pi)^3 f (1 + f)      (momentum-diffusion strength, ~ qhat)
    I_b = int d^3p/(2pi)^3 2 f / p        (drag; I_a/I_b = effective temperature T*)

xi ~ N_c^2 g^4 log(1/g) / (4 pi) is held fixed (fixed coupling, conformal).
Fixed points are Bose-Einstein distributions; number and energy are conserved exactly
by the discretisation below. Unlike every kernel tested before, isotropisation is
momentum dependent (angular diffusion rate ~ I_a / p^2) and the kernel is nonlinear,
so it couples all energy-weighted angular moments: the moment hierarchy is neither
diagonal nor closed.

Numerics
--------
* comoving momentum q = p / S(t) with dlnS/dt = -theta/3 removes the isotropic redshift;
  the collision term then carries an overall factor S (conformal);
* q: finite volumes on a log grid (exact number conservation, exact discrete energy
  conservation by defining I_a, I_b through the same face quantities);
* u: Gauss-Legendre collocation (spectral angular Laplacian and shear operator);
* time: BDF with a sparse Jacobian pattern.

Number-changing processes (chem > 0)
------------------------------------
Small-angle elastic scattering conserves particle number, so an expanding plasma relaxes to a Bose-Einstein
state with a negative chemical potential, whose shear viscosity (in units of the Landau temperature) is much
larger than at mu = 0. Real QCD restores chemical equilibrium through inelastic 1<->2 processes. We model them
by an energy-conserving, isotropic relaxation of the angle-averaged spectrum towards the mu = 0 Bose-Einstein
distribution at the Landau temperature,

    C_chem[f] = -(f_bar(p) - f_BE(p/T)) / tau_chem,    tau_chem = chem * 5 (eta/s)_ref / T,

with f_bar the angular average and T fixed by exact (discrete) energy matching. C_chem changes the particle
number, conserves energy, has the mu = 0 Bose-Einstein distributions as its only fixed points together with the
elastic term, and vanishes for any perturbation with l >= 1: the shear channel (eta/s, tau_pi) is exactly the
leading-log Fokker-Planck operator at linear order.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre as npleg
from scipy.integrate import solve_ivp
from scipy.sparse import lil_matrix

from .flows import Flow

E_NORM = np.pi**2 / 30.0          # eps of an isotropic Bose gas per dof at T=1


class LLQCD:
    def __init__(self, nq: int = 40, nu: int = 24, qmin: float = 0.2, qmax: float = 30.0, xi: float = 40.0,
                 chem: float = 0.0, eta_ref: float = 0.198):
        self.nq, self.nu, self.xi = nq, nu, xi
        self.chem, self.eta_ref = chem, eta_ref           # tau_chem = chem * 5 eta_ref / T  (chem = 0: elastic only)
        edges = np.exp(np.linspace(np.log(qmin), np.log(qmax), nq + 1))
        self.qe = edges                                  # faces
        self.q = np.sqrt(edges[1:] * edges[:-1])         # centres
        self.V = (edges[1:] ** 3 - edges[:-1] ** 3) / 3.0   # q^2 dq cell volumes
        self.dqf = self.q[1:] - self.q[:-1]              # centre spacing at interior faces
        self.qf = edges[1:-1]                            # interior faces
        u, w = npleg.leggauss(nu)
        self.u, self.wu = u, w                           # sum w = 2
        # Legendre transforms on the nodes
        P = np.array([npleg.legval(u, np.eye(nu)[l]) for l in range(nu)])          # P[l, j]
        dP = np.array([npleg.legval(u, npleg.legder(np.eye(nu)[l])) for l in range(nu)])
        Vinv = np.linalg.inv(P.T)                         # nodal -> modal
        ell = np.arange(nu)
        self.Lang = P.T @ np.diag(-ell * (ell + 1.0)) @ Vinv          # angular Laplacian
        Du = dP.T @ Vinv                                                # d/du
        self.Bu = (u * (1 - u**2))[:, None] * Du                        # u(1-u^2) d/du
        self.cu = 1.5 * u**2 - 0.5                                      # coefficient of q d/dq
        # d/dlnq on the cell centres (2nd-order, non-uniform safe since grid is log-uniform)
        h = np.log(self.q[1] / self.q[0])
        D = np.zeros((nq, nq))
        for i in range(nq):
            if 0 < i < nq - 1:
                D[i, i - 1], D[i, i + 1] = -0.5 / h, 0.5 / h
            elif i == 0:
                D[i, 0], D[i, 1], D[i, 2] = -1.5 / h, 2 / h, -0.5 / h
            else:
                D[i, -1], D[i, -2], D[i, -3] = 1.5 / h, -2 / h, 0.5 / h
        self.Dlnq = D
        self.norm = 1.0 / (2 * np.pi) ** 3 * 2 * np.pi    # d^3q/(2pi)^3 = norm * q^2 dq * du
        self._sparsity = None

    # ------------------------------------------------------------------ moments
    def moments(self, f, S=1.0):
        """eps (normalised so an isotropic BE gas at T has eps = T^4), P_s, number, F(u)."""
        Fu = (self.q * self.V) @ f                      # int q^3 f dq  per node  (V = q^2 dq)
        eps = S**4 * self.norm * (self.wu @ Fu)
        Ps = S**4 * self.norm * (self.wu @ (self.u**2 * Fu))
        n = S**3 * self.norm * (self.wu @ (self.V @ f))
        return eps / E_NORM, Ps / E_NORM, n, Fu

    def legendre_g(self, Fu, lmax=12):
        g = np.array([(2 * l + 1) / 2 * np.sum(self.wu * npleg.legval(self.u, np.eye(l + 1)[l]) * Fu)
                      for l in range(0, lmax + 1, 2)])
        return g / g[0]

    # ------------------------------------------------------------------ collision
    def collision(self, f):
        """xi * div[I_a grad f + I_b phat f(1+f)] in comoving variables (without the factor S).

        Flux written as J = f(1+f) [I_a d_q G + I_b], G = ln(f/(1+f)), which vanishes *exactly*
        for any discrete Bose-Einstein state with T = I_a/I_b. I_a, I_b are defined from the same
        face quantities, so the discrete collision term conserves number and energy exactly."""
        f = np.maximum(f, 1e-300)
        G = np.log(f / (1 + f))
        fface = np.sqrt(f[1:] * f[:-1])                  # geometric mean: accurate for f ~ exp(-q)
        ffface = fface * (1 + fface)
        dG = G[1:] - G[:-1]
        w2 = self.qf[:, None] ** 2 * ffface               # q^2 f(1+f) at faces
        Ia = self.norm * np.sum(self.wu * np.sum(w2 * self.dqf[:, None], 0))
        Ib = -self.norm * np.sum(self.wu * np.sum(w2 * dG, 0))
        flux = w2 * (Ia * dG / self.dqf[:, None] + Ib)                # q^2 J at interior faces
        F = np.zeros((self.nq + 1, self.nu))
        F[1:-1] = flux                                                  # zero flux at grid ends
        radial = (F[1:] - F[:-1]) / self.V[:, None]
        angular = Ia * (f @ self.Lang.T) / self.q[:, None] ** 2
        return self.xi * (radial + angular), Ia, Ib

    def landau_T(self, fbar):
        """Comoving temperature T of the mu = 0 Bose-Einstein spectrum with the same *discrete* energy as fbar(q)."""
        E = self.q * self.V
        target = E @ fbar
        T = (15.0 * target / np.pi**4) ** 0.25
        for _ in range(30):
            x = self.q / T
            fb = 1.0 / np.expm1(x)
            g = E @ fb - target
            dg = E @ (fb * (1 + fb) * x) / T
            step = g / dg
            T = T - step
            if abs(step) < 1e-14 * T:
                break
        return T

    def chemistry(self, f):
        """Isotropic, energy-conserving relaxation towards f_BE(q/T) (without the factor S); zero if chem == 0."""
        if not self.chem:
            return 0.0
        fbar = 0.5 * (f @ self.wu)
        T = self.landau_T(fbar)
        fbe = 1.0 / np.expm1(self.q / T)
        return ((T / (5.0 * self.eta_ref * self.chem)) * (fbe - fbar))[:, None] * np.ones(self.nu)[None, :]

    def free_streaming(self, f, sigma):
        """sigma [ (3/2 u^2 - 1/2) q d_q f + (3/2) u(1-u^2) d_u f ].

        q d_q f is written in *energy-conservation* form (1/q^3) d_q(q^4 f) - 4 f with cell energy
        weights E_i = q_i V_i (the same weights that make the collision term energy-exact), so the
        discrete evolution obeys d eps/dt = -(4/3) theta eps - (3/2) sigma phi_s exactly
        (up to the boundary flux). Angular integrals are exact by Gauss quadrature."""
        E = self.q * self.V
        face = np.sqrt(np.maximum(f[1:], 1e-300) * np.maximum(f[:-1], 1e-300))
        F = np.zeros((self.nq + 1, self.nu))
        F[1:-1] = self.qf[:, None] ** 4 * face
        qdq = (F[1:] - F[:-1]) / E[:, None] - 4 * f
        return sigma * (self.cu[None, :] * qdq + 1.5 * (f @ self.Bu.T))

    # ------------------------------------------------------------------ evolution
    def rhs(self, s, y, flow: Flow):
        lnS = y[0]
        f = y[1:].reshape(self.nq, self.nu)
        a, ath, asg = flow.rates_s(s)
        C, _, _ = self.collision(f)
        df = self.free_streaming(f, asg) + a * np.exp(lnS) * (C + self.chemistry(f))
        return np.concatenate([[-ath / 3.0], df.ravel()])

    def sparsity(self):
        if self._sparsity is None:
            n = self.nq * self.nu
            Sp = lil_matrix((n + 1, n + 1))
            Sp[1:, 0] = 1
            for i in range(self.nq):
                for j in range(self.nu):
                    r = 1 + i * self.nu + j
                    for ii in (i - 2, i - 1, i, i + 1, i + 2):
                        if 0 <= ii < self.nq:
                            Sp[r, 1 + ii * self.nu + j] = 1
                    for jj in range(self.nu):
                        Sp[r, 1 + i * self.nu + jj] = 1
            self._sparsity = Sp.tocsr()
        return self._sparsity

    def initial(self, T0: float, init):
        """init: xi0 (Romatschke-Strickland Bose state) or callable F(u) shape (energy-weighted).
        Rescaled so that eps = T0^4 (normalised)."""
        if callable(init):
            # non-RS: f(q,u) = A(u) / (exp(q) - 1) with angular weight from F(u)
            Au = np.maximum(init(self.u), 1e-6)
            f = Au[None, :] / np.expm1(self.q)[:, None]
        else:
            r = np.sqrt(1 + init * self.u**2)
            f = 1.0 / np.expm1(self.q[:, None] * r[None, :])
        eps, _, _, _ = self.moments(f)
        if callable(init):
            f = f * T0**4 / eps                         # amplitude sets energy (keeps shape)
            return f, 0.0
        # RS-Bose: set momentum scale (keeps occupancy) -> S0 such that eps = T0^4
        lnS0 = 0.25 * np.log(T0**4 / eps)
        return f, lnS0

    def solve(self, flow: Flow, T0: float, init, s_eval, rtol=1e-6, atol=1e-9, dense_jac=True, mw=False,
              f0=None, lnS0=0.0):
        if f0 is None:
            f0, lnS0 = self.initial(T0, init)
        y0 = np.concatenate([[lnS0], f0.ravel()])
        sol = solve_ivp(self.rhs, (flow.s0, flow.s1), y0, t_eval=s_eval, method="BDF", args=(flow,),
                        rtol=rtol, atol=atol, jac_sparsity=None if dense_jac else self.sparsity())
        if not sol.success:
            raise RuntimeError(sol.message)
        out = dict(s=sol.t, lneps=[], chi=[], n=[], g=[])
        if mw:
            from .multiweight import moments_from_f
            out["mw"] = []
        for k in range(sol.y.shape[1]):
            S = np.exp(sol.y[0, k])
            f = sol.y[1:, k].reshape(self.nq, self.nu)
            if mw:
                out["mw"].append(moments_from_f(self, f, S))
            eps, Ps, n, Fu = self.moments(f, S)
            out["lneps"].append(np.log(eps))
            out["chi"].append(0.75 * (Ps / eps - 1 / 3))
            out["n"].append(n)
            out["g"].append(self.legendre_g(Fu))
        out = {k: np.asarray(v) for k, v in out.items()}
        out["g"] = out["g"].T
        out["f_final"] = sol.y[1:, -1].reshape(self.nq, self.nu)
        return out
