"""Uniaxial conformal flows.

Every flow considered here is homogeneous in its comoving frame and has a single
special axis. Its kinematics are fully described by two rates:

    theta(t)   : expansion rate  (trace of the velocity gradient)
    sigma(t)   : shear rate along the special axis; the shear tensor is
                 sigma * diag(-1/2, -1/2, 1)

We integrate in a convenient variable s with t = t(s); a(s) = dt/ds.

Bjorken  : t = tau,  s = ln tau,  theta = 1/tau,          sigma = +2/(3 tau)
Gubser   : t = rho,  s = rho,     theta = 2 tanh(rho),    sigma = -(2/3) tanh(rho)
Synthetic: t = s,    arbitrary smooth theta(s), sigma(s)   (stress test)

For conformal kinetic theory the isotropic part theta only rescales momenta;
the *shape* of the distribution is driven by sigma alone. That is the physics
prior the liquid network exploits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Flow:
    name: str
    s0: float
    s1: float
    a: Callable[[np.ndarray], np.ndarray]       # dt/ds
    theta: Callable[[np.ndarray], np.ndarray]   # expansion rate (per unit t)
    sigma: Callable[[np.ndarray], np.ndarray]   # special-axis shear rate (per unit t)
    meta: dict = field(default_factory=dict)

    def rates_s(self, s):
        """Rates per unit s: (a, a*theta, a*sigma)."""
        s = np.asarray(s, dtype=float)
        a = self.a(s)
        return a, a * self.theta(s), a * self.sigma(s)


def bjorken(tau0: float = 1.0, tau1: float = 300.0) -> Flow:
    return Flow(
        name="bjorken",
        s0=np.log(tau0),
        s1=np.log(tau1),
        a=lambda s: np.exp(s),
        theta=lambda s: np.exp(-s),
        sigma=lambda s: (2.0 / 3.0) * np.exp(-s),
        meta=dict(tau0=tau0, tau1=tau1),
    )


def gubser(rho0: float = -3.0, rho1: float = 3.0) -> Flow:
    return Flow(
        name="gubser",
        s0=rho0,
        s1=rho1,
        a=lambda s: np.ones_like(s),
        theta=lambda s: 2.0 * np.tanh(s),
        sigma=lambda s: -(2.0 / 3.0) * np.tanh(s),
        meta=dict(rho0=rho0, rho1=rho1),
    )


def synthetic(rng: np.random.Generator, s1: float = 6.0, n_modes: int = 4) -> Flow:
    """Random smooth uniaxial flow with sign-changing shear (stress test).

    sigma(s) = sum_k A_k sin(w_k s + p_k) / sqrt(n_modes); theta(s) = th0 + th1 sin(0.7 s) with th0 in [0.1, 1] and
    th1 ~ N(0, 0.3^2), which can become negative (local compression); data sets keep only trajectories whose ground
    truth stays in the physical range -1/4 <= chi <= 1/2 (rejection sampling, see lnnqgp/data.py).
    """
    A = rng.normal(0, 0.6, n_modes)
    w = rng.uniform(0.3, 2.5, n_modes)
    p = rng.uniform(0, 2 * np.pi, n_modes)
    th0 = rng.uniform(0.1, 1.0)
    th1 = rng.normal(0, 0.3)

    def sig(s):
        s = np.asarray(s, dtype=float)
        return sum(A[k] * np.sin(w[k] * s + p[k]) for k in range(n_modes)) / np.sqrt(n_modes)

    def th(s):
        s = np.asarray(s, dtype=float)
        return th0 + th1 * np.sin(0.7 * s)

    return Flow(
        name="synthetic",
        s0=0.0,
        s1=s1,
        a=lambda s: np.ones_like(np.asarray(s, dtype=float)),
        theta=th,
        sigma=sig,
        meta=dict(A=A.tolist(), w=w.tolist(), p=p.tolist(), th0=th0, th1=th1),
    )
