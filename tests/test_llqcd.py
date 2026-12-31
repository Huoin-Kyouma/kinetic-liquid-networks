"""Leading-log QCD (Yang-Mills) kinetic theory: conservation laws, fixed points, conformality."""
import numpy as np
import pytest

from lnnqgp.flows import bjorken, gubser
from lnnqgp.llqcd import LLQCD

L = LLQCD(nq=32, nu=12, xi=15.0)


def test_bose_einstein_is_exact_fixed_point():
    for T in (0.7, 1.0, 1.6):
        f = np.ones(L.nu)[None, :] / np.expm1(L.q / T)[:, None]
        C, Ia, Ib = L.collision(f)
        assert Ia / Ib == pytest.approx(T, rel=1e-12)
        scale = np.abs(L.collision(1.2 * f)[0]).max()
        assert np.abs(C).max() < 1e-10 * scale


@pytest.mark.parametrize("xi0", [-0.5, 3.0, 20.0])
def test_collisions_conserve_number_and_energy(xi0):
    r = np.sqrt(1 + xi0 * L.u**2)
    f = 1 / np.expm1(L.q[:, None] * r[None, :])
    C, _, _ = L.collision(f)
    n = L.wu @ (L.V @ f)
    e = L.wu @ ((L.q * L.V) @ f)
    assert abs(L.wu @ (L.V @ C)) / n < 1e-12
    assert abs(L.wu @ ((L.q * L.V) @ C)) / e < 1e-12


def test_collisions_isotropise_and_obey_h_theorem_sign():
    """Collisions reduce |chi| for an anisotropic state."""
    r = np.sqrt(1 + 10 * L.u**2)
    f = 1 / np.expm1(L.q[:, None] * r[None, :])
    C, _, _ = L.collision(f)
    _, Ps, _, _ = L.moments(f)
    eps, _, _, _ = L.moments(f)
    _, dPs, _, _ = L.moments(C)
    deps, _, _, _ = L.moments(C)
    chi = 0.75 * (Ps / eps - 1 / 3)
    dchi = 0.75 * (dPs / eps - Ps * deps / eps**2)
    assert chi < 0 and dchi > 0


@pytest.mark.parametrize("flow", [bjorken(1.0, 20.0), gubser(-1.5, 1.5)])
def test_discrete_energy_momentum_conservation(flow):
    s = np.linspace(flow.s0, flow.s1, 301)
    sol = L.solve(flow, 1.0, 5.0, s)
    a, ath, asg = flow.rates_s(s)
    lhs = np.gradient(sol["lneps"], s)
    assert np.max(np.abs(lhs - (-(4 / 3) * ath - 2 * asg * sol["chi"]))[3:-3]) < 2e-3


def test_conformal_scaling():
    """Fixed coupling: dynamics depend on tau*T only -> (tau0, T0) -> (tau0/k, k T0) gives the same chi(w)."""
    s = np.linspace(0, 2, 41)
    a = L.solve(bjorken(1.0, np.e**2), 1.0, 5.0, s)
    b = L.solve(bjorken(0.5, 0.5 * np.e**2), 2.0, 5.0, s + np.log(0.5))
    assert np.max(np.abs(a["chi"] - b["chi"])) < 2e-4


# ---------------------------------------------------------------- number-changing term (chem > 0)
LC = LLQCD(nq=32, nu=12, xi=15.0, chem=1.0)


def test_chem_term_vanishes_at_mu0_equilibrium():
    for T in (0.7, 1.0, 1.6):
        f = np.ones(LC.nu)[None, :] / np.expm1(LC.q / T)[:, None]
        assert np.abs(LC.chemistry(f)).max() < 1e-12


def test_chem_term_conserves_energy_and_restores_number():
    for z in (0.3, 0.7):                                   # under-occupied (mu < 0): number must grow
        f = np.ones(LC.nu)[None, :] / (np.exp(LC.q)[:, None] / z - 1)
        C = LC.chemistry(f)
        assert abs(LC.wu @ ((LC.q * LC.V) @ C)) / (LC.wu @ ((LC.q * LC.V) @ f)) < 1e-12
        assert LC.wu @ (LC.V @ C) > 0


def test_chem_term_leaves_shear_channel_untouched():
    """An l = 2 perturbation has zero angular average: the number-changing term is exactly zero, so eta/s and
    tau_pi are those of the leading-log Fokker-Planck operator."""
    from numpy.polynomial import legendre as Lg
    fbe = np.ones(LC.nu)[None, :] / np.expm1(LC.q)[:, None]
    P2 = Lg.legval(LC.u, np.eye(3)[2])
    f = fbe - 1e-3 * P2[None, :] * LC.q[:, None] * fbe * (1 + fbe)
    assert np.abs(LC.chemistry(f)).max() < 1e-12
    assert np.allclose(LC.collision(f)[0], LLQCD(nq=32, nu=12, xi=15.0).collision(f)[0])


def test_static_underoccupied_plasma_reaches_chemical_equilibrium():
    from lnnqgp.flows import Flow
    from lnnqgp.multiweight import moments_from_f
    static = Flow("static", 0.0, 12.0, a=lambda s: np.ones_like(np.asarray(s, float)),
                  theta=lambda s: 0 * np.asarray(s, float), sigma=lambda s: 0 * np.asarray(s, float))
    f0 = np.ones(LC.nu)[None, :] / (np.exp(LC.q)[:, None] / 0.4 - 1)
    s = np.linspace(0, 12, 7)
    out = {}
    for name, L_ in (("elastic", L), ("chem", LC)):
        sol = L_.solve(static, None, None, s, f0=f0, lnS0=0.0, mw=True)
        out[name] = sol["mw"][-1][0, 0]                    # r_2 = ln(n / n_BE(T_Landau))
        assert abs(sol["lneps"][-1] - sol["lneps"][0]) < 1e-6
    assert out["elastic"] < -0.2                           # elastic only: number conserved, mu stays < 0
    assert abs(out["chem"]) < 0.02                         # with 1<->2-type processes: mu -> 0
