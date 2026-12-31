"""Multi-weight kinetic theory and network."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import legendre as npleg
from scipy.integrate import solve_ivp

from lnnqgp.flows import gubser
from lnnqgp.kinetic import Hierarchy
from lnnqgp.llqcd import LLQCD
from lnnqgp.models import build, n_params
from lnnqgp.multiweight import be_moment, kin_matrix, moments_from_f, rs_table


def test_energy_weight_is_the_energy_hierarchy():
    assert np.allclose(kin_matrix(3, 10), Hierarchy(10).M, atol=1e-12)


def test_number_weight_has_no_shear_source():
    # (M^(2) g)_0 = 0 for any g  <=>  d ln n/dt = -theta exactly (particle-number conservation)
    assert np.allclose(kin_matrix(2, 8)[0], 0, atol=1e-12)


@pytest.mark.parametrize("k", [2, 4, 5])
def test_coefficients_general_weight(k):
    M = kin_matrix(k, 4)
    assert M[0, 1] == pytest.approx(-(k - 2) / 5, abs=1e-12)
    assert M[1, 0] / 10 == pytest.approx(-(k + 1) / 10, abs=1e-12)


@pytest.mark.parametrize("k", [2, 5])
def test_free_streaming_matches_collisionless_solver(k):
    L = LLQCD(nq=48, nu=24, xi=0.0)
    fl = gubser(-1.0, 1.0)
    s = np.linspace(-1, 1, 21)
    f0, lnS0 = L.initial(1.0, 5.0)
    sol = solve_ivp(L.rhs, (s[0], s[-1]), np.r_[lnS0, f0.ravel()], t_eval=s, args=(fl,),
                    rtol=1e-9, atol=1e-12, method="DOP853")
    nm = 12
    M = kin_matrix(k, nm)

    def proj(f, S):
        Fu = (L.q ** (k - 2) * L.V) @ f * S ** (k + 1)
        g = np.array([(2 * l + 1) / 2 * np.sum(L.wu * npleg.legval(L.u, np.eye(l + 1)[l]) * Fu)
                      for l in range(0, 2 * nm, 2)])
        return g / g[0]

    g0 = proj(f0, np.exp(lnS0))

    def rhs(t, g):
        _, _, asg = fl.rates_s(t)
        Mg = M @ g
        d = asg * (Mg - Mg[0] * g)
        d[0] = 0
        return d

    ref = solve_ivp(rhs, (s[0], s[-1]), g0, t_eval=s, rtol=1e-10, atol=1e-12)
    g2 = [proj(sol.y[1:, j].reshape(L.nq, L.nu), np.exp(sol.y[0, j]))[1] for j in range(len(s))]
    assert np.max(np.abs(np.array(g2) - ref.y[1])) < 5e-3


def test_moments_of_bose_einstein_are_equilibrium():
    L = LLQCD(nq=40, nu=16)
    f = np.ones(L.nu)[None, :] / np.expm1(L.q)[:, None]
    mw = moments_from_f(L, f, 1.0)
    assert np.allclose(mw[:, 1:], 0, atol=1e-10)          # isotropic
    assert np.all(np.abs(mw[:, 0]) < 2e-2)                 # r_k ~ 0 up to grid cut-offs


def test_be_moment_values():
    assert be_moment(3, 1.0) == pytest.approx(np.pi**2 / 30, rel=1e-12)
    assert be_moment(2, 1.0) == pytest.approx(2 * 1.2020569031595942 / (2 * np.pi**2), rel=1e-12)


def test_rs_table_energy_weight_matches_existing():
    from lnnqgp.models import RS_TABLE
    t = rs_table(3)
    x = np.linspace(-0.2, 0.2, 9)
    assert np.allclose(np.interp(x, t[:, 0], t[:, 1]), np.interp(x, RS_TABLE[:, 0], RS_TABLE[:, 1]), atol=5e-4)


def test_rotation_invariant_collision_matrix_structure():
    m = build("KLTC-MWRK:w345:a3")
    p = m.init(jax.random.PRNGKey(0))
    p = {k: (v + 0.37 if k.startswith("K") else v) for k, v in p.items()}
    K = np.asarray(m.kmat(p))
    # neurons: energy (l=2,4,6), then for k=4,5: r_k, l=2,4,6
    ell = np.array([2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6])
    assert np.all(K[ell[:, None] != ell[None, :]] == 0)   # no coupling between different harmonics
    assert n_params(p) == 3 * 9 + 4                        # three 3x3 blocks + one 2x2 block
