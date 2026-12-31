"""Physics validation of the ground-truth solvers."""
import numpy as np
import pytest

from lnnqgp.exact_rta import solve_exact
from lnnqgp.flows import bjorken, gubser, synthetic
from lnnqgp.kinetic import Hierarchy

H32 = Hierarchy(32)


def test_conservation_coefficient():
    # (M g)_0 = -g_2/5  <=>  d eps/dt = -(4/3) theta eps - (3/2) sigma phi_s
    assert H32.M[0, 1] == pytest.approx(-0.2, abs=1e-12)
    assert np.allclose(H32.M[0, 2:], 0, atol=1e-12)


def test_lowest_truncation_is_dnmr():
    # one-moment truncation reproduces DNMR second-order hydro coefficients
    assert H32.M[1, 0] / 10 == pytest.approx(-0.4, abs=1e-12)     # eta/(s) -> beta_pi = 4P/5
    assert H32.M[1, 1] == pytest.approx(-5 / 7, abs=1e-12)       # tau_pipi/tau_pi = 10/7


def test_rs_initial_isotropic():
    g = H32.rs_initial(0.0)
    assert g[0] == pytest.approx(1)
    assert np.allclose(g[1:], 0, atol=1e-12)


@pytest.mark.parametrize("xi0", [-0.6, 0.0, 3.0, 20.0])
def test_rs_initial_chi_matches_quadrature(xi0):
    # chi = (3/4)(<u^2>_F - 1/3) with F ~ (1 + xi u^2)^-2
    u = np.linspace(-1, 1, 200001)
    F = (1 + xi0 * u**2) ** -2
    chi = 0.75 * (np.trapezoid(u**2 * F, u) / np.trapezoid(F, u) - 1 / 3)
    assert H32.rs_initial(xi0)[1] / 10 == pytest.approx(chi, abs=1e-6)


@pytest.mark.parametrize("geom,flow,T0,xi0,eta", [
    ("bjorken", bjorken(1.0, 100.0), 1.0, 10.0, 0.2),
    ("bjorken", bjorken(1.0, 100.0), 0.3, -0.5, 0.6),
    ("gubser", gubser(-2.5, 2.5), 1.2, 0.0, 0.2),
    ("gubser", gubser(-2.5, 2.5), 2.0, 5.0, 0.1),
])
def test_hierarchy_matches_exact_integral_solution(geom, flow, T0, xi0, eta):
    ex = solve_exact(geom, eta, T0, xi0, flow.s0, flow.s1, n=2000)
    hs = H32.solve(flow, eta, T0, xi0, ex["s"])
    assert np.max(np.abs(ex["chi"] - hs["chi"])) < 2e-4
    assert np.max(np.abs(np.log(ex["eps"]) - hs["lneps"])) < 1e-2


def test_exact_solution_conserves_energy_momentum():
    flow = gubser(-2.0, 2.0)
    ex = solve_exact("gubser", 0.2, 1.0, 2.0, flow.s0, flow.s1, n=3000)
    a, ath, asg = flow.rates_s(ex["s"])
    lhs = np.gradient(ex["eps"], ex["s"])
    rhs = -(4 / 3) * ath * ex["eps"] - 1.5 * asg * (ex["Ps"] - ex["eps"] / 3)
    assert np.max(np.abs(lhs - rhs)[5:-5]) / np.max(np.abs(rhs)) < 2e-3


def test_truncation_converged():
    flow = gubser(-2.0, 2.0)
    s = np.linspace(flow.s0, flow.s1, 101)
    a = Hierarchy(24).solve(flow, 0.2, 0.5, 20.0, s)
    b = Hierarchy(48).solve(flow, 0.2, 0.5, 20.0, s)
    assert np.max(np.abs(a["chi"] - b["chi"])) < 1e-4


def test_ideal_and_free_streaming_limits():
    # tiny eta/s -> ideal Bjorken eps ~ tau^-4/3 ; huge eta/s -> free streaming eps ~ 1/tau
    flow = bjorken(1.0, 50.0)
    s = np.linspace(flow.s0, flow.s1, 50)
    ideal = H32.solve(flow, 1e-4, 1.0, 0.0, s)
    slope = np.polyfit(s[25:], ideal["lneps"][25:], 1)[0]
    assert slope == pytest.approx(-4 / 3, abs=2e-3)
    fs = Hierarchy(64).solve(flow, 1e4, 1.0, 0.0, s)
    slope = np.polyfit(s[25:], fs["lneps"][25:], 1)[0]
    assert slope == pytest.approx(-1.0, abs=2e-2)


def test_gubser_ideal_limit():
    # ideal Gubser: T ~ cosh(rho)^(-2/3)
    flow = gubser(-2.0, 2.0)
    s = np.linspace(flow.s0, flow.s1, 41)
    sol = H32.solve(flow, 1e-4, 1.0, 0.0, s)
    pred = 1.0 * (np.cosh(s) / np.cosh(s[0])) ** (-2 / 3)
    assert np.max(np.abs(sol["T"] / pred - 1)) < 1e-3


def test_late_time_bjorken_approaches_navier_stokes():
    # at large w = tau/tau_R: chi -> -(2/5) tau_R sigma = -(4/15)/w
    flow = bjorken(1.0, 400.0)
    s = np.linspace(flow.s0, flow.s1, 200)
    sol = H32.solve(flow, 0.2, 3.0, 0.0, s)
    w = np.exp(s[-1]) / sol["tauR"][-1]
    ns = -(4 / 15) / w
    assert sol["chi"][-1] == pytest.approx(ns, rel=0.1)


def test_synthetic_flow_conserves_shape_normalisation():
    rng = np.random.default_rng(1)
    flow = synthetic(rng, s1=3.0)
    s = np.linspace(0, 3, 31)
    sol = H32.solve(flow, 0.2, 1.0, 1.0, s)
    assert np.allclose(sol["g"][0], 1.0)
    assert np.all(sol["chi"] > -0.25) and np.all(sol["chi"] < 0.5)
