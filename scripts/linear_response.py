"""Linear response of leading-log QCD kinetic theory in a static plasma, computed directly from the
solver (no learning), for comparison with the trained networks.

A shear impulse sigma(t) = delta(t) creates the perturbation delta f = s(p,u) = -P_2(u) p f(1+f)/T
(the source term of free streaming); its relaxation under the collision operator alone gives the
shear response kernel G(t) = chi(t)/eps. Then
    eta/s   = -(T/2) int G dt                (Navier--Stokes limit chi = -2 (eta/s) sigma / T)
    tau_pi  = int t G dt / int G dt          (second-order relaxation time, Kubo-type definition)
The same construction with P_4 gives the relaxation of the first non-hydrodynamic moment.
Perturbations with l >= 1 leave I_a, I_b unchanged at linear order, so the l=2 channel is exactly the
leading-log Fokker--Planck operator."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from numpy.polynomial import legendre as L
from lnnqgp.flows import Flow
from lnnqgp.llqcd import LLQCD
from lnnqgp.data_llqcd import XI_COLL, ETA_S_LL, make_solver

STATIC = lambda t1: Flow("static", 0.0, t1, a=lambda s: np.ones_like(np.asarray(s, float)),
                         theta=lambda s: np.zeros_like(np.asarray(s, float)),
                         sigma=lambda s: np.zeros_like(np.asarray(s, float)))


def response(ell, nq=40, nu=16, qmax=30.0, eps=1e-4, t1=60.0, nt=1501):
    Lq = make_solver(nq=nq, nu=nu, qmax=qmax)
    fbe = np.ones(Lq.nu)[None, :] / np.expm1(Lq.q)[:, None]
    Pl = L.legval(Lq.u, np.eye(ell + 1)[ell])
    df = -Pl[None, :] * (Lq.q[:, None] * fbe * (1 + fbe))          # T = 1
    t = np.linspace(0, t1, nt)
    sol = Lq.solve(STATIC(t1), None, None, t, rtol=1e-9, atol=1e-14, f0=fbe + eps * df, lnS0=0.0)
    T = np.exp(sol["lneps"][0] / 4)
    if ell == 2:
        G = sol["chi"] / eps
    else:
        G = sol["g"][ell // 2] / 10 / eps                            # energy-weighted g_ell / 10
    return t, G, T


def moments(t, G):
    I0 = np.trapezoid(G, t); I1 = np.trapezoid(t * G, t)
    return I0, I1 / I0


if __name__ == "__main__":
    out = {}
    for (nq, nu, qmax) in [(40, 16, 30.0), (56, 24, 40.0)]:
        t, G2, T = response(2, nq, nu, qmax)
        I0, tau_pi = moments(t, G2)
        eta_s = -(T / 2) * I0
        t4, G4, _ = response(4, nq, nu, qmax)
        _, tau4 = moments(t4, G4)
        tauR = 5 * eta_s / T
        r = dict(grid=[nq, nu, qmax], T=T, eta_s=eta_s, tau_pi=tau_pi, tau_pi_T_over_eta_s=tau_pi * T / eta_s,
                 tau4=tau4, tau4_over_tauR=tau4 / tauR, tau4_over_taupi=tau4 / tau_pi,
                 tail=float(G2[-1] / G2[0]))
        out[f"{nq}x{nu}"] = r
        print(json.dumps(r))
        np.savez(f"results/linear_response_{nq}x{nu}.npz", t=t, G2=G2, G4=G4, T=T)
    json.dump(out, open("results/linear_response.json", "w"), indent=1)
