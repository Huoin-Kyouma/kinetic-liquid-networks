"""Measure eta/s of leading-log QCD kinetic theory from the late-time Bjorken Navier-Stokes limit.

chi = -(2/5) tau_pi sigma (1 + O(1/w)) with sigma = 2/(3 tau), tau_pi = 5 (eta/s)/T
=> y = -(3/4) chi tau T = eta/s + b/(tau T) + ...   (fit y against x = 1/(tau T)).

usage: python scripts/calibrate_llqcd.py [T0 ...]   (default: several initial temperatures; reports mean and spread)
Uses the production solver (lnnqgp.data_llqcd.make_solver: xi = 15, number-changing term on)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from lnnqgp.data_llqcd import make_solver, XI_COLL
from lnnqgp.flows import bjorken

L = make_solver()
fl = bjorken(1.0, np.exp(6.0))
s = np.linspace(fl.s0, fl.s1, 241)
vals = []
for T0 in ([float(x) for x in sys.argv[1:]] or [5.0, 10.0, 20.0]):
    sol = L.solve(fl, T0, 0.0, s, rtol=1e-8, atol=1e-11)
    tau, T = np.exp(s), np.exp(sol["lneps"] / 4)
    y, x = -0.75 * sol["chi"] * tau * T, 1 / (tau * T)
    m = s > 3.0                                           # late times only (w >> 1)
    c = np.polyfit(x[m], y[m], 2)
    vals.append(c[-1])
    print(f"T0={T0}: eta/s = {c[-1]:.4f}  (xi*eta/s = {XI_COLL*c[-1]:.3f}; w_max={tau[-1]*T[-1]/(5*c[-1]):.0f})", flush=True)
print(f"eta/s = {np.mean(vals):.4f} +- {np.std(vals):.4f}")
