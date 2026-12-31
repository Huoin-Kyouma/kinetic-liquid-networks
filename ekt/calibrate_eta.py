"""Measure eta/s from the late-time Navier-Stokes tail of ingested Bjorken trajectories.

y = -(3/4) chi tau T  ->  eta/s + b/(tau T)   (T from Landau matching, eps = T^4)
Only Bjorken trajectories of the split are used (other geometries in a mixed split are skipped).
usage: python ekt/calibrate_eta.py DATA.npz [split=train] [min_tauT=20]"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lnnqgp.data import load_all

S = load_all(sys.argv[1])
split = sys.argv[2] if len(sys.argv) > 2 else "train"
cut = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
d = S[split]
B = d["chi"].shape[0]
geom = d.get("geom", np.zeros(B))
s0 = d.get("s0", np.zeros(B) + d["s"][0])
s_abs = (s0[:, None] + (d["s"] - d["s"][0])[None, :]) if "s0" in d else np.broadcast_to(d["s"], d["chi"].shape)
bj = geom == 0
if not bj.any():
    sys.exit("no Bjorken trajectories in this split")
tT = np.exp(s_abs[bj]) * np.exp(d["lneps"][bj] / 4)
y = -0.75 * d["chi"][bj] * tT
m = tT > cut
if m.sum() < 10:
    sys.exit(f"not enough late-time points with tau*T > {cut}: run the EKT longer or lower the cut")
c = np.polyfit(1 / tT[m], y[m], 2)
print(f"eta/s = {c[-1]:.4f}   (from {m.sum()} points with tau*T > {cut})")
