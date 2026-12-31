"""Add initial multi-weight moments (mw0) to the leading-log QCD dataset.
mw0[b, i, :] = [r_k, g^(k)_2/10, g^(k)_4/10, g^(k)_6/10] for k = (2, 3, 4, 5), computed exactly
from each trajectory's initial state (T0, xi0) on the solver's grid."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from lnnqgp.llqcd import LLQCD
from lnnqgp.multiweight import moments_from_f
from lnnqgp.data_llqcd import XI_COLL, make_solver

path = sys.argv[1] if len(sys.argv) > 1 else "results/dataset_llqcd.npz"
z = dict(np.load(path))
L = make_solver()
for split in sorted({k.split("/")[0] for k in z}):
    T0, xi0 = z[f"{split}/T0"], z[f"{split}/xi0"]
    mw = []
    for t, x in zip(T0, xi0):
        f0, lnS0 = L.initial(float(t), float(x))
        mw.append(moments_from_f(L, f0, np.exp(lnS0)))
    mw = np.array(mw)
    err = np.max(np.abs(mw[:, 1, 1] - z[f"{split}/chi"][:, 0]))
    z[f"{split}/mw0"] = mw
    print(f"{split}: mw0 {mw.shape}, |chi0 check| = {err:.1e}, r_2 range [{mw[:,0,0].min():.3f},{mw[:,0,0].max():.3f}], r_5 range [{mw[:,3,0].min():.3f},{mw[:,3,0].max():.3f}]")
np.savez_compressed(path, **z)
