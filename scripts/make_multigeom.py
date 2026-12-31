"""Diagnostic dataset: Bjorken + 48 random uniaxial flows for training, 16 random flows added to
validation, 32 held-out random flows and all Gubser trajectories for testing (Gubser never seen)."""
import numpy as np
z = dict(np.load("results/dataset_llqcd.npz"))
common = [k.split("/")[1] for k in z if k.startswith("test_synthetic/") and k != "test_synthetic/s"]
out = {}
for name, src, n0, n1 in (("train", "train", 0, 48), ("val", "val", 48, 64)):
    for kk in common:
        out[f"{name}/{kk}"] = np.concatenate([z[f"{src}/{kk}"], z[f"test_synthetic/{kk}"][n0:n1]])
    out[f"{name}/s"] = z["train/s"]
for kk in common:
    out[f"test_synthetic/{kk}"] = z[f"test_synthetic/{kk}"][64:]
out["test_synthetic/s"] = z["test_synthetic/s"]
for k in z:
    if k.startswith(("test_bjorken/", "test_gubser/")):
        out[k] = z[k]
np.savez_compressed("results/dataset_llqcd_multigeom.npz", **out)
print({k: out[k].shape for k in out if k.endswith("/chi")})
