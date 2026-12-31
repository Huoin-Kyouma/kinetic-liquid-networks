"""Model-size selection by Bjorken validation loss (the only selection rule used in the paper).

For an architecture trained with several numbers of neurons n, the reported n is the one with the lowest mean
best validation loss over seeds ('best_val' in the run logs; the validation set of the respective training data).
Test errors are never used to choose n."""
import glob, json, os
import numpy as np


def val_selected(rundir, model, ns=None):
    """Return (n, tag) with the lowest mean best_val among the runs results/<rundir>/<model>_n<n>_s*.json."""
    best = None
    for f in glob.glob(f"{rundir}/{model}_n*_s*.json"):
        tag = os.path.basename(f)[:-5].rsplit("_s", 1)[0]
        if tag.rsplit("_n", 1)[0] != model:
            continue
        n = int(tag.rsplit("_n", 1)[1])
        if ns is not None and n not in ns:
            continue
        v = np.mean([json.load(open(g)).get("best_val", np.inf) for g in glob.glob(f"{rundir}/{tag}_s*.json")])
        if best is None or v < best[0]:
            best = (v, n, tag)
    return (best[1], best[2]) if best else (None, None)
