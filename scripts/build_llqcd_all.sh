#!/bin/bash
# Setting (f): regenerate every leading-log QCD data set (number-changing term on; see lnnqgp/llqcd.py).
# ~2 h on 2 cores. Writes results/dataset_llqcd{,_multigeom,_static,_multigeom_static,_rev}.npz
set -e
cd "$(dirname "$0")/.."
python scripts/build_data.py llqcd                 # train/val/test, with mw0 for all splits and mw for train/val
python scripts/make_multigeom.py
python scripts/make_static.py
python -c "import sys; sys.path.insert(0,'scripts'); import make_reverse as m; m.llqcd_sets()"
python scripts/linear_response.py
python scripts/calibrate_llqcd.py
echo DONE
