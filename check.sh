#!/bin/sh
# Run from repository root on a Linux host with a C++17 compiler.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest dynamics_study.tests dynamics_study.test_topo dense.tests human.tests human.vicon.tests
python -m unittest discover -s transfer -t .
python -m unittest discover -s everyday -t .
python -m tools.check_demo
scratch=$(mktemp -d)
trap 'rm -r "$scratch"' EXIT
cp -R theory "$scratch/"
(cd "$scratch/theory" && python -B verify.py > "$scratch/verification.log") || { cat "$scratch/verification.log"; exit 1; }
echo "Graph checks passed"
python -m dynamics_study replay 240 "$scratch/replay" --view moving
python -m dynamics_study simulate 240 "$scratch/simulation" --view moving
python - "$scratch" <<'PY'
import sys,numpy as np
from pathlib import Path
root=Path(sys.argv[1])
def read(folder):
    return np.loadtxt(root/folder/'intensity.csv',skiprows=1,delimiter=',')
a,b=read('replay'),read('simulation')
assert a.shape==b.shape and len(a)==59 and np.isfinite(b).all()
np.testing.assert_allclose(a,b,rtol=1e-3,atol=1.e-4)
print('End-to-end simulation matches saved motion 240')
PY
