"""An exact, piecewise differentiable H1 objective for five-second measurements.

For each 59-sample trace use the 27 windows (x[2*i : 2*i+6] - x.mean())/sqrt(6).
Rips filtration scale is edge length, homology coefficients are F2. Centering
subtracts a *single* scalar, hence it leaves all pairwise distances unchanged.
The statistic has the units of x. There is no sphere normalization. This is
a short-window diagnostic of a scalar trace, distinct from a mask-based measure.

For a fixed order of distances, the birth and death edges are locally constant.
We compute the pairing on detached distances, then gather both edge lengths
from the live tensor. At a tie the derivative need not exist. Use lexicographic
edge order and the first maximum encountered in the reduction. A cloud without
positive-length intervals returns zero with zero gradient.

Linux with g++ uses a temporary C++ reduction compiled once per process. Set
SKELETON_PYTHON_PH=1 to use the equivalent portable Python reduction instead.
"""

import ctypes
import functools
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

_N = 27
_I, _J = np.triu_indices(_N, 1)
_M = len(_I)
_TRI = torch.triu_indices(_N, _N, 1)


def _python_pairs(d):
    """Reduce triangles ordered by last edge, then by index of third vertex."""
    pairs = np.zeros((len(d), 2), dtype=np.int64)
    for batch, row in enumerate(d):
        order = row.argsort(kind="stable").tolist()
        neighbors = [0] * _N
        edge = [[0] * _N for _ in range(_N)]
        basis = {}
        best = 0.0
        for k, e in enumerate(order):
            a, b = int(_I[e]), int(_J[e])
            common = neighbors[a] & neighbors[b]
            while common:
                low = common & -common
                common ^= low
                c = low.bit_length() - 1
                z = (1 << k) ^ edge[a][c] ^ edge[b][c]
                while z:
                    p = z.bit_length() - 1
                    if p in basis:
                        z ^= basis[p]
                    else:
                        basis[p] = z
                        duration = row[e] - row[order[p]]
                        if duration > best:
                            pairs[batch] = order[p], e
                            best = duration
                        break
            neighbors[a] |= 1 << b
            neighbors[b] |= 1 << a
            edge[a][b] = edge[b][a] = 1 << k
            # From here on the Rips complex is a cone.
            if max(neighbors[a].bit_count(), neighbors[b].bit_count()) == _N - 1:
                break
    return pairs


_NATIVE = r"""
#include <algorithm>
#include <numeric>
#include <cstdint>
constexpr int N=27, M=N*(N-1)/2, W=(M+63)/64;
using U = unsigned long long;
struct Bits {
    U data[W] = {};
    void add(int p){data[p/64] ^= U(1)<<(p%64);}
};
extern "C" void longest(int n, const double* d, int64_t* out){
    int u[M],v[M],k=0;
    for(int i=0;i<N;++i)for(int j=i+1;j<N;++j){ u[k]=i; v[k++]=j; }
    for(int s=0;s<n;s++,d+=M,out+=2) {
        int order[M]; std::iota(order,order+M,0);
        std::sort(order,order+M,[&](int a,int b){
            return d[a]==d[b] ? a<b : d[a]<d[b];
        });
        int edge[N][N];
        unsigned adj[N]={};
        Bits basis[M];
        double best=0;
        out[0]=out[1]=0;
        for(int k=0;k<M;k++){
            int e=order[k], a=u[e], b=v[e];
            unsigned common = adj[a]&adj[b];
            while(common){
                int c = __builtin_ctz(common); common &= common-1;
                // For adjacent common neighbors c and d, the sum of the
                // two new triangle boundaries abc + abd equals the sum
                // of earlier boundaries acd + bcd over F2. Thus only
                // the first vertex of each component can add a pivot.
                unsigned frontier = adj[c]&common;
                while(frontier){
                    common &= ~frontier;
                    unsigned reached=0;
                    while(frontier){
                        reached |= adj[__builtin_ctz(frontier)];
                        frontier &= frontier-1;
                    }
                    frontier = reached & common;
                }
                Bits z;
                z.add(k); z.add(edge[a][c]); z.add(edge[b][c]);
                for(int h=k/64;h>=0;){
                    if(!z.data[h]){ --h; continue; }
                    int p=h*64+63-__builtin_clzll(z.data[h]);
                    if(!basis[p].data[h]){
                        basis[p]=z;
                        double life=d[e]-d[order[p]];
                        if(life>best){best=life; out[0]=order[p]; out[1]=e;}
                        break;
                    }
                    for(int i=0;i<=h;i++)z.data[i]^=basis[p].data[i];
                }
            }
            adj[a]|=1u<<b; adj[b]|=1u<<a; edge[a][b]=edge[b][a]=k;
            if(__builtin_popcount(adj[a])==N-1 || __builtin_popcount(adj[b])==N-1)break;
        }
    }
}
"""


@functools.lru_cache(maxsize=1)
def _native():
    if not sys.platform.startswith("linux") or os.getenv("SKELETON_PYTHON_PH") == "1":
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "ph.so")
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    path,
                ],
                input=_NATIVE.encode(),
                capture_output=True,
                check=True,
                timeout=30,
            )
            func = ctypes.CDLL(path).longest
            func.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            func.restype = None
            return func
    except (OSError, subprocess.SubprocessError):
        return None


def _pairs(distances):
    d = np.require(distances, dtype=np.float64, requirements=["C", "A"])
    if d.ndim != 2 or d.shape[1] != _M or not np.isfinite(d).all():
        raise ValueError("Expected 351 finite distances per example")
    native = _native()
    if native is None:
        return _python_pairs(d)
    indices = np.empty((len(d), 2), dtype=np.int64)
    native(len(d), d.ctypes.data, indices.ctypes.data)
    return indices


def persistence(x):
    """Return longest Rips H1 lifetimes, [B,59] CPU float tensor → [B]."""
    if x.ndim != 2 or x.size(1) != 59 or x.device.type != "cpu":
        raise ValueError("Expected CPU tensor of shape (batch,59)")
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected torch.float32 or torch.float64")
    cloud = (x - x.mean(1, keepdim=True)).unfold(1, 6, 2) / math.sqrt(6)
    # Use the direct kernel. The Gram matrix identity loses precision for
    # coincident or nearly coincident delay vectors.
    dm = torch.cdist(cloud, cloud, compute_mode="donot_use_mm_for_euclid_dist")
    edges = dm[:, _TRI[0], _TRI[1]]
    idx = torch.from_numpy(_pairs(edges.detach().numpy()))
    birth, death = edges.gather(1, idx).unbind(1)
    return death - birth
