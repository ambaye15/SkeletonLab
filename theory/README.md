# What can a movement measurement preserve?

Read **Measurement_Limits.pdf** for the 12-page mathematical note. It defines the target, derives exact finite scalar bounds, audits archived synthetic data, fits a small held-scene calibration and derives downstream uncertainty bounds. No human participants or human measurements are included.

## Reproduce the study

Run these commands from this folder in an environment with the project requirements installed. A standalone run needs only NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and Ripser 0.7.0 plus their dependencies. The tested Python version was 3.12.16.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B study.py
python -B verify.py
```

The scripts replace their own outputs. Assertions must stay enabled. To typeset the note, run `tectonic Measurement_Limits.tex` after rebuilding the figure. The numerical experiments need no network access or external assets. Tectonic may download missing fonts and packages on its first run.

## Input and outputs

The input is a snapshot of the earlier synthetic PRISM evaluation. Each scene and starting frame identifies one motion transition under 12 observation conditions. Each row gives one backend estimate. We take both estimated p75 values as inputs and use the clean row's reference as the common target for all 12 views. This measures recovery of a fixed clean quantity even when occlusion changes visible support. The original per-view error column answers a different question. The analysis retains all finite readings, including weak camera fits, to expose failures. It does not replicate a deployment quality filter.

| File | Contents |
| --- | --- |
| input_prism.csv | Archived synthetic evidence/prism.csv generated with labflow/prism_check.py |
| frontier.csv | Full-design unit-gain limits for three feature choices and 82 drift caps each |
| limits.pdf | Figure on page 5, excluding the unbounded drift setting |
| witnesses.json | Input hash, extreme references and paths attaining the error floor |
| holdout.csv | Three held-scene folds, pooled results and within-scene clean contrasts for five rules |
| predictions.csv | Every reference and held-scene prediction |
| verification.json | Solver checks, conflict witness, variance, spectral and topology examples |

The contrast column in frontier.csv uses only the slowest and fastest clean transitions and omits the reference-error cap. In verification.json, joint_contrast_caps uses all 66 directed low-to-high clean contrasts, in order of drift caps 0, 0.020 and unbounded. The listed negative cycle shows why a simultaneous 5% contrast fraction at zero drift is impossible for these inputs. Sum its costs to reproduce the contradiction.

## Apply the graph to a new design

Use one feature row for each observed view of a movement. Assign the same group to views of the same underlying motion. Avoid identifiers, filenames and simulator labels as feature inputs. The example deliberately includes two near-colliding views.

```python
import numpy as np
from frontier import metric_budget, recover, with_radius, conflicting_cycle, contrast_limit

features = np.array([[0.0], [0.49], [0.51], [1.0]])
motion = ["A", "A", "B", "B"]
target = np.array([0., 0., 1., 1.])
cost = metric_budget(features, motion, gain=1., drift=0.02)
fit = recover(cost, target)
assert np.isclose(fit.error, 0.49)
assert np.isclose(contrast_limit(cost, [(0, 3, 1.)]), 0.06)
bounded = with_radius(cost, target, error=0.40)
cycle = conflicting_cycle(bounded)
assert cycle and bounded[cycle[:-1], cycle[1:]].sum() < 0
```

An arc from i to j means output[j] minus output[i] is at most cost[i,j]. The extra final index returned by with_radius represents a common zero anchor. Use +infinity for missing arcs. Supply finite lower and upper references to recover for worst-case interval supervision. An unbounded physical reference needs extra information or a declared abstention. The midpoint rule is one feasible training solution. To predict new samples, call extend with the same feature scaling and gain as in training.

The dense closure uses cubic time and quadratic space. The default absolute comparison tolerance is 1e-12. Contrast bisection uses 38 iterations on [0, 1] by default. Rescale tiny units and inspect marginal conflicts before interpreting a floating-point comparison. A feasible bound on the training design cannot establish accuracy on new sessions.

## Downstream checks

stability.py implements changing-support speed quantiles, sharp interval variance extrema for up to 20 repetitions, signed correlation bounds, dominant positive Fourier bin and tie radius, delay vectors and maximum Rips H1 lifetime. Its topology convention uses centered windows, Euclidean distances and filtration diameter, with optional unit normalization. These conventions must match a downstream analysis before applying the bounds.

verify.py uses independent linear programs for 120 random graph comparisons, validates conflict cycles against anchored budgets, enumerates support possibilities for small examples and checks signal and aliasing counterexamples. The seed is 20261216. The deterministic bounds assume valid error intervals, synchronized traces and fixed preprocessing. They do not estimate instrument errors or provide confidence levels.
