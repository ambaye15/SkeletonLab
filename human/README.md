# Timing a synthetic session

The six-person SMM archive contained 616 flapping, 600 rocking and 188 combined bouts across 26 recordings. This extension fits the timestamps of all 1,404 annotations and the 1,378 gaps between adjacent annotations in the same recording. A gap can contain other behavior. The first and last boundaries can be censored. These labels cannot identify physiological motor variability separately from annotation noise.

## Use from the project root

```sh
python -m human session.json --n 8 --seed 42 --first rock --simulate trials_new
python -m unittest human.tests
python -m human.audit check/mechanics.json
python -m human.fit /path/to/prism_pose_merged.csv check
```

Omit `--simulate` for schedules only. Use new paths. The last command requires a private CSV with the nine fields in `fit.COLUMNS`. It exports only aggregate model parameters and scores. The supplied `prior.json` needs no private data. Use `--prior check/prior.json` to substitute a refit.

```python
from human import OnlineSession, schedule, simulate

events = schedule(n=8, seed=42, first="rock")
state = OnlineSession()
prediction = state.predict()
state.observe("rock", duration_s=6.4, rock_proxy_hz=.78)
next_prediction = state.predict()
```

Start a new state for each recording. Predictions contain task probabilities and conditional 5th, 50th and 95th percentiles. Omit unavailable gap or frequency values. The spectral proxy is fitted only for pure rocking with a positive archive reliability flag and frequency strictly within the existing 0.56–1.04 Hz controller band. This retained 325 of 375 flagged bouts across five people. Using that distribution even for short synthetic rocking events is an extrapolation. Flapping and combined motion retain their existing controller rates.

## Evidence

Each fit excluded one participant. For each held-out recording the predictor started with the training prior, scored the current event and then accepted the completed observation. Duration and frequency scores condition on the actual task. Gap scores condition on whether the label changed. Lower scores are better. CRPS compares a predictive distribution with an outcome using 199 midpoint quantiles. The Brier score sums squared errors across all three classes. Results average within each person, then across people.

| Target | Pooled prior | Simple online comparator | Proposed adaptive model | 90% interval coverage |
|---|---:|---:|---:|---:|
| Duration CRPS, s | 4.238 | 3.787 | 3.752 | 90.9% |
| Gap CRPS, s | 19.671 | 16.446 | 17.099 | 88.2% |
| Next task Brier | 0.574 | 0.363 | 0.376 | — |
| Rock proxy CRPS, Hz | 0.0645 | 0.0530 | 0.0540 | 88.1% |

The fixed five-second duration scored 5.596 s. The adaptive model improved duration over the pooled prior in six of six people and over the online comparator in three of six. The simple comparator uses four pooled pseudo-observations plus prior events from this recording, or Laplace-smoothed transition counts. It had better averages for the other three targets. For prediction, use these comparators as benchmarks before choosing a model. The same cohort informed design. Six people cannot establish external validity.

Free runs used 32 independent draws per held-out recording with only its event count supplied. Averaging participant medians yielded 4.28 s generated versus 4.69 s recorded for duration and 6.20 versus 8.41 s for gaps. Gaps above one minute occurred in 7.5% versus 10.4%. Sparse sessions remain poorly represented. Averaging each recording's median before averaging people widens the gap discrepancy to 8.54 versus 32.09 s. See `validation.json` for all scores.

## Model and mechanical boundary

Transition probabilities follow independent Dirichlet rows fitted to participant-level overdispersion. Duration uses log seconds, gaps use log(seconds + 0.1) with negatives clipped after inversion, and the rock proxy uses a scaled logit. Each channel follows

$$z_i = \mu + b + s_i + e_i,\qquad s_i = 0.85 s_{i-1} + \eta_i.$$

A constant random intercept, stationary drift and independent residual share the marginal variance. A nonnegative fit to within-person half squared increments by event lag estimates drift and residual variance. The remaining variance goes to the intercept. Participant weights scale as n/(n+12). Persistence and regularization are modeling choices. A two-state Gaussian update integrates out these effects. Different channels are independent conditional on the task sequence. Each generated recording starts a new synthetic identity. There is no longitudinal linkage across recordings.

Simulation keeps arm and shoulder proportions fixed within a recording. It uses the existing fitted controller mixture, or bio_linked for combined trials. Each trial starts separately. The gap timeline is metadata. Simulation windows shorter than 2.5 s are extended and those longer than 20 s are capped, with original event times retained. The controller envelope further changes active duration. Motor outputs precede any camera or tracker corruption.

All 24 fixed-seed trials passed the existing support, tracking, limits, foot slip and overlap checks. Six were extended and one capped. Six accepted pure-rock trials had at least three central seconds after one second was removed at each end. The mean absolute difference between drive frequency and the simulated spine-pitch spectral peak was 0.032 Hz. This checks transfer within the simulator. The archive proxy measures a different signal. See `mechanics.json` for every synthetic attempt and `example.json` for the first schedule.
