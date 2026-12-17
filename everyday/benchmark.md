# Compare intensity estimates on everyday movements

Run from the repository root and choose an empty or new output directory.

```sh
python -m everyday.benchmark exports scores --workers 3
python -m everyday.benchmark exports quick --views clean moving
python -m unittest everyday.test_benchmark
```

Each folder under the input root containing either `reference.npz` or `metadata.json` counts as an attempted export. Both files are required. The metadata records `task`, `family`, `posture`, a nonnegative integer `seed` and a Boolean `passed` mechanical audit. The archive contains 60 BGR frames at 12 Hz in `clean`, 60 person ID images in `ids`, 59 two-component displacement fields in `flow` and 59 visibility maps in `valid`. Images are 160 × 160. Positive IDs identify the person.

For each adjacent pair, the reference is the 75th percentile of visible person displacement magnitude multiplied by 12 and divided by the original source silhouette height. The result is in visible mask heights per second. All observations of one motion use the same original-camera reference. The simulator applies the same disturbance parameters to different tasks sharing a seed. Only the resulting frames and masks enter the estimator.

The five default views are `clean`, `sensor` for noise and brightness changes with JPEG compression, `moving` for camera and mask motion, `unseen` for blur, shadow and obstruction, and `compound` for multiple disturbances together. The view names follow the original experiment. The broad model has already seen related occlusions in training.

| Table | Contents |
|---|---|
| `scores.csv` | One paired row per successful clip and view, with selection and input diagnostics |
| `traces.csv` | Pair index, source time in seconds, reference, both estimates and signed errors |
| `summary.csv`, `by_view.csv` | Overall and per-view averages plus counts |
| `by_group.csv` | Family, posture and task summaries, overall and within each view |
| `warnings.csv` | Flagged observations, all of which remain scored |
| `failures.csv` | One row per unsuccessful export and view with stage and reason |

The `dis` columns use prepared DIS with camera and brightness correction. The `switch` columns use the joint model by default and the broad model for the entire clip when the input warning fires. A negative `delta_mae` favors the switch. Errors are estimate minus reference. `median_error` compares temporal medians in absolute value. `sd_error` compares temporal population standard deviations in absolute value. `gain` is the slope of the estimate against the reference with an intercept. Undefined correlations and gains are blank.

Summary rows average metrics over complete clip/view pairs, giving each pair equal weight. The count `n` is the number of successful pairs. Views reuse movements. These are descriptive comparisons, and another view does not supply another independent motion. Missing files, mechanical failures and unsupported views stay in the failure counts. The command exits with status 1 after writing all tables if any attempt fails. It never replaces a missing movement with zero.
