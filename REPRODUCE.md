# Numerical studies

Run `sh check.sh` first. The check runs the core tests, verifies the graph calculations, and compares a new simulation with the stored replay of trial 240. Use a separate working copy for the commands below as they replace tracked tables or weights. Neural fits can vary by platform. The Git commit preserves the starting point.

## Rescore the supplied arrays

```bash
python -m dynamics_study.evaluate
python -m dynamics_study.confirm
python -m dynamics_study.viewpoints
python -m transfer.run score
(cd theory && python study.py && python verify.py)
```

To retrain the temporal estimators from saved features, run the following commands before rescoring.

```bash
python -m dynamics_study.fit
python -m dynamics_study.refit
```

To regenerate all synthetic inputs, use a writable scratch folder with about 12 GB free. Use a new scratch folder if rendering settings or code change, since the jobs resume from existing caches. Run the steps in order. All 312 fixed seeds passed mechanical checks in the tested environment. For new seeds a rejected mechanical trial is a failure, not a zero-motion trial.

```bash
export WORK="$(mktemp -d)"
python -m dynamics_study.physics "$WORK/rig"
python -m dynamics_study.record "$WORK"
python -m dynamics_study.observe "$WORK"
python -m dynamics_study.still "$WORK"
python -m dynamics_study.fit
python -m dynamics_study.evaluate
python -m dynamics_study.extension "$WORK"
python -m dynamics_study.refit
python -m dynamics_study.confirm
python -m dynamics_study.viewpoints "$WORK"
```

The original report and offline viewer are supplied as snapshots. The compact mesh assets are included. Rebuilding the earlier transfer films, external dataset analyses and human priors requires additional inputs described in the individual module notes. Review the notes before sharing any newly generated data. Keep identifiable recordings and derived participant files outside Git.
