# Everyday activity controls

Start with the [matched movements movie](../media/Skeleton_Lab_Matched_Movements.mp4). The two standing activities have nearly the same whole-body intensity distribution. The hands move differently. The seated comparison shows a similar problem when a person gestures with both hands.

This suite adds 56 everyday actions in 13 families and four reference patterns. The [catalog](study/catalog.csv) gives the ID, posture, description, prop use and sequence compatibility of every action. The script supplies activity labels. No activity detector runs in these videos.

| Activity group | Examples | Count |
|---|---|---:|
| Communication | Wave, point, nod, clap, explain, beckon | 10 |
| Self-care, stretching and quiet posture | Rub hands, touch cheek, reach overhead, sit quietly | 10 |
| Kitchen and household | Drink, eat, stir, pour, wipe | 5 |
| Desk | Type, write, draw, use a mouse, read, check a phone, move a block | 7 |
| Grooming and play | Brush teeth or hair, use drum pads, steer, shake a maraca, stack blocks | 6 |
| Walking | Walk at three speeds, stop, walk backward, march, sidestep | 7 |
| Balance and bending | Knee lift, tap, weight shift, squat, bob, reach down, hip hinge | 7 |
| Chair transfers | Stand, sit, stand then sit, sit then stand | 4 |
| Reference patterns | Standing or seated hand flapping, seated rocking, combined movement | 4 |

## Generate a trial

Use the [repository setup](../README.md#run-locally) and run from the repository root. Choose a fresh output folder for each command. The solver uses CPU MuJoCo. Video encoding requires FFmpeg with libx264. Use `--no-video` for numerical exports, `--rig-only` to skip the camera, or `--dynamics` to retain the solver trajectory.

```sh
python -m everyday list
python -m everyday trial drink ../sip --view moving --dynamics
python -m everyday trial wave ../left_wave --side l --yaw 32 --seed 71 --appearance 19
python -m everyday batch ../desk --tasks type read phone write --workers 2
python -m everyday.gallery ../desk ../desk.html
```

The motor seed influences task-specific timing or amplitude and small postural changes. Side requests the leading side where the activity has one. The appearance seed defaults to the motor seed. Set it explicitly to keep appearance fixed. Arm and shoulder breadth scales accept 0.90–1.10. Treat these ranges as controls to explore. Some combinations may fail mechanical checks. The camera uses a fixed yaw between −85° and 85° and fits the entire trial once. Its distance can vary across trials. Check the saved calibration before making pixel comparisons.

## Combine actions

Twenty gestures, stretches and postures and four reference patterns can share a continuous trial. Choose two to twenty mixable IDs with the same posture. The simulator blends joint targets during each one-second transition and integrates through the entire sequence without resetting the body. Each five-second action and each transition is labeled separately using half-open time intervals. Actions involving props, gait and chair transfers run separately.

```sh
python -m everyday sequence ../study/sessions/greeting wave flap clap --yaw -14 --appearance 19
python -m everyday sequence ../study/sessions/conversation nod explain rock touch_cheek --yaw 37 --appearance 7
python -m everyday.regions ../study/sessions ../study/segment_scores
python -m everyday.reels mixed ../study/sessions ../mixed.mp4
```

The [mixed video](../media/Skeleton_Lab_Mixed_Activities.mp4) joins a 17 s standing trial and a 23 s seated trial with a cut. Its wrist traces use the magnitude of a numerical derivative of 3D wrist position. The time labels are commanded phases, so visible motion can lag them.

## Reproduce the two panels

```sh
python -m everyday batch ../study/panel/A --workers 3
python -m everyday batch ../study/panel/B --seed 71 --side l --yaw 35 --no-video --workers 3
python -m everyday.gallery ../study/panel/A ../activities.html
python -m everyday.benchmark ../study/panel/A ../study/benchA --workers 3
python -m everyday.benchmark ../study/panel/B ../study/benchB --workers 3
python -m everyday.regions ../study/panel ../study/regions
# Run the session commands above before the summary.
python -m everyday.summarize ../study ../study/study
python -m everyday.comparison ../study ../matched.mp4
```

Use the two single-task panels for the five-second [intensity benchmark](benchmark.md). The regional exporter also accepts longer sessions. The summary expects both panels, their benchmarks and the two sessions' regional results. The movie commands use DejaVu Sans and DejaVu Sans Mono. For a higher-detail render, install the optional render dependencies and Blender as described in the main README.

```sh
python -m everyday.studio ../sip ../sip_film --yaw -47 --width 480 --samples 3
python -m everyday.reels studio ../study/panel/A ../everyday.mp4 --render
```

The [everyday movement reel](../media/Skeleton_Lab_Everyday_Movement.mp4) uses eight Blender renders with individually chosen camera and wardrobe settings. Numerical evaluations use the separate calibrated low-resolution renderer.

## Read the exports

| File | Meaning |
|---|---|
| `metadata.json` | Task, parameters, active intervals, audit, prop labels and camera |
| `rig.npz` | Nominal 24 Hz poses, landmark names, world positions in metres, rotations, hand curl and prop transforms |
| `dynamics.npz` | Optional 500 Hz solver states, targets, support and control diagnostics |
| `preview.mp4` | Clean 24 fps preview. For nonclean views, `observed.mp4` also shows the 12 fps observation |
| `reference.npz` | Clean and observed BGR images, body IDs, prop IDs, observed mask, true forward pixel displacement, visibility and times |
| `reference.csv` | Pair start on the 12 Hz clock, scripted activity, whole-body and image-half reference intensity, supported pixel count |

Original arrays use 60 images at 160 × 160 and 59 adjacent pairs per five seconds. Only visible source body pixels with valid correspondences contribute. Prop IDs start at 1 in metadata order. Both body and prop maps reserve 0 for absence. The observation mask may be shifted or damaged. IDs and flow stay in clean camera coordinates. Use saved array timestamps for solver-grid timing and the nominal rate for the benchmark. The right and left image halves in the reference CSV differ from the anatomical regions.

For region R, the reported speed at each pair is the 75th percentile of projected displacement magnitude over supported pixels in R, multiplied by 12 and divided by the full source silhouette height. All regions share this denominator. The per-clip mean and 95th percentile use only supported pairs. Blank measurements indicate missing support. Check coverage before interpreting a region. The arm excludes the hand. Fingers count with the hand. Legs exclude feet. The trunk includes the pelvis. The wrist path sums 3D distances between adjacent rig samples, including travel of the whole body. The trunk angle measures sagittal inclination from root to chest. Individual sessions have segment summaries for transitions too.

## What the tests showed

All 120 single-action runs and both sessions passed the mechanical checks. Panel A uses seed 42, right lead and −28° yaw. Panel B uses seed 71, left lead and +35° yaw. The appearance changes with the seed. Both use nominal proportions. Several factors therefore change together. This is a coverage test with two configurations per task, and the five views reuse each simulated movement.

The existing adaptive estimator remained frozen. The table gives mean absolute error of **whole-body intensity** in visible body heights/s, averaged across 112 everyday trials per row. The four reference patterns are excluded here. See [all grouped scores](study/by_view.csv), [per-trial scores](study/scores.csv) and [mechanics](study/mechanics.csv).

| Camera condition | Prepared DIS | Adaptive |
|---|---:|---:|
| Clean | 0.00880 | 0.00986 |
| Sensor degradation | 0.01719 | 0.01221 |
| Camera and mask motion | 0.01018 | 0.01110 |
| Blur, shadow and obstruction | 0.11463 | 0.01907 |
| Compound | 0.05820 | 0.04188 |
| Equal-weight average | 0.04180 | 0.01882 |

Adaptive had lower error in 355 of 560 paired everyday observations. Much of the average advantage came from the obstruction condition. Prepared DIS did better on clean and moving views and on panel B's compound view. In that last condition, adaptive won only 4 of 56 trials. The comparison concerns a scalar intensity estimate. It leaves open dense vector accuracy and activity recognition.

### Which ordinary motions could be confusing?

The [matched controls](study/matched_controls.csv) rank every same-posture everyday trial against each reference within each seed. The distance is the mean absolute difference between the two sorted 59-sample whole-body intensity traces, the empirical 1-Wasserstein distance. Sorting discards temporal ordering. Ranking selects the closest available trial even when its distance is large. In particular, the best available seated match for rocking remains far away.

In panel A, standing flapping and counter wiping averaged 0.0130 and 0.0125 visible body heights/s across the whole body. Over the hands the corresponding numbers were 0.3744 and 0.2592. During pointing, the right hand alone averaged 0.1733 while the whole-body measure averaged 0.0072. Use [regional measurements](study/regions.csv) and [sequence segments](study/sequence_segments.csv) to inspect differences. These are examples selected from the same synthetic collection. They do not establish a decision threshold or a human false-positive rate.

## Physical scope

The controller runs at 500 Hz with a free base. The audit requires completion, support for at least 99% of samples, worst upper joint RMS tracking error below 5°, joint-limit excess below 2°, 95th percentile slip below 2 cm/s and sampled self-overlap below 10 mm. Chair transfers also check seat force and pelvis height during the required holds. The program records failed mechanical audits and withholds their reference images.

The body, floor and chair participate in the dynamics. Eighteen activities use scripted visual objects that can occlude the body. The objects exert no grasp or load forces. Finger contact, tapping and face contact are approximate. Pouring, eating, writing and brushing omit fluids, ink and detailed contact. The floor pickup is mimed. The avatars share one body design and room family. Activity labels describe intended simulated actions. Independent human recordings, annotations and reference measurements remain necessary to evaluate realism, individual variability and detection performance.
