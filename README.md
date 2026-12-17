# Skeleton Lab

A controlled environment for measuring repeated movement. Generate a physical trajectory once, change the recording conditions, and compare what an estimator sees with the projected motion of the visible body surface.

## Interactive demo

[![Five stages of a simulated walk, overlaid with the measured joint projections](docs/assets/walk.webp)](DEMO.md)

**[Open the demo guide](DEMO.md)** · [Publish on GitHub Pages](DEMO.md#publish-from-the-main-branch) · [Study report](Skeleton_Lab_Study.pdf)

Replay the same movement in five recording conditions. Compare Adaptive and prepared DIS against the simulated intensity, then inspect individual optical flow vectors in a separate view. Search 60 activities, view synchronized regional traces and export data. The site includes the original confirmation study, the everyday benchmark, the error decomposition and six videos.

Open `docs/index.html` locally, or serve the site and visit [localhost](http://127.0.0.1:8000/).

```sh
python -m http.server 8000 --directory docs --bind 127.0.0.1
```

## Everyday activities

Use [56 everyday tasks and four reference patterns](everyday/README.md) to test how well a movement measurement handles ordinary gestures, household tasks, play, walking and chair transfers. [Browse the catalog](everyday/study/catalog.csv) or watch a clip.

| Video | What to look for |
|---|---|
| [Everyday movement](media/Skeleton_Lab_Everyday_Movement.mp4) · 40 s | Eight examples including drinking, typing and brushing teeth. |
| [Matched movements](media/Skeleton_Lab_Matched_Movements.mp4) · 20 s | Compare counter wiping with hand flapping. Whole-body averages are close while hand movement differs. |
| [Mixed activities](media/Skeleton_Lab_Mixed_Activities.mp4) · 40 s | Two continuous simulations include labeled transitions and synchronized wrist speeds. |

After setup, run these commands from the repository root.

```sh
python -m everyday list
python -m everyday trial drink ../drink --view moving
python -m everyday sequence ../greeting wave flap clap
```

See the [two-panel results](everyday/README.md#what-the-tests-showed) for 600 paired camera observations and known limitations. Object placement is scripted. The new activity labels come from the simulator.

## Watch a trial

| File | What to look for |
|---|---|
| [In motion](media/Skeleton_Lab_In_Motion.mp4) · 15 s | Flapping, seated rocking and both together. Five seconds each at 24 fps. |
| [Joint views](media/Skeleton_Lab_Joint_Views.mp4) · 30 s | Front and side projections from the simulated 3D joints. Each trial runs in real time, followed by the middle 2.5 s at half speed. Trails cover 0.5 s of simulated time. |
| [Noise test](media/Skeleton_Lab_Noise_Test.mp4) · 20 s | The actual 12 fps benchmark images with clean reference, adaptive estimate and prepared DIS optical flow. At 10 s, look for flapping peaks lost under obstruction. |
| [Offline replay](media/Skeleton_Lab_Replay.html) | Open the local HTML file in a browser to inspect masks, vectors and traces for nine confirmation motions. |

The first two movies use detailed Blender renders of trials 252, 247 and 254 selected for visual inspection. Body poses agree with the benchmark at shared sample times. Camera, clothing and lighting differ. The noise test uses the low-resolution benchmark inputs before video compression. Its chart reports intensity in visible silhouette heights per second. A gain of one means the estimate has the correct least-squares slope against the reference. Offset and timing errors may still be present.

## Run locally

The tested environment uses Linux, Python 3.12, CPU PyTorch and a C++17 compiler. FFmpeg with libx264 enables MP4 export. The basic simulator runs without Blender or a GPU. Run commands from the repository root and choose a fresh directory for each output.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m dynamics_study replay 240 ../replayed --view moving
python -m dynamics_study simulate 252 ../flapping --view unseen --mp4
sh check.sh
```

Open `../flapping/comparison.mp4` to see a clean and corrupted trial side by side. Omit `--mp4` if FFmpeg is unavailable. Read `intensity.csv` for the 59 adjacent-frame estimates and `audit.json` for warnings and scores. Simulation additionally saves `motion.json`, two AVI previews and `reference.npz` with clean and observed BGR frames, segment IDs, observation masks, true forward flow and valid support. Use those arrays for numerical work.

Replay uses stored features for IDs 240 through 311. Simulation regenerates a trial from its index. The remainder after dividing the index by three chooses flapping (0), rocking (1) or both (2). Try a new ID such as 420. The simulator rejects motions that fail mechanical checks. Keep the ID fixed when changing the camera condition.

| View | Intervention |
|---|---|
| `clean` | Original render and silhouette |
| `sensor` | Exposure flicker, additive noise and compression |
| `moving` | Camera translation, rotation, zoom and mask shifts |
| `unseen` | Blur, moving shadow and intermittent obstruction. This family was known by the confirmation stage. |
| `compound` | Camera and mask errors, image degradation and a slanted obstruction |

## Recreate the videos

The noise test needs FFmpeg and DejaVu Sans and DejaVu Sans Mono in regular and bold weights. Set `REVIEW_FONTS` to their directory if needed. This command regenerates all required 12 Hz poses without using the cache argument.

```sh
python -m tools.review_movies ../motion-cache ../exports --only stress
```

For the two detailed movies, add Blender 4.3.2 to PATH, use a fresh cache and allow several GB of scratch space. Reduce `--workers` and `--threads` on a small machine. The default runs three workers with three Blender threads each.

```sh
python -m pip install -r requirements-render.txt
python -m tools.render_review ../motion-cache
python -m tools.review_movies ../motion-cache ../exports --only motion
python -m tools.review_movies ../motion-cache ../exports --only views
```

## What the benchmark measures

The controller runs at 500 Hz. The benchmark projects the moving body into a 160 × 160 camera at 12 Hz. Its target is the 75th percentile of visible projected displacement magnitude, multiplied by frame rate and divided by silhouette height. Simulated camera perturbations leave this target fixed. Dense vector error and errors in the estimated intensity trace are different outcomes.

Across five equally weighted views of 72 confirmation motions the adaptive estimator reduced mean absolute intensity error from 0.05062 to 0.01545 visible heights/s compared with prepared DIS. See the [underlying table](study_v2/confirm_summary.csv) and [study report](Skeleton_Lab_Study.pdf). This comparison tests synthetic recovery. On the separate [exercise recordings](independent/README.md), the learned calibrators increased disagreement with wearable timing. Human SMM accuracy and realism still require paired independent measurements. The renders use stylized bodies and simplified clothing.

## Measure a local video

```sh
python -m dynamics_study video ../private/clip.mp4 ../private/masks.npz ../local_check
```

Supply exactly 60 frames at constant 12 Hz and one corresponding person mask per frame under the NPZ key `mask` with shape (60, height, width). Optional `t` contains 60 timestamps in seconds. The tool letterboxes the input. Tracking and mask validation are separate steps. The temporal estimator uses future frames. Image-left and image-right are relative to the observed silhouette. Retain the original DIS trace and check warnings. A low warning score cannot establish accuracy.

## Navigate the project

- [Methods](Methods.md) and [recording plan](Recording_plan.md) define the experiment and the independent measurements still needed.
- [dynamics_study](dynamics_study) contains the simulator interface, rendering, estimators and evaluation. [study_v2](study_v2) contains frozen weights, synthetic features, traces and scores.
- [Dense flow](dense/README.md) evaluates vectors. [Transfer checks](transfer/README.md) separate signal attenuation, bias, residual shape error and repeat dispersion.
- [Timing](human/README.md) and [motion capture](human/vicon/README.md) document the fitted priors. [Measurement limits](theory/README.md) covers the mathematical results and verification.
- [Reproduction](REPRODUCE.md) lists commands for scoring and retraining. The repository excludes raw human recordings, participant tracks and private annotations. External refits need separate inputs.
