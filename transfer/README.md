# Transfer checks for the frozen movement estimator

These are secondary diagnostics. Three earlier Cycles films reuse the studio's rig and movement family. Their rendering and trajectories differ from training, but the scenes were already known to the investigators. They support paired comparisons of measurement methods on those films. They cannot establish population performance.

## Reproduce

Run from the project root with the bundled model weights. The first command needs the included synthetic feature caches. To rebuild the caches, restore the original films/ directory from the research kit before running python -m transfer.run prepare --workers 2. The new MP4s use different cameras and cannot replace those inputs.

```sh
python -m transfer.run score
python -m unittest discover -s transfer -t .
```

An optional local check accepts a 73-frame, 12 Hz recording and a matching NumPy archive with a binary `mask` array. The code writes only aggregate statistics for this recording. Use another output directory to preserve the bundled summaries.

```sh
python -m transfer.run private --raw recording.mp4 --mask masks.npz --out local_check
```

### Source and target

Each of the three 384 × 384 films has 120 frames at 24 Hz. We keep frames 0, 2, …, 118, downsample images by area to 160 × 160 and sample masks by nearest pixel. This yields 59 displacements per film at 12 Hz. The target is the 75th percentile of projected displacement magnitude at a given time, multiplied by 12 and divided by the native source silhouette height in pixels. The result has units of visible silhouette heights per second. The target is fixed to the original camera even when the observation is perturbed.

At the native resolution we compose two archived 24 Hz forward fields. The first projected endpoint must remain visible. For the second step we interpolate only among valid neighboring pixels assigned to the same segment. The nearest midpoint must also have a valid vector. Both interpolated and nearest endpoints must land on the correct segment. This is an approximation to a direct two-frame correspondence. On the common support, replacing bilinear interpolation within a segment with nearest sampling gives mean absolute differences in p75 of 0.000027–0.000048 across the three films. This sensitivity check does not bound all reference errors. The retained fraction of foreground pixels ranges from 95.5% to 96.9%.

The reference tests use surface identity, visibility and true foreground height. Inference receives only video and masks. Original synthetic masks are exact silhouettes, with prescribed errors on selected views. We do not test person identification or segmentation here.

### Paired observations

Every transformed frame is reused in both adjacent pairs. All dynamic films share the following design. The three repeated seed labels are 702, 1856 and 8132. They represent observation changes to a fixed motion and provide no new independent motor trials.

| View | Intervention |
|---|---|
| clean | Original encoded clip, decimated and resized |
| sensor | Independent additive Gaussian noise, SD 12 on 0–255 values per color channel |
| composite | Blur, moving shadow, brightness variation, additive noise as above and per-frame JPEG quality 31 |
| matched_sensor | Main study's shared-channel sensor, brightness and JPEG stress with fresh seeds |
| moving | Main study's changing camera translation, rotation and scale plus mask shifts |
| unseen | Main study's held-out combination of blur, shadow and intermittently moving obstruction |

The frozen control repeats the middle frame and its mask 60 times under clean and sensor conditions. Its exact target is zero throughout.

### Read the results

- `results/summary.csv` gives arithmetic means across scenes and seed realizations within each view. Each scene has the same number of repeats within a view. The clean condition has one repeat. A correlation averaged over scenes is a descriptive mean, with no pooling of frames as independent subjects.
- `results/scores.csv` gives one row per scene, control status, view, seed and estimator. The SD ratio uses population SD across time. The amplitude ratio divides the estimated 95th minus 5th percentile range by the corresponding reference range. The change column measures mean absolute deviation from the same method's clean prediction.
- `results/traces.csv` contains only synthetic traces. `results/composition.csv` gives reference interpolation sensitivity. Each scene's NPZ file contains synthetic observation features, plain DIS predictions and summaries of the native reference.
- `raw_DIS` uses uncorrected medium-preset DIS on grayscale, with a source mask and bilinear sampling of the destination mask. It includes apparent camera motion. `sensor_DIS` is the first feature of the study's preprocessing pipeline, which attempts camera and brightness correction and smooths the input. Use this latter comparison to isolate the learned calibration. The four trained models are fixed ensembles. The broad model was developed after observing failure under obstruction. Its rows on these previously analyzed scenes are retrospective checks. The switch selects the broad ensemble for an entire flagged clip and the joint ensemble otherwise. We report both constituent models alongside the switch. Switching can change a trace even if the two recordings differ only by an observation condition.
- `results/real_sensitivity.csv` (excluded from Git) gives changes on one local arm-flapping recording. It was letterboxed to preserve aspect ratio with fixed masks under color perturbations. The original has 72 adjacent frame pairs. Summaries average within each perturbation family. This example lacks an independent movement reference. Agreement with a clean prediction cannot establish movement accuracy.

## Separate attenuation from measurement error

A trace can have the correct temporal SD while tracking the wrong part of the movement. To quantify that possibility, `components.py` splits finite-panel mean squared error exactly in `results/components.csv`.

Let \(y_t\) denote the target and \(f_{kt}\) the estimate from observation \(k\) of the same motion. Write \(m_t = K^{-1}\sum_k f_{kt}\). Bars denote means over time. For a varying reference define

\[
g=\frac{\langle m-\bar m,y-\bar y\rangle}{\|y-\bar y\|^2},
\qquad
r_t=m_t-\bar m-g(y_t-\bar y).
\]

Then

\[
\frac1{KT}\sum_{k,t}(f_{kt}-y_t)^2
= (\bar m-\bar y)^2 + (g-1)^2\operatorname{Var}_t(y)
+ \frac1T\sum_t r_t^2
+ \frac1{KT}\sum_{k,t}(f_{kt}-m_t)^2.
\]

The terms measure offset, error in the response along the reference, remaining shape error and dispersion across repeats. Cross terms vanish because residuals sum to zero across repeats, the centered target has mean zero and the least-squares residual is orthogonal to the centered target. The identity requires neither independent sensors nor Gaussian noise. It describes this finite panel. The last term is zero with one observation by construction. For a frozen target, gain is undefined, the gain term is zero and all temporal deviations of the mean trace enter shape error.

On the moving-camera flap replay, camera-treated DIS has mean MAE 0.02117, correlation 0.657 and SD ratio 1.554. The joint estimator gives 0.00904, 0.848 and 1.070. Its projection gain is 0.907. Under composite degradation its SD ratio is 1.224 but projection gain falls to 0.666. Extra variation can therefore coexist with attenuation of the reference pattern.

On held-out obstruction replays of the three familiar films, the joint model's MAE reaches 0.11065. The broad model lowers this to 0.02821. For flapping alone, its projection gain recovers to 1.053, while the SD ratio is 1.699 and correlation is 0.621. The residual variation still matters. These scenes informed development of the follow-up evaluation, so the new motion IDs in the main study supply the independent check.

## Flag clips far outside training conditions

```python
from dynamics_study.observe import extract
from transfer.support import flag

features = extract(frames, masks)
check = flag(features)
if check["warn"]:
    print("Outside the observed validation range", check["clipped_share"])
```

The original joint calibrator standardizes each of 54 features and clips it to ±5. The warning triggers when the fraction of entries beyond those limits exceeds the maximum observed in 36 validation motions with three views each. This threshold is 3.798% in this release. A separate distance column reports root-mean-square distance to the nearest training clip's mean standardized, clipped features. The distance does not affect the warning. We hold the original support diagnostic fixed for all comparisons, even though the broad model has its own standardizer.

We chose this diagnostic after seeing failures in the first test set. Its cutoff uses only validation clips. Evaluate the rule prospectively before relying on it. High motion, unfamiliar framing and camera failure may all trigger warnings. A low score gives no accuracy guarantee. All estimates remain in the tables, including flagged clips.

- `results/support_audit.csv` records zero warnings in the first 216 in-family dynamic test views and all 72 under the held-out obstruction stress. `results/support_features.csv` shows how often each feature clipped. Background speed and relative mask area change were most affected under obstruction.
- `results/input_shift.csv` gives one row per synthetic transfer view. All nine held-out obstruction replays and three of nine composite replays trigger warnings.
- `results/real_input_shift.csv` (excluded from Git) gives one row per private condition with the average warning rate. In the original real recording 37.65% of entries clip. Every real view triggers a warning. The broad model and the switch report a temporal SD of 0.0954, the joint model 0.1003 and uncorrected DIS 0.1940. Without reference measurements, this difference could reflect removal of noise, suppression of true motion, or both.
