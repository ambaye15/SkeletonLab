# Does video recover movement timing on independent recordings?

**Camera correction helped under added camera shake. The frozen models increased disagreement with the wearable.** This exploratory evaluation covers 95 UTD-MHAD trials from eight people in a single room. The comparison uses depth-derived hip movement and a separate thigh sensor. Neither supplies a dense optical-flow reference.

## Peak movement timing

We measured when upward or downward motion peaked. A difference of 7 percentage points (pp) means the two peaks were separated by 7% of the trial. The sit-to-stand trials contribute one ascent, the stand-to-sit trials one descent and the squats both directions. We averaged the two squat errors within each trial, then averaged trials within each person and gave each person equal weight.

| RGB input and camera handling | Mean absolute difference vs Kinect, pp | After timing adjustment, pp | Signed profile correlation | Excursion error |
|---|---:|---:|---:|---:|
| Original, correction enabled | 7.03 | 3.43 | 0.713 | 13.6% |
| Added noise, correction enabled | 7.09 | 3.66 | 0.694 | 13.8% |
| Same added noise, correction disabled | 14.82 | 12.31 | 0.583 | 18.9% |

Correction reduced the average error by **7.74 pp** under this perturbation. The paired 95% bootstrap interval was 3.44 to 13.21 pp. All 4,610 pairs per condition contributed. On the original video the unadjusted estimate trailed the Kinect peak by 6.65 pp on average. Predicting the median peak for the same action and direction from the other seven participants gave **5.11 pp** error, beating the unadjusted video result.

We investigated the lag after seeing it. Subtracting a single median signed lag learned from all original-video events of the other seven participants gave 3.43 pp error. Pairing the adjusted predictions with every *different* repetition of that person, action and direction instead gave 4.90 pp. This exploratory adjustment can absorb systematic biomechanical and recording offsets. Its performance needs confirmation in a new setup.

## Frozen models against the wearable

For a separate test we used the full-body magnitude from the 160 × 160 estimator. The target was the weighted mean time of right-thigh angular speed. Image motion and thigh rotation differ physically. This test measures how well their activity timing corresponds.

| Estimator | Direct timing error, pp | With linear calibration, pp | Profile correlation | Different repetition |
|---|---:|---:|---:|---:|
| Action median from other people | 3.82 | — | — | — |
| Raw DIS | 5.62 | 2.17 | 0.725 | 0.698 |
| Joint | 7.10 | 2.41 | 0.678 | 0.653 |
| Accuracy | 7.31 | 2.46 | 0.652 | 0.627 |
| No loop | 7.20 | 2.49 | 0.662 | 0.636 |
| Broad, secondary | 6.21 | 2.27 | 0.737 | 0.712 |
| Switch, secondary | 7.05 | 2.49 | 0.680 | 0.654 |

The joint model increased direct timing error by **1.47 pp** compared with raw DIS (paired interval 1.02 to 2.00). Correlations remained high even with mismatched repetitions, so part of the agreement reflects typical task timing.

The secondary comparison used the same 95 clips after the initial findings were known. The switch used Broad on the 17 clips flagged by the synthetic training support check and Joint on the remaining 78. Broad showed the highest profile correlation but increased direct timing error by 0.59 pp (0.38 to 0.79) relative to raw DIS. We left all weights and the warning threshold unchanged during this evaluation.

As an exploratory baseline, we fit ordinary least squares with three action intercepts and one common slope for the image activity center. Each fit excluded all trials of the evaluated person. The raw signal with this adjustment improved on the median prior by 1.64 pp (1.04 to 2.37). The corresponding joint model differed from adjusted raw DIS by +0.24 pp (−0.03 to +0.50). These adjustments require paired sensor training data and known task labels.

## Measurement details

* The [UTD-MHAD release](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html) describes synchronized acquisition. The files used here contain unequal sample counts and no common sample timestamps. Each segmented trial spans 0 to 100% independently per stream. Rates use interval midpoints. We interpolate onto 201 points and smooth at a Gaussian standard deviation of 3.5 pp. There is no per-trial lag optimization. We cannot infer millisecond latency.
* For the peak test, the classical Skeleton Lab flow path uses 192 × 144 frames. A fixed central box excludes the participant from camera fitting. In a fixed waist region we take the signed vertical median of the strongest quartile by absolute vertical flow among valid pixels with forward–backward error below 0.8 px. The reference is the first difference of Kinect hip-center Y. Excursion uses the 95th minus 5th percentile of cumulative flow or hip Y. A clean-only median Kinect-units-per-pixel ratio trained on other participants converts the image excursion for percentage error.
* The perturbation combines independent frame translations with standard deviation 1.2 px per axis, sinusoidal exposure gain from 0.77 to 0.99, Gaussian channel noise with standard deviation 9 on 8-bit values, and JPEG quality 45. This is a repeatable stress test with one draw per video. Perturbation prevalence in real cameras remains unknown.
* For the frozen models, we center-cropped the video, resized to 160 square and interpolated from the AVI rate of 15 Hz to nominal 12 Hz. The 3,684 resulting pairs use only RGB-derived masks. We threshold differences from two side strips in each row and retain the largest central component after morphological cleanup. The setup was chosen by viewing example frames. Masks can include the chair or miss limbs. No Kinect or wearable data enter masks, features or frozen inference. We compare the first output channel with the norm of the three gyroscope channels. The activity center equals the sum of time times magnitude divided by total magnitude.
* Intervals are descriptive percentile intervals from 10,000 resamples of eight participant means. Paired differences use the same people. Predictions are held fixed during resampling, so intervals omit uncertainty from refitting and shared training folds. Small samples and exploratory choices limit generalization.

## How much variability is shared?

Within each person, action and direction we computed sample moments across repetitions and averaged groups within people. Clean peak-time variance was 23.85 pp² for RGB and 16.70 pp² for Kinect. Their covariance was 7.71 pp² (3.15 to 12.77). The difference variance was 25.12 pp². Under equal additive gains and errors independent of the shared signal and one another, covariance estimates shared variance. Common segmentation, correlated errors and different biomechanical targets can all violate those assumptions. The flow variance minus covariance interval reaches below zero. The reported moments preserve that uncertainty. They cannot identify biological variability on their own.

## Reproduce

Run from the project root with the base dependencies installed. Frozen transfer also uses the CPU PyTorch environment described in the main README. This source repository excludes the per-trial outputs. Regenerate them outside the checkout.

```bash
python -m independent.collect ../utd_cache --download
python -m independent.score ../utd_cache ../utd_results
python -m independent.transfer ../utd_cache ../utd_results --model joint
python -m independent.transfer ../utd_cache ../utd_results --reuse-features --model accuracy
python -m independent.transfer ../utd_cache ../utd_results --reuse-features --model no_loop
python -m independent.transfer ../utd_cache ../utd_results --reuse-features --model broad
python -m independent.transfer ../utd_cache ../utd_results --reuse-features --model switch
```

The first data step checks SHA-256 hashes for [Skeleton.zip](https://personal.utdallas.edu/~kehtar/UTD-MAD/Skeleton.zip), [Inertial.zip](https://personal.utdallas.edu/~kehtar/UTD-MAD/Inertial.zip) and three ranges of [RGB.zip](https://personal.utdallas.edu/~kehtar/UTD-MAD/RGB.zip). If partial downloads are unavailable, place all three full archives in the cache and omit `--download`. The [sample code](https://personal.utdallas.edu/~kehtar/UTD-MAD/Sample_Code.zip) documents joint 4 and gyroscope columns 4–6 in MATLAB indexing.

The study includes all released recordings for actions 24, 25 and 27, with 32, 32 and 31 trials. The archives omit `a27_s8_t4`. The official page provides public downloads and a citation. It states no explicit redistribution license for these original files. This package includes only analysis code, aggregate summaries. Keep downloaded videos and signal caches separate.

Source — C. Chen, R. Jafari and N. Kehtarnavaz, *UTD-MHAD: A Multimodal Dataset for Human Action Recognition Utilizing a Depth Camera and a Wearable Inertial Sensor*, IEEE ICIP, 2015.
