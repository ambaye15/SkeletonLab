# A standing arm raise learned from Vicon recordings

This independent exercise tests whether the timing of an arm raise can pass through the muscle controller. It does not establish realism for SMM flapping, rocking, viewpoint changes or optical flow.

## Run from the project root

```sh
python -m human.vicon new_shoulder --seed 0
python -m unittest human.vicon.tests
python -m human.vicon.audit check/mechanics.json
python -m human.vicon.fit /path/to/ui.npz check
python -m human.vicon.transfer /path/to/ui.npz check/transfer.json
```

The first three commands use only the included aggregate prior. The generator writes the synthetic command, mechanics and, on acceptance, a 30 Hz rig and 500 Hz dynamics. Failed attempts retain the configuration and metrics. The last two commands accept either the earlier UI-PRMD distance archive or the original correct Segmented Movements ZIP directly. Neither archive is included. The ZIP reader calculates the same descriptors in memory and exports only aggregate results.

## What was learned

We used 100 segmented, correctly performed standing shoulder abductions from ten people, ten repetitions each. The [UI-PRMD project](https://www.idahofallshighered.org/vakanski/ui-prmd.html) identifies this exercise as m07. [Vakanski and colleagues](https://doi.org/10.3390/data3010002) report a 100 Hz Vicon clock. The archive contains paired systems. Only Vicon contributes here.

Each arm is represented by its unit vector from the shoulder marker to the midpoint of the two wrist markers. For the 31 equally spaced phases, the stored chord distance from the initial direction yields angular excursion $2\arcsin(d/2)$. We select the more active arm and divide by its peak. This describes movement relative to the initial direction. It loses anatomical plane, rotation sign and handedness. Duration uses the first-to-last sample interval.

A Gaussian over log duration, log peak excursion and nine internal spline ordinates retains their covariance. A clamped cubic spline brings the arm back to its starting direction with zero endpoint velocity. That constraint approximates incomplete returns. Negative generated excursions are floored, and each generated curve is rescaled to unit peak. The public parameters contain only a mean and covariance.

## Held-out participants

Each fold trains on nine people and tests the tenth. The table averages per-repetition RMSE within each person, then averages people. Speed is the finite difference per unit of normalized phase. The energy score uses Euclidean distances divided by the square root of 31. Smaller values are better.

| Predictor | Excursion RMSE | Phase speed RMSE | Energy score |
|---|---:|---:|---:|
| Symmetric raised cosine | 0.0763 | 0.686 | 0.0763 |
| Two minimum-jerk segments | 0.0797 | 0.731 | 0.0797 |
| Fitted mean | 0.0700 | 0.633 | 0.0700 |
| 512 sampled profiles per fold | — | — | 0.0514 |
| Training profiles as an empirical distribution | — | — | 0.0512 |

The mean profile improved over the cosine for seven of ten people and nearly matched the raw training mean. The fitted distribution scored slightly worse than empirical resampling on average. Its advantage is the ability to draw new commands without shipping anyone's trajectory. Absolute prediction errors for duration and peak excursion averaged 0.353 s and 9.05 degrees. Each curve uses its own true duration and peak for normalization, so the shape scores alone cannot validate these quantities.

## Retargeting and physical checks

We use the standing rig and replace all upper-body reference targets before integrating. The right shoulder starts at 14 degrees and sweeps through 66% of the sampled excursion, restricted to 60–115 degrees. Active duration is restricted to 1.75–4 seconds. We include 0.45 seconds of rest at each end. These are design choices. Fixed elbow and torso targets, reduced excursion, unilateral motion and the selected rotation plane limit biomechanical interpretation.

All twelve synthetic draws passed the existing checks of support, foot slip, joint tracking, joint limits and sampled overlap. Comparing the actual simulated shoulder-to-wrist vector with the synthetic command gave 0.0022 normalized shape RMSE and 3.23 degrees mean absolute peak difference. These are transfer checks within the robot. The mechanical guard cannot establish human validity.


For a direct held-out transfer test we also simulated the fitted mean and the raised cosine through the robot for each fold. They shared the same training-derived duration, excursion and controller. We measured the resulting arm directions from simulated sites at the same 31 phases. Both commands passed in all ten folds. Mean RMSE against held-out Vicon profiles was 0.0700 for the learned command and 0.0754 for the cosine. Seven of ten people favored the learned command. See `transfer.json` for the paired result and `mechanics.json` for the separate twelve-draw audit.
