# Skeleton Lab demo

Open [docs/index.html](docs/index.html) from a local checkout in a browser. The same folder contains the entire GitHub Pages site. No framework, application server, analytics or external font service is required. To serve it on your machine, run the command below at the repository root and open [localhost](http://127.0.0.1:8000/).

```sh
python -m http.server 8000 --directory docs --bind 127.0.0.1
```

## Publish from the main branch

1. Push this repository with the complete `docs` directory to your GitHub repository.
2. Open **Settings → Pages**. Choose **Deploy from a branch** and select **main** and **/docs**. Save the settings.
3. Once the deployment completes, use the site URL shown in Pages settings. Add it to the repository’s About section. Share direct links by appending `#demo`, `#flow`, `#activities`, `#results`, `#methods`, `#videos` or `#quickstart`.

Read [GitHub’s guide to Pages publishing sources](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) for account and visibility settings. Review any new media before publishing. Pages content can be public even for a private repository. The included videos are simulated, with no participant video or identifiable participant tracks. Only the site files belong in `docs`. Do not drag the repository archive, a private clip or a raw dataset into that folder.

## A three-minute tour

1. On **Adaptive estimator**, choose **Flap + rock**. Press play. Pause near the middle and change Sensor noise to Obstruction. The body trajectory is identical across views. Toggle the mask and the chart legend, then save the trial CSV. The score underneath averages all 59 pairs.
2. On **Optical flow**, compare the same flapping movement in Clean and Obstruction. Look for arrows on the torso even where the reference barely moves. Toggle the vector scale. Use the download to inspect unscaled sampled vectors in pixels per pair.
3. In **Activities**, compare hand flapping and wiping a counter. The regional plots use the same silhouette-height scale. The matched video in **Videos** shows the two actions side by side.
4. In **Benchmarks**, compare both configurations with B alone. Check the compound condition. Under **Methods**, expand **Separating estimation errors**, then switch between Adaptive and prepared DIS. The shares are computed in your browser from five paired observations of one simulated trial.

## Scope and provenance

| Site feature | Source | Interpretation |
|---|---|---|
| Walking figure | Panel A brisk walk, frames 24, 30, 36, 42 and 48 | Sampled surface and joint projections, with horizontal spacing to separate the poses |
| Adaptive estimator | Six panel A tasks with five views each, one intensity value per adjacent pair | Frozen models, precomputed results. The standard and broad models estimate a scalar from temporal features |
| Optical flow | Three panel A tasks, two views, full visible body support over 59 pairs | True surface displacement, stock DIS and the learned vector blend. Display arrows sample a 6-pixel grid. The learned blend differs from Adaptive |
| Activities | 60 panel A previews at 24 fps and 12 Hz regional traces | Scripted labels, designed object contacts, whole-body and regional projected intensities |
| Everyday benchmark | 56 tasks × two configurations × five views | 560 paired observations of 112 simulations. The four reference patterns are excluded from this table |
| Confirmation | 72 original confirmation motions × five views | The [older study](Methods.md) uses different motion programs and settings. Its test set also differs from the primary [dense flow evaluation](dense/README.md) |
| Videos | Six MP4s from [media](media) | Study replays, detailed renders, paired controls and continuous sessions |

The interactive gallery and replays use precomputed synthetic data. The browser collects no video and runs no Python inference. The local CLI can process a new video with supplied person masks. Review the limitations in [Methods](Methods.md), [the everyday study](everyday/README.md) and [the independent recordings](independent/README.md).

## Verify or export the site

```sh
python -m tools.check_demo
python -m tools.site_offline ../Skeleton_Lab_Demo.html
```

Both commands use the Python standard library. The optional standalone HTML embeds all clips, data, fonts and scripts in a single file. Open the downloaded file in a browser with JavaScript, WebP and H.264 support. A file preview in a chat or mail app may block JavaScript.

## Refresh the published data

The committed site runs as supplied. To reproduce the displayed values and images, install the main project dependencies and put the unpacked compact activity data next to this checkout as `../everyday_data`. Or use the [panel reproduction instructions](everyday/README.md#reproduce-the-two-panels) to build a new data folder with the same structure. For freshly generated full panels, skip restore and replace the restored path below with the full panel A folder.

```sh
python -m everyday.restore ../everyday_data/panel/A ../restored_A --workers 3
python -m tools.site_catalog ../everyday_data docs/assets
python -m tools.site_art ../restored_A docs/assets/walk.webp
python -m tools.site_trials ../everyday_data ../restored_A docs/assets/trials.js
python -m tools.site_dense ../restored_A docs/assets/dense.js
python -m tools.site_pack
python -m tools.site_metrics
python -m tools.check_demo
```

The exporter verifies the prepared DIS and Adaptive traces against the archived data. The packer moves display images into individual WebP files so browsers can load the selected views on demand. Font licenses accompany their respective files in [assets/fonts](docs/assets/fonts).
