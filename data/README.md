# Data and attribution

The [GOOSE dataset](https://goose-dataset.de/docs/setup/) was created by Peter Mortimer, Raphael Hagmanns, Miguel Granero, Thorsten Luettel, Janko Petereit and Hans-Joachim Wuensche. See [The GOOSE Dataset for Perception in Unstructured Environments, ICRA 2024](https://arxiv.org/abs/2310.16788), the [original data notice](ATTRIBUTION.txt) and [CC BY-SA 4.0](LICENSE).

**Derived GOOSE data, including the terrain counts and vote groups embedded in the simulation, retain CC BY-SA 4.0.** Project transformations include pairing, filtering one mismatched frame, grouping by site, cropping, resizing, projecting LiDAR into the camera, forming temporal windows, training segmentation models and aggregating predictions. The upstream licence applies to the data and adaptations. This repository makes no separate licence grant for project code.

| File | Purpose |
| --- | --- |
| [manifest.csv](manifest.csv) | Release paths for 8,672 paired frames. Its split column describes the upstream archive. |
| [recordings.csv](recordings.csv) | Project assignments used for training, validation and held-out testing |
| [split-audit.json](split-audit.json) | Original train/validation overlap, time gaps and revised counts |
| [checksums.json](checksums.json) | SHA-256 digests of 432 archive chunks of up to 128 MiB each |
| [goose_label_mapping.csv](goose_label_mapping.csv) | Original 64-class mapping. Gravel is class 24 and undefined is 0. |
| [ros-inventory.csv](ros-inventory.csv) | Snapshot of 115 ROS release entries and reasons for exclusions |
| [ros-windows.csv](ros-windows.csv) | 2,034 candidates from 71 bags. Eligibility is assessed separately. |

The [MuCAR-3 projection reference](https://github.com/FraunhoferIOSB/goose_dataset/issues/7) informs the alignment of the image and roof LiDAR. The temporal work used a [GOOSE ROS bag mirror](https://archive.org/details/goose-rosbags). Mirror availability can change.

The raw archives, images, LiDAR scans, ROS bags, ImageNet weights, trained segmentation checkpoints and private Kaggle inputs are excluded. The training notebook fetches [NVIDIA MiT-B2](https://huggingface.co/nvidia/mit-b2) separately. Review the upstream terms for those weights.

All simulated tyre response, friction coefficients, routes, repeat visits and braking events are research assumptions. See [theory](../docs/methods.md) for how real perception errors enter the simulation and [reproduction](../docs/reproduce.md) for preparing the sensor inputs.
