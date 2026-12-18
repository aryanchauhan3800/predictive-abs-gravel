# Predictive braking on loose gravel

**Can a car use a preview of gravel to limit wheel slip without making its worst stops longer?**

[Results by experiment](docs/results.md) · [Theory and equations](docs/methods.md) · [Run or verify](docs/reproduce.md) · [Research literature](docs/literature.md) · [Final notebook](notebooks/m74-uncertainty-aware-braking.ipynb)

[**▶ Replay the 42-second demo**](https://github.com/aryanchauhan3800/predictive-abs-gravel/raw/main/docs/media/braking.webp) · [Download 1080p MP4](https://github.com/aryanchauhan3800/predictive-abs-gravel/raw/main/docs/media/braking.mp4) · [Transcript and replay data](docs/media/README.md)

<a href="https://github.com/aryanchauhan3800/predictive-abs-gravel/raw/main/docs/media/braking.webp">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/poster.jpg">
    <img src="docs/media/braking.webp" width="960" alt="Watch the replay of reactive ABS and M7.4 on the same simulated gravel road, followed by results from 1,044 roads.">
  </picture>
</a>

At 36 km/h, a car travels five metres in half a second. This project asks what an anti-lock braking system (ABS) should do with that much warning when the road changes from asphalt to loose gravel. It combines RGB and LiDAR terrain segmentation, friction prediction from previous drives, and a controller that can decline a preview adjustment.

**The strongest finding was a reduction in large stopping-distance setbacks.** Adding an explicit penalty for that outcome reduced their frequency from **8.26% to 4.72%** in the same adaptive controller. A setback means finishing more than 10 cm beyond the matched reactive ABS stop. The mean stopping-distance gain against reactive ABS was much smaller at **2.56 cm (0.21%)**.

**Evidence boundary.** The terrain scores come from real GOOSE camera and LiDAR recordings. Road layouts, friction, tyre response, prior visits and braking are simulated. The controller and evaluation share one vehicle model. This study cannot establish real-vehicle performance or safety.

## Three results worth separating

| Question | Comparison | Finding |
| --- | --- | --- |
| Does LiDAR help detect gravel? | [M1–M3 · 1,649 held-out frames](results/m123/summary.csv) | Fusion achieved **88.46% recall** and **74.52% gravel IoU**. Recall rose 2.88 percentage points versus RGB alone, while precision fell 2.25 points. |
| Does previous experience help predict grip? | [M7.2 · 1,242 simulated entries](docs/results.md#m72-the-patent-inspired-comparison) | Adaptive memory had **10.01% lower friction MAE** and **0.77 percentage points lower peak slip** than an independently implemented patent-inspired reference. The stopping-distance difference was inconclusive. |
| Can the controller balance distance and slip? | [M7.4 · 1,244 simulated entries on 1,044 eligible roads](results/m74/) | Mean stop fell **2.56 cm** and peak slip fell **5.87 percentage points** versus reactive ABS. Against the same adaptive controller with the penalty disabled, the frequency of large setbacks fell **42.8%**. |

The M7.2 reference draws on [Audi AG patent DE102024112641B3](https://patents.google.com/patent/DE102024112641B3/en#claims). The regression, calibration and simulation are independent research choices. No Audi vehicle, proprietary software or manufacturer benchmark was used. M7.4 used a separate set of comparison controllers.

## How the system works

1. **Recognize the surface.** Fine-tune SegFormer with ImageNet-pretrained MiT-B2 encoders. Compare RGB, projected LiDAR and fusion at four feature scales on recordings separated by site.
2. **Check whether history adds information.** Compare the current frame, temporal average, GRU and Transformer on five-frame ROS sequences. Align older features using vehicle motion. The aligned Transformer did not consistently beat the current-frame model.
3. **Estimate grip.** Use recorded recognition errors to simulate noisy observations. A learned weight controls how strongly a prior visit to the same terrain and location influences the forecast.
4. **Choose a braking adjustment.** Estimate the distance, slip and chance of a large setback for six timing and gain combinations. Keep ordinary ABS feedback active. If no candidate improves the predicted score, let ABS handle the stop alone.

## Final experiment

The study used 1,024 simulated roads for fitting, 512 for selection and 2,048 for the locked evaluation. Of the evaluation roads, 1,044 contained a qualifying loose-gravel transition. Each qualifying road received equal weight across four material conditions. Missed alerts and fallbacks counted.

| Planned comparison | M7.4 change | 99% paired road interval |
| --- | ---: | ---: |
| Mean distance vs reactive ABS | −2.555 cm | [−3.441, −1.738] |
| Peak wheel slip vs reactive ABS | −5.870 pp | [−6.882, −4.911] |
| Mean distance vs original 5 m preview | −1.735 cm | [−2.146, −1.305] |
| Large setbacks vs original 5 m preview | −6.520 pp | [−8.352, −4.720] |
| Large setbacks vs adaptive controller with penalty off | −3.535 pp | [−4.792, −2.431] |

Here pp means percentage points. All five intervals use 10,000 paired bootstrap draws of whole roads with adjustment for the five planned tests. [Primary estimates](results/m74/primary.csv) · [All eight controllers](results/m74/means.csv) · [Sensitivity analysis](results/m74/sensitivity.svg)

![Five controllers compared by mean distance, peak slip and frequency of stopping over 10 cm beyond reactive ABS.](docs/figures/overview.svg)

**Where a simpler method did better.** The 2 m preview had fewer large setbacks (1.57% versus 4.72%). Its mean stopping distance was close to M7.4's, with an exploratory interval spanning zero for the difference. M7.4 reduced peak slip by 5.42 points against that preview. Enabling the penalty raised peak slip by 1.12 points against the same adaptive controller with the penalty off.

## Verify the main findings

With Python 3.11 or 3.12, the verification path needs only NumPy. It reads the saved arrays locally without downloading GOOSE, training a model or starting a Kaggle session.

```bash
git clone https://github.com/aryanchauhan3800/predictive-abs-gravel.git
cd predictive-abs-gravel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify.py
```

For a fresh run, import the [standalone M7.4 notebook](notebooks/m74-uncertainty-aware-braking.ipynb) into Kaggle with CPU selected and Internet off. It contains the frozen predictors, resampled terrain information and C++17 simulation. See the [reproduction guide](docs/reproduce.md) for the earlier stages and their data requirements.

## Explore the repository

| Path | Contents |
| --- | --- |
| [Theory](docs/methods.md) | Sensor projection, segmentation metrics, temporal alignment, force and slip equations, memory retrieval, decision rule and inference |
| [Experiment ledger](docs/results.md) | M1–M7.4, controls, inconclusive results, failure cases and evidence sources |
| [Protocols](docs/protocols/) | Detailed methods and analysis plans for the individual studies |
| [Source](src/) | Exact Python worker and C++ vehicle model from the final run |
| [Notebooks](notebooks/) | Data preparation, training, held-out evaluation and simulation |
| [Results](results/) | Measured scores, reported summaries, paired intervals, calibration, plots and final replay archive |
| [Data](data/) | Recording assignments, pairing manifest, original archive checksums and ROS inventory |
| [Literature](docs/literature.md) | Six published studies compared with this project and [BibTeX references](docs/references.bib) |

## Attribution

Terrain data come from [Mortimer et al., GOOSE, ICRA 2024](https://arxiv.org/abs/2310.16788). Derived GOOSE data retain [CC BY-SA 4.0](data/LICENSE). See [data provenance](data/README.md) for transformations, model sources and exclusions. This research repository provides offline simulations only.
