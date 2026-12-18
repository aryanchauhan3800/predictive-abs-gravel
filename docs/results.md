# What each experiment established

[Overview](../README.md) · [Theory](methods.md) · [Reproduction](reproduce.md) · [Evidence inventory](../results/README.md)

Each stage asks a different question. Compare systems within the same experiment. Changes between stages can reflect different roads, sensor sampling or evaluation rules. The tables below use percentages for segmentation, percentage points (pp) for differences of percentages and centimetres for changes in stopping distance.

## M1–M3 · Camera, LiDAR and fusion

The custom test split contains 1,649 real frames across seven recordings from three sites. Values are means ± sample standard deviations across seeds 42, 43 and 44. Validation mIoU selected one checkpoint per seed and model.

| Sensor | Gravel IoU | Recall | Precision | F1 | Present-class mIoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 RGB | 74.18 ± 0.58 | 85.58 ± 1.06 | **84.80 ± 1.80** | 85.17 ± 0.38 | **31.65 ± 0.72** |
| M2 LiDAR | 45.08 ± 1.49 | 62.05 ± 5.98 | 62.74 ± 3.87 | 62.13 ± 1.42 | 16.64 ± 0.05 |
| M3 Fusion | **74.52 ± 0.19** | **88.46 ± 0.81** | 82.55 ± 0.68 | **85.40 ± 0.12** | 31.48 ± 0.53 |

Fusion caught more gravel but also flagged more non-gravel pixels. Relative to RGB, gravel IoU rose by 0.346 pp, recall rose by 2.880 pp, precision fell by 2.246 pp and overall mIoU fell by 0.169 pp. Across LiDAR-covered pixels, gravel IoU was 67.22%, 39.46% and 67.78% respectively. Fusion has two encoders, so this comparison includes a capacity difference.

| Site | Frames | Camera IoU | LiDAR IoU | Fusion IoU |
| --- | ---: | ---: | ---: | ---: |
| Campus | 760 | 61.11% | 19.88% | 61.20% |
| Putzbrunn | 329 | 73.28% | 46.78% | 77.03% |
| Solalinden | 560 | 81.17% | 61.77% | 80.11% |

[Per-seed confusion counts](../results/m123/perception.csv) · [Per recording](../results/m123/per_recording.csv) · [Selected epochs](../results/m123/checkpoints.csv) · [All 206 training epochs](../results/m123/validation_epochs.csv)

## M4 and M4.1 · Does temporal context help?

The ROS inventory produced 2,034 candidate windows from 71 bags. It includes 541 location-review candidates. Of 285 training and 931 validation candidates, 113 training and 484 validation windows survived the sensor and timing checks. These are **validation findings**. The 110 usable M4 test windows have no reported test score here.

| Model | Validation gravel IoU | Interpretation |
| --- | ---: | --- |
| M3 raw endpoint | 68.899% | Frozen single-frame output |
| M4 temporal mean | 67.317% | Averaging alone lost accuracy |
| M4 GRU | 69.704% | Recurrent baseline |
| M4 Transformer | 69.598% | Unaligned history |
| M4.1 visibility-matched Transformer | 69.709% | Same visibility mask without warping |
| M4.1 aligned Transformer | 69.713% | Gain of only 0.0039 pp over the matched control |
| M4.1 aligned GRU | 69.730% | Similar performance |
| M4.1 current-frame MLP | **69.825%** | Strongest score in this comparison |

Alignment reduced mean RGB discrepancy from 7.17 to 3.64 on supported validation pairs. Repeating the current frame scored 69.720% IoU. The study found little evidence that the Transformer used history to improve gravel segmentation. The subsequent friction study used errors from the simpler current-frame model.

[Window counts](../results/m4/windows.csv) · [M4 scores](../results/m4/validation_summary.csv) · [Alignment](../results/m41/alignment_summary.csv) · [All 13 M4.1 comparisons](../results/m41/validation_percent.csv)

## M5–M6.3 · Grip prediction 500 ms before gravel

Lower mean absolute error (MAE) is better. The outcome is a simulated friction coefficient. The first four comparisons use standard conditions. M6.3 weights four material conditions equally. Intervals are paired by simulated road or route.

| Stage | Reference | Evaluation sample | Change in MAE with 95% interval |
| --- | --- | --- | ---: |
| [M5 residual](../results/m5/gravel_500ms.csv) | Direct prediction | 294 entries, 160 roads | +0.000085 [−0.000566, +0.000744] |
| [M6 similarity](../results/m6/primary.csv) | Matched no memory | 915 entries, 512 roads | −0.000021 [−0.000143, +0.000101] |
| [M6.1 location](../results/m61/reported.csv) | Matched no memory | 933 entries, 512 roads | −0.000230 [−0.000703, +0.000228] |
| [M6.2 terrain and location](../results/m62/reported.csv) | Matched no memory | 1,858 entries, 1,024 roads | −0.005156 [−0.006629, −0.003679] |
| [M6.3 adaptive weight](../results/m63/primary.csv) | Tuned fixed weight | 3,795 entries, 2,048 roads | −0.000243 [−0.000424, −0.000064] |

**What changed.** M5 beat a simple terrain lookup, but the direct regression comparison remained unresolved. Location-only memory often retrieved asphalt near boundaries. In M6.2, terrain filtering raised the gravel share of matched records from 57.50% to 99.96%, with coverage falling from 93.00% to 82.45%. MAE fell from 0.081512 to 0.076356. Replacing the material reversed the benefit and increased MAE by 0.003419. [Retrieval breakdown](../results/m62/retrieval_500ms.csv)

**How much did adaptation add?** M6.3 scored 0.075564 versus 0.079004 with no memory and 0.075806 with a tuned fixed weight. The relative gains were 4.35% and 0.32%. Most of the gain was already present with fixed weighting. [Memory report](../results/m63/) · [Scenario results](../results/m63/conditions.csv)

## M7 · First closed-loop braking comparison

Across 1,247 loose-gravel entries on 1,012 simulated roads, the first preview controller stopped **1.654 cm farther** than reactive ABS (95% interval +1.085 to +2.213 cm). Mean peak slip fell from 62.1% to 48.8%. This early result is why the later studies measured distance and slip separately.

[Controller outputs](../results/m7/reported.csv) · [Paired comparisons](../results/m7/reported_paired.csv) · [Protocol](protocols/m7.md)

## M7.1 · Same controller, different sensors

The same M6.3 estimator and brake controller processed 1,212 eligible entries on 1,012 roads. Fusion shortened the simulated stop by 0.430 cm versus camera only (97.5% interval −0.853 to −0.051 cm). Fusion versus LiDAR was unresolved at −0.043 cm [−0.807, +0.712]. On standard gravel the alert rate rose from 77.64% with RGB to 81.60% with fusion. Asphalt false alerts also rose, from 5.19% to 6.51%.

[Sensor report](../results/m71/) · [Two planned tests](../results/m71/primary.csv) · [Timing and coverage](../results/m71/coverage.csv)

## M7.2 The patent-inspired comparison

[Audi AG patent DE102024112641B3](https://patents.google.com/patent/DE102024112641B3/en#claims) describes relating a prior observation of a road section to a later sensed condition to infer conditions ahead. This experiment used an independent ridge regression with same-drive observations and delayed grip proxies. The algorithm, features and timing were project choices. Audi supplied no code, calibrations, measurements or production benchmark.

All five systems used the same pedal request and wheel-slip controller on 1,242 simulated entries across 1,047 roads. Predictive variants used the same fusion observations.

| Method | Grip MAE at 5 m | Mean stop | Peak slip | Time over 30% slip |
| --- | ---: | ---: | ---: | ---: |
| Reactive ABS | — | 12.1615 m | 63.96% | 124.67 ms |
| Audi-inspired reference | 0.11746 | 12.1537 m | 57.10% | 110.00 ms |
| No previous visits | 0.10868 | 12.1529 m | 56.57% | 108.13 ms |
| Fixed memory | 0.10635 | 12.1527 m | 56.32% | 107.06 ms |
| Adaptive M6.3 | 0.10570 | 12.1527 m | 56.32% | 107.11 ms |

Compared with the independent reference, adaptive M6.3 had **10.01% lower grip MAE** and **0.774 pp lower peak slip**. The paired distance change was −0.103 cm [−0.323, +0.107] at 97.5%, leaving the direction unresolved. Versus reactive ABS, distance changed by −0.886 cm [−1.698, −0.104]. The independent comparison changes both predictor design and access to history. The no-previous-visits control better isolates the effect of memory. Its distance difference was also unresolved.

[Reported means](../results/m72/reported.csv) · [Paired intervals](../results/m72/reported_paired.csv) · [Diagnostics](../results/m72/reported_diagnostics.csv) · [Reference design](protocols/m72.md)

## M7.3 · What limits the benefit?

| Change from the regular 5 m preview | Mean change in distance | Adjusted interval |
| --- | ---: | ---: |
| Supply perfect grip on existing alerts | +1.571 cm | [+0.945, +2.183] |
| Supply perfect detection and location | −0.975 cm | [−2.093, +0.189] |
| Supply both | −3.104 cm | [−4.234, −1.898] |
| Shorten preview to 2 m | −1.762 cm | [−2.906, −0.603] |
| Extend preview to 10 m | −0.243 cm | [−1.540, +1.015] |

The first three rows are diagnostics with privileged information. A perfect grip value on a mistimed alert could make a stop worse. The fourth test family changed brake dynamics. Adding 20 ms of delay changed the preview-minus-ABS gap by −1.965 cm relative to the nominal gap. This is a difference between two paired gaps. It does not imply that a slower brake shortens a stop.

[All nine contrasts](../results/m73/reported.csv) · [Exploratory outcomes vs ABS](../results/m73/reported_vs_abs.csv) · [Diagnostic design](protocols/m73.md)

## M7.4 · Final uncertainty-aware policy

The primary evaluation covered 1,244 eligible transitions across 1,044 simulated roads. Both the selection rule and risk penalty were frozen on other roads. Each percentage below gives equal weight to qualifying roads.

| Controller | Mean stop | Mean peak slip | Time over 30% slip | Over 10 cm beyond ABS |
| --- | ---: | ---: | ---: | ---: |
| Reactive ABS | 12.2169 m | 62.54% | 121.84 ms | Reference |
| Original 5 m preview | 12.2087 m | 54.88% | 106.13 ms | 11.24% |
| 2 m preview | 12.1943 m | 62.09% | 122.58 ms | 1.57% |
| 10 m preview | 12.2162 m | 55.32% | 107.42 ms | 13.82% |
| Best fixed setting | 12.2073 m | 55.32% | 105.48 ms | 7.72% |
| Adaptive, penalty off | 12.1969 m | 55.55% | 108.84 ms | 8.26% |
| Fixed setting with risk | 12.2064 m | 56.37% | 108.43 ms | 6.07% |
| Adaptive, penalty on | **12.1913 m** | **56.67%** | **111.54 ms** | **4.72%** |

The risk penalty reduced the setback rate **3.535 pp** relative to the same adaptive policy with the penalty off. That is a 42.8% relative reduction. The original 5 m preview is a different baseline, against which the rate fell 6.520 pp. No claim about crash probability follows from this threshold.

The difference in mean stopping distance versus the 2 m preview was −0.297 cm [−1.148, +0.551] with an exploratory 95% interval. The 2 m policy had fewer setbacks, while M7.4 had lower peak slip. The original 5 m policy also had lower peak slip than M7.4.

![Controller comparisons, with 95% exploratory road intervals](../results/m74/comparison.svg)

### Where the final policy is vulnerable

- **Boundary timing.** Shifting the estimated edge 0.75 m earlier or later changed the mean advantage over ABS to 4.918 or 0.882 cm. Independent sensor draws reduced the advantage to 0.995 cm.
- **Calibration.** Among selected corrections in the standard scenario, predicted setback probability averaged 4.25% and observed incidence was 5.66%. This subset differs from the 4.72% road-weighted rate across all conditions and fallbacks.
- **False interventions.** A correction was applied on 9.8% of asphalt-only replays. The policy also retained a 2.762 cm mean advantage over reactive ABS with no previous visit. The results cannot attribute the full braking benefit to memory.
- **Generalization.** The 99% intervals describe road sampling within one simulator and one speed. They omit additional sensor datasets, changes in vehicle model and model refitting. No production ABS or real braking test was performed.

[Five planned tests](../results/m74/primary.csv) · [All comparisons](../results/m74/paired.csv) · [Sensitivity figure](../results/m74/sensitivity.svg) · [Calibration](../results/m74/calibration.csv) · [Road scores](../results/m74/by_road.csv) · [Verification](../results/m74/verification.json)
