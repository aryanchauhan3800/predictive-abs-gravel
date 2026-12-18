# M7.1 · Does a second sensor change the stop?

**Adding LiDAR to the camera shortened the simulated stop by 4.3 mm on average.** This is a small change over about 12.26 m. The comparison with LiDAR alone and the extra comparison with reactive ABS both leave the direction uncertain.

All 16 blocks finished. Of the 2,048 simulated roads, 1,012 contained at least one eligible loose-gravel transition. The analysis covers 1,212 such entries at 36 km/h.

## Stopping distance on simulated loose gravel

All three sensor systems use the same M6.3 estimator and M7 controller. Each row uses the same brake requests and surface conditions. Reactive ABS has no preview. Negative differences mean fusion stopped sooner.

**Fusion versus camera** changed the average stop by -0.430 cm (97.5% paired interval -0.853 to -0.051 cm). This favors fusion in the simulation.

**Fusion versus LiDAR** changed the average stop by -0.043 cm (97.5% paired interval -0.807 to +0.712 cm). The interval includes zero, so the direction is unresolved.

| Method | Stop (m) | Time (s) | Mean peak slip | Slip above 30% (ms) | Slip at least 95% (ms) |
|:---|---:|---:|---:|---:|---:|
| Reactive ABS | 12.2613 | 2.5081 | 62.36% | 121.1 | 5.8 |
| Camera | 12.2620 | 2.5085 | 55.19% | 105.2 | 3.3 |
| LiDAR | 12.2581 | 2.5080 | 57.93% | 112.5 | 4.3 |
| Camera + LiDAR | 12.2577 | 2.5080 | 54.98% | 104.7 | 3.1 |

Peak slip is the maximum across wheels during a stop, averaged across the study. Time above a threshold counts any wheel. A shorter stop and less wheel slip are separate outcomes.

Compared with reactive ABS, fusion reduced mean peak wheel slip by 7.38 percentage points (exploratory 95% interval 6.59 to 8.24 points). Camera alone achieved almost the same reduction. The difference between fusion and camera was only 0.22 points, with an interval that includes zero.

Fusion stopped 3.57 mm sooner on average than reactive ABS. The exploratory 95% interval ranges from 10.43 mm sooner to 3.49 mm farther. In the standard material case, 12.13% of entry and model seed combinations stopped over 10 cm farther than ABS. A small average hides larger changes in individual stops.

## When did the brakes actually respond?

For the standard material case, the first two columns cover all qualifying entries and segmentation seeds. The last column covers separate asphalt-only stops. An alert can occur too late to adjust the brakes before contact.

| Sensor | Gravel alert | Adjusted before contact | False alert on asphalt |
|:---|---:|---:|---:|
| Camera | 77.64% | 49.06% | 5.19% |
| LiDAR | 57.21% | 32.23% | 4.75% |
| Camera + LiDAR | 81.60% | 52.86% | 6.51% |

Fusion issued more gravel alerts than the camera alone. It also raised more false alerts on asphalt. A useful follow-up would be to compare the two systems at the same false-alert rate, with thresholds chosen on separate validation data.

## What the real images show

These results use the same 1,649 held-out GOOSE frames from seven recordings. Recall measures the fraction of gravel pixels found. Precision measures the fraction of predicted gravel pixels that were actually gravel.

| Model | Recall | Precision | Gravel IoU | Gravel F1 |
|:---|---:|---:|---:|---:|
| Camera | 85.58% | 84.80% | 74.18% | 85.17% |
| LiDAR | 62.05% | 62.74% | 45.08% | 62.13% |
| Camera + LiDAR | 88.46% | 82.55% | 74.52% | 85.40% |

## Checks and limits

The model outputs come from real camera and LiDAR data. The simulation resamples patches to generate approaches. Road timing, friction, tire response and braking are synthetic. The paired intervals describe variation across simulated roads with these models and assumptions. They cannot establish a benefit in a real vehicle.

The primary results weight four material conditions equally and average repeat entries within a road. Both primary comparisons use 5,000 paired road resamples and 97.5% intervals to account for two comparisons. Secondary outcomes are exploratory.

The following checks use standard loose gravel. The half-step column measures how the fusion difference changed when the simulation time step was halved. Changes comparable to the effect itself deserve caution.

| Fusion vs | Change (cm) | Half-step shift (cm) | Over 10 cm longer | Over 10 cm shorter |
|:---|---:|---:|---:|---:|
| Camera | -0.382 | -0.022 | 3.27% | 3.93% |
| LiDAR | -0.030 | +0.007 | 9.43% | 8.69% |
| Reactive ABS | -0.346 | -0.015 | 12.13% | 9.68% |

The next table shows the average stopping difference in centimetres for each set of trained segmentation models. The same simulated roads appear in each row. A negative value means fusion stopped sooner.

| Seed | Fusion vs camera | Fusion vs LiDAR | Fusion vs ABS |
|:---|---:|---:|---:|
| 42 | -0.410 | -0.592 | -0.499 |
| 43 | -0.667 | -0.218 | -0.435 |
| 44 | -0.214 | +0.681 | -0.138 |

The archive passed its integrity checks. The stopping means and intervals were independently recalculated from the event arrays. All missed alerts matched reactive ABS.

[Scenario figure](fusion_stops.svg) · [Primary comparisons](primary.csv) · [All paired outcomes](paired.csv)
