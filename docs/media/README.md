# Predictive braking on loose gravel

[Replay the 42-second demo](https://github.com/aryanchauhan3800/predictive-abs-gravel/raw/main/docs/media/braking.webp) · [Download the 1080p MP4](https://github.com/aryanchauhan3800/predictive-abs-gravel/raw/main/docs/media/braking.mp4) · [Return to the study](../../README.md)

The video is silent. The illustrations show how information flows from terrain recognition to a simulated brake controller. The moving cars show two runs of the same simulated vehicle on the same road.

## Video transcript

| Time | What happens |
| --- | --- |
| 0:00 | A car approaches gravel. At 36 km/h it covers five metres in half a second. Can that much warning help an anti-lock braking system limit wheel slip? |
| 0:05 | On 1,649 real GOOSE test frames, the camera identified 85.58% of gravel pixels, LiDAR identified 62.05%, and fusion identified 88.46%. Adding LiDAR to the camera reduced gravel precision from 84.80% to 82.55%. [Segmentation results](../../results/m123/summary.csv) |
| 0:11 | M7.4 considers two correction strengths at three possible times before predicted contact. It weighs stopping distance, wheel slip and the risk of an unusually long stop. It can also leave reactive ABS in control. |
| 0:17 | In a quarter-speed replay, the front axle starts three metres from gravel. The blue car uses reactive ABS. The green car uses M7.4 with a gentle correction scheduled 15 ms before predicted contact. In this example the blue car stops in 11.73 m with 36.5% peak wheel slip. The green car stops in 11.66 m with 28.1% peak slip. |
| 0:29 | Over 1,244 eligible gravel entries on 1,044 simulated roads, M7.4 shortened the mean stop by 2.56 cm (0.21%) and lowered mean peak wheel slip by 5.87 percentage points versus reactive ABS. [Planned tests](../../results/m74/primary.csv) |
| 0:35 | A large setback means stopping more than 10 cm beyond the matched reactive ABS stop. Turning on the M7.4 risk penalty reduced the rate of these setbacks from 8.26% to 4.72%, a relative reduction of 42.8%. It also increased mean peak slip by 1.12 percentage points versus the same controller with the penalty disabled. [Controller means](../../results/m74/means.csv) |

## Where the replay comes from

The example is the first standard-condition entry in the first sensor replay where M7.4 applied an adjustment before front-axle contact. Selection used timing alone. The example illustrates a decision and carries no extra weight in the study.

The [M7.4 archive](../../results/m74/goose_m74_backup.zip) stores this event in `goose_m74/block_000.npz`, row 3, replay 0, using zero-based indices. The simulated road identifier is 6 and the entry is at 43 m. The inputs, decisions and reference results are in `x_standard`, `d_standard` and `y_standard`. The method indices are 0 for reactive ABS and 7 for M7.4.

The replay uses the [C++ vehicle model](../../src/plant.cpp) with trace output at every 0.25 ms integration step. All 14 outputs for each controller matched the archived results within a numerical tolerance of 10⁻⁹. The estimated gravel edge was 3.021 m ahead. The controller issued its first adjustment at 310 ms, and the front axle reached gravel at 315.5 ms. The 15 ms setting uses predicted contact, so the actual lead was 5.5 ms.

The chart shows the largest slip across the four wheels. It ends at 1 m/s, where the model switches to a shared low-speed stopping approximation. The opening car illustration is schematic. GOOSE camera and LiDAR recordings supplied terrain recognition scores and a model of perception errors. All grip and braking results come from simulation.

[GOOSE data and attribution](../../data/README.md) · [Analysis and assumptions](../methods.md) · [Verify the results](../reproduce.md)
