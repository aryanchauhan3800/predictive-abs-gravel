# How M7.4 compares with published braking research

**The closest gravel study is Šabanovič et al. (2020). The closest experimental study of a sudden drop in grip is Tavolo et al. (2024).** Both establish prior work on preview braking. The clearest contribution to report from M7.4 is the controlled test of whether penalizing the chance of a longer stop changes braking outcomes.

M7.4 directly compared controllers implemented in the project simulator. The six papers below used other vehicles, models, baselines or outcomes. Their results provide context only. None of their controllers was reproduced in the M7.4 experiment.

## What the six papers tell us

| Study | Published result | Comparison with M7.4 |
| --- | --- | --- |
| [Šabanovič et al., Sensors, 2020](https://www.mdpi.com/1424-8220/20/3/612) · Tables 5–6 | At 50 km/h, matching the slip target to the surface reduced simulated stopping distance from 22.53 to 21.83 m on dry gravel and from 34.68 to 30.05 m on wet gravel. The authors report 3% and 13% reductions. They examined incorrect classifications separately. | M7.4 starts braking on asphalt 1–4 m before loose gravel at 36 km/h. Its 0.21% mean reduction includes incorrect or missed alerts and ABS fallbacks. The larger published percentages describe different tests. |
| [Tavolo et al., IEEE Transactions on Industrial Electronics, 2024](https://iris.polito.it/retrieve/handle/11583/2990438/20186e3a-50c0-4aff-939b-486864a6688c/On_Antilock_Braking_Systems_With_Road_Preview_Through_Nonlinear_Model_Predictive_Control.pdf) · Section V, Figs. 14–17 | In a prototype EV at about 40 km/h, a front-axle preview controller that accounted for brake delay suppressed the wheel-slip spike as the vehicle crossed onto a slippery surface. | Both studies address an abrupt grip drop. The EV study provides physical evidence on wet plastic boards. M7.4 measures a 5.87 percentage point reduction in simulated peak slip against its own reactive ABS. |
| [Vivekanandan and Rajeswari, Measurement, 2026](https://doi.org/10.1016/j.measurement.2026.121724) · Abstract | In 1,000 simulated trials, a neural-network and fuzzy-control system with active suspension reduced the probability of slip failure from 38% with PID control to 9%. The authors also report hardware-in-the-loop testing. | M7.4 measures how often a stop exceeds matched ABS distance by more than 10 cm. A slip failure and a distance exceedance are different events, even when both are expressed as probabilities. |
| [Nakahara et al., Control Theory and Technology, 2022](https://link.springer.com/article/10.1007/s11768-022-00090-2) · Fig. 9e | In a simulated heavy vehicle braking through a turn with different grip on the left and right, stochastic predictive control stopped in 71.8 m versus 72.2 m for conventional predictive control. | Their controller accounts for brake pressure and road uncertainty using probabilistic constraints. M7.4 assigns a cost to a predicted distance exceedance when selecting timing and gain. Its penalty imposes no hard bound on that probability. |
| [Bhandari, Patil and Singh, Transportation Research Part C, 2012](https://doi.org/10.1016/j.trc.2011.09.004) · Abstract | A high-speed half-car simulation reported over 3% shorter stops on each tested surface with surface prediction. | Surface identification for ABS has a long history. M7.4 holds its grip predictor fixed in the risk comparison, which isolates the effect of the decision rule. |
| [Forkenbrock, Flick and Garrott, SAE 1999-01-1287](https://www.nhtsa.gov/sites/nhtsa.gov/files/sae1999-01-1287.pdf) · Abstract and Fig. 9 | Across nine vehicles, ABS-enabled stops on loose gravel were 27.2% longer on average than ABS-disabled stops. The authors discuss how locked tires can push gravel ahead of them and how steering control affects the trade-off. | Both M7.4 and its reactive reference retain ABS. The simulator omits gravel displacement, tire sinkage and steering. The track result identifies an important limit on generalizing the simulation. |

## What the project measured directly

The test included 1,244 eligible asphalt-to-gravel entries on 1,044 held-out simulated roads. The analysis gave each road equal weight across four material conditions and three replays of terrain predictions. GOOSE supplied recorded terrain prediction errors. Grip, earlier visits, vehicle response and stopping distances were simulated.

| Comparison | Reference → M7.4 | Paired change with 99% interval |
| --- | --- | --- |
| Mean stop versus reactive ABS | 12.2169 → 12.1913 m | −2.555 cm [−3.441, −1.738] |
| Peak slip versus reactive ABS | 62.54% → 56.67% | −5.870 percentage points [−6.882, −4.911] |
| Mean stop versus original 5 m preview | 12.2087 → 12.1913 m | −1.735 cm [−2.146, −1.305] |
| Stops over 10 cm beyond ABS versus original 5 m preview | 11.24% → 4.72% | −6.520 percentage points [−8.352, −4.720] |
| Stops over 10 cm beyond ABS versus the same controller with its risk penalty disabled | 8.26% → 4.72% | −3.535 percentage points [−4.792, −2.431] |

Changes use unrounded data. The intervals use 10,000 paired whole-road bootstrap draws adjusted for five planned comparisons. They describe road sampling with the fitted policy and vehicle model held fixed. See the [protocol](protocols/m74.md), [controller means](../results/m74/means.csv), [planned tests](../results/m74/primary.csv) and [exploratory comparisons](../results/m74/paired.csv).

**What the 42.8% means.** Enabling the risk penalty reduced the frequency of stops more than 10 cm beyond matched ABS by 42.8% relative to the same controller with the penalty disabled. The 10 cm threshold was a study choice. The mean distance improvement against reactive ABS was **0.21%**. Neither number measures crash risk.

**Trade-offs.** Enabling the penalty also raised peak slip by 1.12 percentage points versus leaving it off. A simple 2 m preview had fewer stops over the threshold than M7.4 (1.57% versus 4.72%). Its mean stopping distance was statistically unresolved relative to M7.4 (M7.4 minus 2 m, −0.297 cm, exploratory 95% interval [−1.148, +0.551]). M7.4 reduced peak slip by 5.42 percentage points versus that 2 m preview. Among selected corrections in standard conditions, predicted exceedance risk averaged 4.25% and observed risk was 5.66% ([risk diagnostics](../results/m74/risk.csv)).

## Suggested discussion paragraph

Prior work has examined the dependence of preview braking on surface classification [Šabanovič et al., 2020](https://doi.org/10.3390/s20030612) and actuator timing [Tavolo et al., 2024](https://doi.org/10.1109/TIE.2023.3314917). We studied whether a controller could use uncertain terrain information to reduce the frequency of stops exceeding a matched reactive ABS stop by more than 10 cm. On held-out simulated asphalt-to-gravel transitions at 36 km/h, enabling a penalty for this outcome reduced its frequency from 8.26% to 4.72%, while increasing peak slip by 1.12 percentage points relative to the same controller without the penalty. Relative to reactive ABS, the complete system shortened the mean stop by 2.56 cm and reduced peak slip by 5.87 percentage points. These results show a trade-off between stopping distance and slip within one vehicle model. Independent validation is needed to establish how the trade-off changes on deformable gravel.

[BibTeX for the six papers](references.bib) · [Full project results](../results/m74/README.md)
