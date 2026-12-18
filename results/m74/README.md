# M7.4 · Uncertainty-aware preview braking on simulated loose gravel

## Main finding

At 36 km/h, the uncertainty-aware controller shortened the average simulated stop by 2.56 cm (0.21%) and reduced peak wheel slip by 5.87 percentage points compared with reactive ABS. The clearest evidence for the risk penalty came from disabling it while keeping all other controller components fixed. Enabling the penalty reduced the rate of stops exceeding the matched ABS distance by more than 10 cm from 8.26% to 4.72%, a relative reduction of 42.8%. Peak slip increased by 1.12 percentage points relative to this same controller with the penalty disabled.

## Planned results

The final set contained 2,048 held-out simulated roads. Of these, 1,044 contained 1,244 eligible entries from asphalt onto loose gravel. All eligible entries counted, including misses and fallbacks. The controller used a penalty of 16 selected on separate validation roads. One fixed policy served all evaluation conditions.

| Outcome | Comparator | M7.4 minus comparator | 99% paired interval |
| --- | --- | ---: | ---: |
| Mean stopping distance | Reactive ABS | −2.555 cm | [−3.441, −1.738] |
| Peak slip | Reactive ABS | −5.870 pp | [−6.882, −4.911] |
| Mean stopping distance | Original 5 m preview | −1.735 cm | [−2.146, −1.305] |
| Stops exceeding ABS by more than 10 cm | Original 5 m preview | −6.520 pp | [−8.352, −4.720] |
| Stops exceeding ABS by more than 10 cm | Risk penalty disabled | −3.535 pp | [−4.792, −2.431] |

Here pp means percentage points. The analysis averaged observations within each road across entries, three vision replays and four equally weighted material conditions. It then weighted the eligible roads equally. All five intervals exclude zero. The five 99% intervals use 10,000 paired bootstrap draws of whole roads with a Bonferroni adjustment for the planned family. They capture road sampling for this fitted policy and simulator.

## How the risk penalty changed decisions

A descriptive comparison of the stored decisions with the risk penalty enabled and disabled shows that the controller chose a different timing or gain on 27.40% of approaches and switched to ABS alone on an additional 0.22%. Decisions stayed the same on 72.38%. The lower correction gain was selected on 31.71% of all approaches with the penalty, compared with 8.66% without it. Percentages use the same road weights as the main results.

Of the 3.535 percentage point net reduction in longer stops, 3.487 points came from cases in which timing or gain changed and 0.048 points came from additional fallbacks. This post hoc breakdown describes the recorded decisions. It was outside the five planned comparisons.

## Trade-offs and limits

- The 2 m preview had a lower longer-stop rate (1.57% versus 4.72%). Its mean stopping distance was close to M7.4's. The exploratory difference of −0.297 cm had a 95% interval of [−1.148, +0.551] cm. M7.4 reduced peak slip by 5.417 points relative to that preview.
- Compared with the original 5 m preview, M7.4 reduced the longer-stop rate from 11.24% to 4.72% while increasing peak slip from 54.88% to 56.67%. The original preview used the same grip predictor.
- Under standard conditions, the average predicted longer-stop risk among selected corrections was 4.25%, while the observed rate was 5.66%. These numbers describe selected corrections, a different population from the main road-weighted analysis. The controller also applied a correction on 9.8% of asphalt-only replays.
- Simulated early and late edge estimates shifted the mean advantage over ABS to 4.92 cm and 0.88 cm, respectively. In the no-prior-visit case, M7.4 retained a 2.76 cm advantage over ABS. These comparisons do not isolate a benefit from memory itself.
- GOOSE contributed terrain prediction errors. Friction, vehicle response, repeated visits and braking were simulated. The controller was fitted and evaluated with the same vehicle model. The study provides no real-vehicle safety evidence or comparison with manufacturer software.

## Reproducibility

The [original backup](goose_m74_backup.zip) includes the locked policy, simulator, protocol, tables, charts and numeric blocks. The [verification script](verify_results.py) checked 43 file digests against the run inventory and independently recalculated all five estimates and paired intervals from the stored stops without running another experiment. See [verification results](verification.json), [planned comparisons](primary.csv), [controller means](means.csv), [paired exploratory comparisons](paired.csv) and [risk diagnostics](risk.csv).
