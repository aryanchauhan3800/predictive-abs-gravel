# M6.3 | Can a vehicle tell when to trust its memory?

At half a second before reaching gravel, adaptive memory reduced mean absolute friction prediction error by **4.35% versus no memory** and **0.32% versus a tuned fixed memory weight**. Most of the gain was already available with a constant weight. The simulator also exposed a cost when old information became misleading.

## Main result

The held-out test contained 3,795 asphalt-to-gravel entries on 2,048 simulated roads. Each road received equal weight. Standard, stable, independent and replaced material received equal weight within each road. These frequencies are experimental choices. They do not estimate how often each condition occurs in traffic.

| Predictor | Mean absolute error | M6.3 minus predictor | 95% paired road interval |
|---|---:|---:|---:|
| No memory | 0.079004 | −0.003440 | [−0.004112, −0.002778] |
| M6.2 terrain memory | 0.075927 | −0.000363 | [−0.000609, −0.000116] |
| Tuned fixed weight, primary comparison | 0.075806 | −0.000243 | [−0.000424, −0.000064] |
| Adaptive weight without error history | 0.075758 | −0.000194 | [−0.000303, −0.000083] |
| M6.3 adaptive weight | **0.075564** | — | — |

Negative differences mean M6.3 had lower error. Differences were calculated before rounding. The model used a predicted surface and location to retrieve earlier simulated observations. The adaptive weight controlled how much to trust that memory.

## Does the advantage grow during a drive?

The first entry is the first asphalt-to-gravel transition **during the current drive**. Previous drives on that road can still provide memory. A repeat entry is a later transition during the current drive. It may involve another gravel patch.

| Entry group | Entries | Roads | Reduction vs no memory | Reduction vs fixed weight | Difference vs fixed weight with 95% interval |
|---|---:|---:|---:|---:|---:|
| First | 2,048 | 2,048 | 4.05% | 0.15% | −0.000113 [−0.000332, +0.000104] |
| Later | 1,747 | 1,424 | 4.32% | 0.67% | −0.000516 [−0.000810, −0.000248] |

The later entries show an advantage over fixed weighting. The first-entry interval includes zero. To test whether the advantage itself increased, we compared first and later entries on the same 1,424 roads. The difference in the advantage, expressed as later minus first for adaptive error minus fixed error, was −0.000332 [−0.000726, +0.000042]. This interval includes zero. The evidence is insufficient to say that adaptive memory improves more on later entries.

## What fails?

| Material condition | Error change vs no memory | Error change vs fixed weight |
|---|---:|---:|
| Standard | 6.06% lower | 0.20% lower |
| Stable across visits | 15.97% lower | 1.30% higher |
| Independent across visits | 1.92% higher | 1.02% lower |
| Replaced material | 2.69% higher | 1.03% lower |

When material was replaced, adaptation reduced the cost of trusting stale memory, but the no-memory model still had lower error. The next useful experiment is a fallback that can ignore unreliable memory. Choose its rule using development roads, then evaluate on untouched roads. Report both failures on changed surfaces and any lost benefit on stable surfaces. Include how often the model overestimates grip.

## Scope and verification

These are simulated friction forecasts. GOOSE provided aggregate perception error information. The test used synthetic terrain transitions, vehicle feedback, previous drives and friction targets. The study does not establish real-world friction accuracy, ABS performance or shorter stopping distances.

The primary comparison was specified in the notebook. Subgroup comparisons and the extra same-road contrast are exploratory, with no correction for multiple comparisons. The evaluator averages absolute errors over three model seeds and entries within each road and then averages conditions. It resamples roads together across methods 5,000 times. The intervals describe variability across simulated roads for these fitted models.

[Primary results](primary.csv) · [Conditions](conditions.csv) · [First and later visits](first_vs_repeat.csv)
