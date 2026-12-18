# Result inventory and provenance

[Read the experiment ledger](../docs/results.md) · [Verify the final run](../docs/reproduce.md)

The files distinguish original exports from summaries transcribed at the displayed precision. Filenames starting with **reported** identify transcriptions of completed notebook outputs. For these runs, the original event arrays were unavailable for reanalysis. A rounded point estimate may differ slightly from subtracting rounded means.

| Stage | Evidence included |
| --- | --- |
| [M1–M3](m123/) | Full validation history, its flattened epoch table, selected model digests, frame identifiers and per-seed and per-recording segmentation metrics. Perception scores were remeasured in M7.1 on the same project holdout. The training split was reconstructed and its digest matched the original evaluation code. |
| [M4](m4/) · [M4.1](m41/) | Exported validation tables, temporal windows, coverage and alignment checks. Neither stage supplies a new held-out test claim. |
| [M5](m5/) · [M6](m6/) | Exported model comparisons, training selection and scenario tables |
| [M6.1](m61/) · [M6.2](m62/) | Exported retrieval audits and reported 500 ms comparisons |
| [M6.3](m63/) | Saved route, seed, condition, memory weight and model-selection tables, with a first-versus-later-entry analysis |
| [M7](m7/) | Reported controller means and matched changes |
| [M7.1](m71/) | Exported sensor comparison, coverage, tails, individual roads and seed estimates |
| [M7.2](m72/) | Reported means, paired intervals and numerical checks for the patent-inspired experiment |
| [M7.3](m73/) | Reported adjusted contrasts and exploratory slip and distance changes |
| [M7.4](m74/) | Final archive with 43 inventoried files, numeric blocks, original source, fitted policy, intervals and independent verification |

## Using the CSVs

- M1–M3 raw score fields are fractions. The [summary](m123/summary.csv) converts them to percentages and reports the sample standard deviation across seeds. The [site table](../docs/results.md) uses rounded notebook output.
- The M4.1 [validation table](m41/validation_percent.csv) uses percentages. The [raw summary](m41/summary.csv) uses fractions.
- M5–M6.3 MAE uses the dimensionless simulated friction scale. A negative paired change favours the named method.
- The M7 series uses metres for absolute stopping distance. Difference tables use the unit in their field name or metric column. Multiply a change in metres by 100 to express it in centimetres.
- In M7.4, `M63` denotes the original fixed 5 m preview adjustment with the M6.3 forecaster. `risk_off` retains adaptive decision-making with the penalty set to zero. `M74` uses the selected penalty.
- The main M7.4 rows use `balanced`. The [risk table](m74/risk.csv) also contains conditional statistics across individual entry–seed pairs. Its selected-correction rates have a different denominator from the main road-weighted results.

A new simulated road does not create a new sensor recording. Reusing the same GOOSE predictions limits inference about unseen real roads.
