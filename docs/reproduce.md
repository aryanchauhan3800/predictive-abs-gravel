# Reproduce or inspect the study

[Overview](../README.md) · [Experiments and results](results.md) · [Data](../data/) · [Run inventory](../results/)

Choose a path based on the question you want to check. The final braking study is self-contained. Recreating the original perception training requires the source data and substantially more storage.

| Goal | Requirements | Start here |
| --- | --- | --- |
| Verify recorded scores | Python 3.11 or 3.12, NumPy | [Verification script](../tools/verify.py) |
| Test wheel dynamics and timing | NumPy and a C++17 compiler | [Checks](../tools/check_dynamics.py) |
| Run the final experiment | Kaggle CPU with Internet off, or a local C++17 toolchain | [M7.4 notebook](../notebooks/m74-uncertainty-aware-braking.ipynb) |
| Explore earlier simulations | See the notebook index below | [Notebooks](../notebooks/) |
| Rebuild real perception models | GOOSE archive parts, Kaggle GPU workers, pretrained weights | [Sensor inputs](#preparing-the-sensor-inputs) |

## 1. Verify the recorded run

Run from the repository root in a clean virtual environment. The requirements file covers the standalone final simulation and score checks. Earlier notebooks use their own Kaggle runtimes.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify.py
```

This checks the project split, selected epochs and gravel scores from confusion counts. It recomputes the M7.2 percentage from the rounded means. For M7.4, it compares the public CSVs, plots and source against the original archive, checks 43 file digests and recomputes all five planned comparisons from 16 evaluation blocks. The bootstrap uses 10,000 paired draws. The script writes only to a temporary directory. Keep Python assertions enabled.

The expected final message is `M7.4 OK | 43 file digests, 1,244 entries, five paired road intervals`. The [original verification record](../results/m74/verification.json) includes full-precision estimates and the archive SHA-256. Separate [provenance notes](../results/) identify earlier outcomes that have only reported summary data.

Optional checks compile the model in a temporary folder and exercise the original timing, hidden-information, risk, action and fallback tests. The figure generator regenerates the README chart from the balanced means.

```bash
python tools/check_dynamics.py
python tools/figure.py
```

## 2. Recreate M7.4

**Kaggle.** Import [m74-uncertainty-aware-braking.ipynb](../notebooks/m74-uncertainty-aware-braking.ipynb). Select CPU, leave Internet off and choose **Save Version → Save & Run All**. The worker compiles the C++17 model locally. There are no required Kaggle datasets, secrets or earlier notebooks for this stage. A successful run prints `COMPLETE`. Keep the generated `goose_m74_backup.zip`. A partial archive can be attached to a later session with a compatible configuration.

**Local execution.** These commands run the same worker with an isolated output directory. Run them from the repository root with the virtual environment active. A compatible g++, clang++ or c++ must be on the search path.

```bash
mkdir -p work/goose_m74 work/inputs
cp src/experiment.py work/goose_m74/experiment.py
cp docs/protocols/m74.md work/goose_m74/README.md
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
python work/goose_m74/experiment.py work/goose_m74 180 work/inputs
```

The arguments specify output directory, soft budget in minutes and optional input directory. The original worker used NumPy 2.1.3 and g++ 13.3.0 on x86-64. Compiler and numerical-library differences may change results or prevent checkpoint reuse. Keep fresh outputs in `work/`. The digest in the verification script identifies the archived run only.

### Read the output in this order

1. `primary.csv` contains the five planned comparisons with 99% intervals.
2. `means.csv` and `paired.csv` contain the controller scores and exploratory differences by condition.
3. `risk.csv`, `calibration.csv` and `actions.csv` show observed and predicted event rates, risk bins and which actions were selected.
4. `by_gap.csv` and `by_road.csv` provide the stratified and paired road-level estimates.
5. `locked_policy.json` records selected coefficients and actions. `protocol.json` and `complete.json` record the configuration and file inventory.

## 3. Notebook index

The published notebooks have cleared outputs. Account-specific handles use placeholders. Remote backup in perception training is opt-in. Kaggle version settings and data attachments do not travel with a downloaded notebook.

| Stage | Notebook | Preparation |
| --- | --- | --- |
| M1–M3 | [Train](../notebooks/m123-train.ipynb) · [Test](../notebooks/m123-test.ipynb) | Two T4s. Train on four prepared caches with Internet for MiT-B2 and pinned libraries. Test offline with the source parts, nine weights and matching run metadata. |
| M4 | [Temporal baselines](../notebooks/m4-temporal.ipynb) | Source parts, M3 checkpoints and ROS ranges or saved windows. Leave the optional test switch off for the validation study. |
| M4.1 | [Motion alignment](../notebooks/m41-ego-motion.ipynb) | Same inputs. Check connectivity on CPU first. Training and validation alone were budgeted at about 104.3 GB of transferred ranges from scratch. |
| M5 | [Residual prediction](../notebooks/m5-residual-friction.ipynb) | Embedded recognition counts and simulator, offline. Two T4 workers supported. |
| M6 | [Similarity](../notebooks/m6-friction-memory.ipynb) · [Location](../notebooks/m61-location-memory.ipynb) · [Terrain](../notebooks/m62-terrain-aware-memory.ipynb) · [Adaptive weight](../notebooks/m63-adaptive-memory.ipynb) | Offline with embedded baselines. The original setup used two T4s. Each stage includes the parameters it needs. |
| M7 | [First braking test](../notebooks/m7-predictive-abs.ipynb) | CPU, offline, embedded predictors and vehicle model |
| M7.1 | [Sensor comparison](../notebooks/m71-sensor-comparison.ipynb) | GPU inference using the source parts and nine selected segmentation checkpoints. CPU for simulation. |
| M7.2 | [Patent-inspired reference](../notebooks/m72-adaptive-memory-vs-abs.ipynb) | CPU, offline, embedded inputs |
| M7.3 | [Preview diagnostics](../notebooks/m73-braking-diagnostics.ipynb) | CPU, offline, embedded inputs |
| M7.4 | [Final controller](../notebooks/m74-uncertainty-aware-braking.ipynb) | CPU, offline, embedded inputs |

## Preparing the sensor inputs

Obtain the original 2D and 3D train and validation ZIPs from the [GOOSE project](https://goose-dataset.de/docs/setup/). The recorded release totalled about 57.67 GB. Place the unmodified archives in a separate source directory named as follows.

| Input | Exact size in bytes |
| --- | ---: |
| `2d_train.zip` | 22,466,451,989 |
| `2d_val.zip` | 2,857,251,081 |
| `3d_train.zip` | 28,846,555,347 |
| `3d_val.zip` | 3,498,402,435 |

The following step creates a second copy in chunks and needs about another 58 GB. It is unnecessary for verification or M7.4. Use a separate destination on suitably sized storage.

```bash
python tools/prepare_archives.py /path/to/release-zips /path/to/input-parts
```

The helper checks each part against [recorded digests](../data/checksums.json) and copies metadata into the output folder. A different release or repacked ZIP will fail the digest check. Keep the archive split in `manifest.csv` distinct from the [project assignments](../data/recordings.csv).

1. Attach the input parts and metadata as one Kaggle dataset. Run the four independent CPU preparation notebooks [0](../notebooks/prepare/cache-0.ipynb), [1](../notebooks/prepare/cache-1.ipynb), [2](../notebooks/prepare/cache-2.ipynb) and [3](../notebooks/prepare/cache-3.ipynb). Each saves a matching NumPy cache and JSON record.
2. Attach all four cache outputs to M1–M3 training. Keep the outputs of every seed. Remote snapshot uploads default to off. To opt in, use your own private dataset handle and Kaggle Secrets. Never put credentials in notebook cells.
3. For held-out inference retain `config.json`, `history.json`, `split.csv` and all nine selected weight files. The original checkpoint hashes are [recorded here](../results/m123/checkpoints.csv). The original weight files are excluded from this release.
4. The archival evaluation notebooks check the original split, history and input fingerprints. New training may produce different history and weight hashes. For a new study, freeze the new hashes after validation, keep them in a separate copy and document the change. Retain all split and leakage checks. The saved study tables apply to the original checkpoints.
5. For M4 and M4.1, use the supplied range inventory or your own saved outputs. Set `RESUME_VERSION` only for a committed output from a compatible notebook under your own handle. The [ROS inventory](../data/ros-inventory.csv) reflects the mirror at the time of the experiment.

Large sensor archives and private Kaggle datasets are intentionally outside this repository. A fresh run of perception training or ROS extraction can take substantial storage and compute. The final braking notebook requires neither.
