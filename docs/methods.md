# From terrain pixels to a brake decision

[Overview](../README.md) · [Results](results.md) · [Reproduction](reproduce.md) · [Detailed protocols](protocols/)

The study asks three different questions. Can a sensor system recognize gravel? Can observations from earlier drives improve the estimate of available grip? Can the braking controller use that estimate without frequently making a stop worse? Each question needs a different target and reference.

| Stage | Observable input | Target | Evidence |
| --- | --- | --- | --- |
| M1–M3 | RGB and/or projected LiDAR | Terrain class at each labelled pixel | Held-out GOOSE frames |
| M4–M4.1 | Current and four earlier frames, poses and depth | Terrain at the last labelled frame | GOOSE validation windows |
| M5–M6.3 | Terrain votes, weather cue, delayed force and slip, optional past drives | Simulated friction coefficient at future contact | Synthetic routes |
| M7–M7.4 | Forecasts available by the brake request and subsequent wheel feedback | Distance, slip, and frequency of longer stops | Paired simulations |

## 1. Learning to recognize gravel

### Split and projection

The original training and validation archives shared eight recording identifiers. Twenty-five validation frames had a training frame within one second. The project groups whole recordings by site before model selection. This avoids sharing those recordings across partitions. It cannot rule out every form of geographic similarity.

| Project partition | Recordings | Paired frames | Role |
| --- | ---: | ---: | --- |
| Train | 11 | 4,769 | Parameter fitting |
| Validation | 5 | 2,254 | Select epochs on Garching and Siegertsbrunn |
| Test | 7 | 1,649 | Evaluate Campus, Putzbrunn and Solalinden |
| Total | 23 | 8,672 | Custom split of public train and validation data |

[Recording assignments](../data/recordings.csv) · [Original split audit](../data/split-audit.json) · [Training notebook](../notebooks/m123-train.ipynb)

Images are centre-cropped from 2,048 × 1,000 to 2,000 × 1,000, then resized to 320 × 160. Label masks use nearest-neighbour interpolation. The MuCAR-3 transform maps LiDAR points into the camera frame. With forward depth $d$, left coordinate $l$ and height $h$ in that frame, the projection uses $u=c_x-f_x l/d$ and $v=c_y-f_y h/d$ with the sensor crop offset. Only positive-depth returns inside the crop are eligible. The nearest return wins when several returns hit one cell.

### What changes across M1, M2 and M3?

- **M1** passes RGB through an ImageNet-pretrained [MiT-B2 encoder](https://huggingface.co/nvidia/mit-b2).
- **M2** uses four projected channels representing depth, height, intensity and return presence. The first projection layer appends the mean RGB filter as a fourth channel and multiplies all four weights by 0.75. Empty cells have no valid return. This representation tests projected LiDAR rather than every possible point-cloud architecture.
- **M3** concatenates RGB and LiDAR features at four scales with widths 64, 128, 320 and 512. A learned $1\times1$ convolution at each scale reduces the channel count before the SegFormer decoder. M3 has more capacity than either single encoder, so the comparison also reflects architectural differences.

Distributed training used two T4 GPUs, six examples per GPU, seeds 42–44, AdamW, weight decay 0.01, and learning rates of $6\times10^{-5}$ for encoders and $6\times10^{-4}$ for the head and fusion layers. Cross-entropy excludes undefined class 0. The limit was 50 epochs with patience seven. Each run retained the checkpoint with the highest validation mIoU. See [epoch logs](../results/m123/validation_epochs.csv) and [checkpoint hashes](../results/m123/checkpoints.csv).

### Segmentation metrics

For gravel pixels, TP counts correct gravel predictions, FP counts other pixels classified as gravel, and FN counts missed gravel. Predictions and labels are pooled into confusion matrices per seed.

$$
\mathrm{Recall}=\frac{TP}{TP+FN},\quad
\mathrm{Precision}=\frac{TP}{TP+FP},\quad
\mathrm{IoU}=\frac{TP}{TP+FP+FN},\quad
F_1=\frac{2TP}{2TP+FP+FN}.
$$

Present-class mIoU averages class IoU over classes with ground-truth support. The all-pixel holdout includes 56 such classes. A second analysis restricts scoring to pixels with a projected LiDAR return. The reported sample standard deviation across three seeds measures variation between fits. It cannot quantify performance across new sites.

## 2. Temporal alignment

A median spacing of 3.94 s in the original labelled training set represents about 44 m at 40 km/h. Only six consecutive five-frame windows had all four gaps below one second. Dense ROS messages therefore supply earlier observations around sparse labelled endpoints.

M4 uses frozen M3 features and compares current-frame, temporal mean, GRU and Transformer heads. M4.1 uses relative pose and depth to reproject current cells into previous camera frames. A simplified expression for an available depth $z$ and homogeneous pixel $p$ is

$$
p_{t-k}\sim K T_{t-k\leftarrow t}\left(z K^{-1}p_t\right).
$$

The implementation applies the transform in homogeneous 3D and divides by depth after projection. It samples the 40 × 80 feature maps bilinearly. Rejected matches include missing depth, out-of-frame points and inconsistent depth beyond 0.75 m plus 8%. Both the aligned model and its matched control substitute current features at rejected cells. The control retains the same mask without moving the past features. Repeating the current frame and reversing history test whether real temporal order adds information. See the [alignment protocol](protocols/m41.md) and [coverage by window](../results/m41/coverage.csv).

## 3. Turning recognition errors into simulated observations

Two observation models were used. M5–M6.3 drew noisy terrain votes from aggregate M4.1 current-frame confusion counts. M7.1 measured local groups directly on the M1–M3 holdout. M7.2–M7.4 reused the M3 groups from M7.1.

For each class in a frame, M7.1 sampled up to 24 centres and found the seven nearest same-class pixels within a 9 × 9 neighbourhood. All nine checkpoints used the same coordinates. Predictions collapse to asphalt, gravel, soil, low grass or other. M7.4 draws a seven-vote histogram conditional on the synthetic surface. Some random draws are shared across four samples, which introduces persistence. It repeats each approach for three perception seeds.

The simulator uses the terrain label to generate noisy observations. The controller receives the observations. The sampled sequences approximate prediction errors and do not reconstruct a real driven trajectory. The [M7.1 protocol](protocols/m71.md) describes this distinction.

## 4. Predicting friction before contact

At 10 Hz and 10 m/s, five steps cover 5 m and take 0.5 s before braking. This is the **forecast horizon**. The smaller 15–55 ms lead in M7.4 controls when to adjust the brake command. The two clocks have different purposes.

Let $\mu$ be the simulated friction scale, $s$ the slip proxy and $K_s$ an assumed stiffness. The nominal normalized force proxy follows $f=\mu\tanh(K_s s/\mu)$. For small slip, $f\approx K_s s$, making grip difficult to identify. Delayed feedback contributes only when sufficiently informative. At step $t$ the forecast can access contact feedback through $t-2$.

**Residual correction.** A frozen preview $P(x)$ uses votes, lead time and a weather cue. M5 learns a correction $r_\theta$ to form $\hat\mu=P(x)+r_\theta(x)$. Its matched direct model sees the same inputs and learns friction relative to a constant. Mean absolute error is $\mathrm{MAE}=N^{-1}\sum_i|\hat\mu_i-\mu_i|$. See [M5](protocols/m5.md).

**Memory retrieval.** M6 searches unrelated routes for similar observations. M6.1 retrieves prior drives by estimated location. M6.2 also requires matching predicted terrain and selects the nearest eligible observation within 4 m per earlier drive. It stores the difference between estimated contact grip and the earlier forecast, clipped to ±0.5. Wetness and surface replacement can make those memories stale. See [M6](protocols/m6.md), [M6.1](protocols/m61.md) and [M6.2](protocols/m62.md).

**Adaptive memory.** Given a current-drive estimate $B$, a terrain-memory estimate $M$ and a learned weight $w$,

$$
\hat\mu=B+w(M-B),\qquad 0\le w\le1.
$$

The weight uses current observations and previously available errors. No match forces $w=0$. The fitted weight measures how strongly to blend two predictions. A separate risk model is needed for the probability of a longer stop. [M6.3 training and controls](protocols/m63.md)

## 5. Braking dynamics and feedback

The [C++17 model](../src/plant.cpp) advances a 1,600 kg planar car with a 2.70 m wheelbase and four rotating wheels. The brake request starts 1–4 m before a loose-gravel edge. Every paired controller starts at 10 m/s at the same point. There is no earlier pedal request for the preview controller.

For wheel radius $R=0.32$ m, angular speed $\omega$, local forward velocity $v_x$ and braking torque $T_b$,

$$
s=\operatorname{clip}\left(\frac{v_x-R\omega}{\max(1,\lvert v_x\rvert,R\omega)},-1,1\right),\qquad
I\dot\omega=-RF_x-T_b.
$$

The denominator uses a 1 m/s floor. The longitudinal force before the combined-force limit is $F_x=-\mu F_z\,g(s)$. The shape function rises as $2q/(1+q^2)$ for $q=|s|/s_{peak}<1$, then changes linearly toward a material-dependent value at full slip. The sign follows slip. The model includes load transfer, rate-limited brake torque, lateral force saturation and yaw. Below 1 m/s, all controllers use the same terminal-distance approximation.

The feedback controller receives slip with a one-tick delay. It updates every 10 ms toward a nominal slip of 0.16 with an additional release above 0.32. The nominal torque time constant is 25 ms. The integration step is 0.25 ms. These values are simulation assumptions. The model omits gravel displacement, sinkage, grade and driver steering manoeuvres.

**Peak slip** takes the maximum over wheels and time within each stop, then averages across stops using the analysis weights. **Time above threshold** counts an interval once whenever any wheel crosses the threshold. Neither quantity directly measures steering stability or crash probability.

## 6. Selecting an action under uncertainty

Two adjacent preview cells must each receive at least four gravel votes out of seven. The first pair estimates the boundary with simulated position noise. Each candidate combines one timing lead (15, 35 or 55 ms) and one gain (0.45 or 0.85). ABS alone is always available. Slip feedback stays active and can veto the correction.

For a candidate $a$, define $\Delta d_a$ as its stopping distance minus the reactive ABS stop in centimetres, and $\Delta s_a$ as the peak-slip change in percentage points. The risk event is $\Delta d_a>10$. Ridge regression estimates mean distance and slip effects. Regularized logistic regression estimates the event probability. Each action gets a score

$$
J(a)=\widehat{\Delta d_a}+0.12\,\widehat{\Delta s_a}+\lambda\,\widehat{P}(\Delta d_a>10\mid x,a).
$$

The controller chooses the lowest negative score on a valid alert. Otherwise it stays with reactive ABS, whose score is zero. The probability term is a soft cost. It cannot guarantee any maximum rate of longer stops.

Validation compared penalties of 4, 8, 16 and 32 using a common realized loss with a 12 cm charge per setback. It selected $\lambda=16$. For example, at this setting a predicted probability of 5% contributes 0.8 cm to the candidate score. This example explains the units. It is independent of the observed event rate.

The [policy inputs and selection code](../src/experiment.py#L4237-L4397) use estimated position, forecast grip, vote support, disagreement, past matches and a weather cue. The selector cannot read ground-truth friction, actual edge, road ID or future measurements. See [locked coefficients](../results/m74/locked_policy.json) and [analysis protocol](protocols/m74.md).

## 7. Paired inference and limits

M7.4 evaluates 1,244 entries on 1,044 qualifying roads drawn from 2,048 held-out simulations. Each road appears under standard, stable, independent and replaced material, with three vision replays. Average within a road, weight the four conditions equally, then give each road equal weight. Missed alerts and ABS fallbacks remain in the denominator.

For the five planned contrasts, resample whole roads with replacement 10,000 times, preserving all paired controller results. The 0.5th and 99.5th percentiles form each 99% interval. Bonferroni adjustment targets 95% family coverage across the five contrasts. Additional 95% analyses are exploratory. Sampling variation across roads leaves out refitting, new sensor recordings, alternative tyres and vehicle-model uncertainty.

The chief checks are calibration, a matched risk-off policy, a fixed setting, 2 m and 10 m previews, position error, brake lag, a smaller integration step, independent observation draws, no previous visits and asphalt-only replays. See [results and limitations](results.md) and [published comparisons](literature.md).
