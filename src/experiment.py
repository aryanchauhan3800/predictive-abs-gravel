"""Read-only M6.3 prediction path, using numeric arrays instead of torch serialization."""

import base64, csv, hashlib, io, json, os, sys, time, shutil, tempfile, zipfile, subprocess
from pathlib import Path
import numpy as np


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def load_parameters():
    global PARAMS, PRIOR, BANK
    b = base64.b64decode(PAYLOAD)
    check(sha(b) == META["arrays_sha256"], "Embedded parameter hash mismatch")
    with np.load(io.BytesIO(b), allow_pickle=False) as a:
        PARAMS = {k: a[k] for k in a.files}
    check(
        len(PARAMS) == 99 and all(np.isfinite(v).all() for v in PARAMS.values()),
        "Invalid weights",
    )
    PRIOR = META["provenance_m5"]["prior"]



def net(x, method, seed, depth):
    stem = f"{method}_{seed}_"
    z = (x - PARAMS[stem + "mean"]) / PARAMS[stem + "scale"]
    for i in range(depth):
        prefix = stem + str(i * 2) + "."
        z = z @ PARAMS[prefix + "weight"].T + PARAMS[prefix + "bias"]
        if i + 1 < depth:
            z = z / (1 + np.exp(-np.clip(z, -80, 80)))
    return z[:, 0]


def frozen(x, base, model, device=None):
    check(model == "M5_residual", "Unexpected predictor")
    return np.column_stack([np.clip(net(x, model, s, 4) + base, LO, HI) for s in SEEDS])


def forecast_scan(raw, case):
    # The geometry, future grip, surface classes and looseness are never model features.
    blank = np.zeros(raw["slip"].shape, dtype=np.int64)
    d = assemble(
        dict(
            obs=raw["obs"],
            slip=raw["slip"],
            force=raw["force"],
            available=raw["available"],
            terrain=blank,
            mu=blank,
            loose=blank,
            wet=blank,
        ),
        PRIOR,
    )
    proxy, ok = feedback(raw["slip"], raw["force"], raw["available"])
    idx = d["route"], d["issue"] + d["lead"]
    d["sensor_proxy"] = proxy[idx].astype("f")
    d["sensor_ok"] = ok[idx]
    d["M5_residual"] = frozen(d["x"], d["base"], "M5_residual")
    d["no_memory"] = np.zeros_like(d["M5_residual"])
    d.update(
        local_features(d["x"], d["route"], d["issue"], d["lead"], "test", case, None)
    )
    hit = d["terrain_support"] > 0
    predictions = []
    for seed in SEEDS:

        def head(method):
            x, base = design(d, method, seed)
            return np.clip(base + net(x, method, seed, 3), LO, HI)

        b = head("no_memory")
        m = np.where(hit, head(MAIN), b)
        z = gate_inputs(d, seed, b, m)
        alpha = np.where(
            hit, 1 / (1 + np.exp(-np.clip(net(z, ADAPT, seed, 2), -80, 80))), 0
        )
        fixed = PARAMS[f"{ADAPT}_{seed}_fixed"]
        predictions.append(
            np.column_stack([b, b + fixed * (m - b), b + alpha * (m - b)])
        )
    pred = np.stack(predictions, axis=0)
    check(
        np.isfinite(pred).all()
        and (pred[:, :, 0][:, ~hit] == pred[:, :, 2][:, ~hit]).all(),
        "Bad forecasts or fallback",
    )
    return d, pred

STEPS = (2, 5, 10)
DT = 0.1
DELAY = 2
LENGTH = 160
LO, HI = 0.05, 1.20
SEEDS = (42, 43, 44)
N_ROUTES = {"archive": 512, "train": 1024, "val": 384, "test": 2048}
ROUTE_SEED = {"archive": 63131, "train": 63233, "val": 63337, "test": 63443}
GROUP = {"archive": "fit", "train": "fit", "val": "development", "test": "evaluation"}
TESTS = (
    "standard",
    "independent",
    "stable",
    "resurfaced",
    "dry_to_wet",
    "gps_drift",
    "gps_backward",
    "noisy_preview",
    "one_visit",
    "cold_start",
)
MAIN = "M62_terrain"
STRICT = "M62_reliable"
MODES = (
    "no_memory",
    "M61_location",
    "M61_route",
    MAIN,
    STRICT,
    "M62_shuffled",
    "M6_generic",
)
# Independent simulated road streams for gate fitting and validation.
CORE = ("standard", "stable", "independent", "resurfaced")
CALIBRATION = {"gate_train": [], "gate_val": []}
for phase, start, total, profile in [
    ("gate_train", 63500, 768, "fit"),
    ("gate_val", 63600, 192, "development"),
]:
    for index, scenario in enumerate(CORE):
        name = phase + "_" + scenario
        CALIBRATION[phase].append((name, scenario))
        N_ROUTES[name] = total
        GROUP[name] = profile
        ROUTE_SEED[name] = start + index
ADAPT = "M63_adaptive"
ABLATE = "M63_no_history"
FIXED = "fixed_blend"
GATES = (ADAPT, ABLATE)
REFERENCES = (
    FIXED,
    MAIN,
    "no_memory",
    STRICT,
    ABLATE,
    "M61_location",
    "M61_route",
    "M62_shuffled",
    "M6_generic",
    "M5_residual",
    "B2_direct",
)
SUPPORT = {
    "M61_location": "support",
    "M61_route": "route_support",
    MAIN: "terrain_support",
    STRICT: "reliable_support",
    "M62_shuffled": "terrain_support",
}
MAX_WEATHER_GAP = 0.40
MIN_SHARE = 4 / 7
AGE_DECAY = 0.80
CONFUSION_RATE = 0.20
VISITS = 3
RADIUS_M = 4.0
SPEED_MPS = 10.0
RHO = 0.50
BIAS_SD_M = 1.0
JITTER_SD_M = 0.35
DRIFT_M = 10.0
K = 32
SLOTS = 8
EPOCHS = 50
PATIENCE = 7
BATCH = 4096
CHUNK = 1024
BOOT = 5000
PRIMARY = "asphalt_to_gravel"


CURRENT_NAMES = (
    "lead_s",
    "support_fraction",
    "newest_present",
    "mean_gap_m",
    "mean_weather_gap",
    "mean_old_vote",
    "current_vote",
    "current_vote_margin",
    "weather_cue",
    "residual_magnitude",
    "residual_spread",
    "model_gap",
    "reliable_fraction",
)
PAST_NAMES = ("log_samples", "proxy_gain", "log_same_samples", "same_proxy_gain")
FEATURES = CURRENT_NAMES + PAST_NAMES




def route_states(rng, n, T):
    # Duration, transition position and return path change from route to route.
    label = np.empty((n, T), np.int64)
    block = np.empty_like(label)
    for i in range(n):
        order = [0, 1]
        t = 0
        k = 0
        while t < T:
            if k >= len(order):
                if rng.random() < 0.3 and order[-1] != 0:
                    order.extend([0, 1])
                else:
                    order.append((order[-1] + int(rng.integers(1, 4))) % 4)
            stop = min(
                T, t + int(rng.integers(27, 53) if not k else rng.integers(13, 39))
            )
            label[i, t:stop] = order[k]
            block[i, t:stop] = k
            t = stop
            k += 1
    return label, block

def road(split, n, case="standard", visit=0):
    # Pass 0 is today's query trip. Visits 1, 2 and 3 are already finished.
    # A shared geometry stream keeps all four traversals aligned within a site.
    check(case in TESTS and 0 <= visit <= VISITS, "Invalid condition or visit")
    stream = ROUTE_SEED[split]
    r = np.random.default_rng([stream, 1])
    w, s, p = [
        np.random.default_rng(k)
        for k in np.random.SeedSequence([stream, 2, visit]).spawn(3)
    ]
    ref, shared, renewal, noise = [
        np.random.default_rng([stream, i]) for i in (3, 4, 5, 6 + visit)
    ]
    rho = {"stable": 1.0, "independent": 0.0}.get(case, RHO)
    T = LENGTH
    shape = (n, T)
    terrain, segment = route_states(r, n, T)

    def patch():
        return np.take_along_axis(w.normal(size=shape), segment, axis=1)

    def material():
        # Equivalent to a Gaussian random-intercept model conditional on the
        # fixed query draw. Past visits never use the query's measured outcomes.
        z = ref.normal(size=shape)
        if visit:
            if case == "resurfaced":
                z = renewal.normal(size=shape)
            site = np.sqrt(rho) * z + np.sqrt(1 - rho) * shared.normal(size=shape)
            z = np.sqrt(rho) * site + np.sqrt(1 - rho) * noise.normal(size=shape)
        return np.take_along_axis(z, segment, axis=1)

    climate = w.uniform(-0.1, 1.1, (n, 1))
    if case == "dry_to_wet":
        climate = 0.10 if visit else 0.90
    wet = np.clip(climate + 0.17 * patch(), 0, 1)
    loose = np.clip(0.5 + 0.34 * material(), 0, 1) * (terrain == 1)
    tire = w.uniform(0.83, 1.12, (n, 1))
    local = w.normal(0, 0.014, shape)
    for t in range(1, T):
        local[:, t] += 0.86 * local[:, t - 1]
    # Dimensionless, deliberately assumed ranges. No GOOSE-derived friction coefficients.
    dry = np.array([0.93, 0.72, 0.63, 0.48])[terrain]
    wet_loss = np.array([0.29, 0.13, 0.24, 0.19])[terrain]
    mu = np.clip(
        tire * (dry - wet * wet_loss - 0.24 * loose + 0.044 * material()) + local,
        0.09,
        1.12,
    )
    weather = np.clip(wet + w.normal(0, 0.24, shape), 0, 1)
    # Exogenous observation stream. Force use saturates at a latent scale. No brake controller.
    block_slip = s.uniform(0.055, 0.16, (n, T // 5 + 1))
    on = s.random(block_slip.shape) < 0.31
    slip = np.repeat(np.where(on, block_slip, 0.009), 5, axis=1)[:, :T]
    slip = np.clip(slip + s.normal(0, 0.007, shape), 0, 0.2)
    stiffness = s.uniform(8, 13, (n, 1))
    u = stiffness * slip / mu
    response = np.tanh(u)
    observed_force = mu * response + s.normal(0, 0.022, shape)
    observed_slip = np.maximum(0, slip + s.normal(0, 0.0035, shape))
    available = s.random(shape) > 0.10
    # Resample aligned observations of the current and historical trips.
    all_obs = []
    for h in STEPS:
        scores = draw_groups(terrain, stream, visit, h)
        proxy = np.clip(weather + p.normal(0, 0.06 + 0.006 * h, shape), 0, 1)
        # Arrays indexed by target contact time c. Observation was issued at c-h.
        all_obs.append(
            np.concatenate([scores, proxy[..., None], np.full((*shape, 1), h * DT)], -1)
        )
    if case == "noisy_preview" and visit == 0:
        # Corrupt only current preview votes. Never consult the underlying label.
        flipped = (
            np.random.default_rng([stream, 55]).random((n, (T + 4) // 5))
            < CONFUSION_RATE
        )
        mask = flipped.repeat(5, axis=1)[:, :T]
        for row in all_obs:
            row[mask, :2] = row[mask, :2][:, ::-1]
    return dict(
        terrain=terrain,
        mu=mu,
        wet=wet,
        loose=loose,
        obs=np.stack(all_obs, axis=1),
        slip=observed_slip,
        force=observed_force,
        available=available,
    )

def feedback(slip, force, available):
    # Approximate the effective scale from imperfect signals, with fixed assumed stiffness.
    # Gate poorly excited or incompatible samples. Ground-truth mu is never an argument.
    u = 10.5 * slip
    ok = available & (slip >= 0.055) & (force > 0.025) & (force < 0.965 * u)
    left, right = np.full_like(slip, LO), np.full_like(slip, HI)
    for _ in range(13):
        mid = (left + right) / 2
        smaller = mid * np.tanh(u / mid) < force
        left = np.where(smaller, mid, left)
        right = np.where(smaller, right, mid)
    return np.where(ok, (left + right) / 2, 0), ok

def basis(obs):
    q = obs[..., :5]
    return np.concatenate([q, q * obs[..., 5:6], q * obs[..., 6:7]], -1)

def histories(obs, base, proxy, ok, h):
    # At issue time t, use contact c=t-DELAY and the original forecast made at c-h.
    # The correction resets at every route boundary. The first h contacts have no preview.
    n, T = ok.shape
    last = np.zeros(n)
    age = np.full(n, 1000)
    ema = np.zeros(n)
    prev = np.zeros((n, 5))
    past_mu = np.zeros(n)
    raw = np.zeros((n, T, 11))
    for t in range(T):
        c = t - DELAY
        if c >= h:
            valid = ok[:, c]
            err = proxy[:, c] - base[:, c]
            ema = np.where(valid, np.where(age > 15, err, 0.65 * ema + 0.35 * err), ema)
            last = np.where(valid, err, last)
            past_mu = np.where(valid, proxy[:, c], past_mu)
            prev = np.where(valid[:, None], obs[:, c, :5], prev)
            age = np.where(valid, 0, age + 1)
        usable = age <= 15
        raw[:, t] = (
            np.column_stack(
                [ema, last, past_mu, age / 15, usable, prev, np.exp(-age / 8)]
            )
            * usable[:, None]
        )
    return raw

def assemble(d, prior):
    mu, cls, obs = d["mu"], d["terrain"], d["obs"]
    n = len(mu)
    proxy, ok = feedback(d["slip"], d["force"], d["available"])
    records = []
    for k, h in enumerate(STEPS):
        current = obs[:, k]
        base = np.clip(basis(current) @ np.asarray(prior["weights"]), LO, HI)
        history = histories(current, base, proxy, ok, h)
        # Equal issue times for all leads. All outcomes below are for the future contact j.
        t = np.arange(LENGTH - max(STEPS))
        j = t + h
        preview = current[:, j]
        initial = base[:, j]
        past = history[:, t]
        agreement = (past[..., 5:10] * preview[..., :5]).sum(-1)
        features = np.concatenate(
            [preview, initial[..., None], past, agreement[..., None]], -1
        )
        surface = cls[:, j]
        entry = (cls[:, j - 1] == 0) & (surface == 1)
        assert not np.any(entry & (cls[:, t] != 0))
        records.append(
            dict(
                x=features,
                y=mu[:, j],
                base=initial,
                lookup=np.take(prior["lookup"], preview[..., :5].argmax(-1)),
                correction=past[..., 0] * past[..., 10],
                agree=agreement,
                recent=past[..., 4] > 0,
                route=np.broadcast_to(np.arange(n)[:, None], surface.shape),
                issue=np.broadcast_to(t, surface.shape),
                lead=np.full_like(surface, h),
                terrain=surface,
                entry=entry,
                wet=d["wet"][:, j] >= 0.65,
                loose=d["loose"][:, j] >= 0.65,
                changed=cls[:, t] != surface,
            )
        )
    result = {}
    for key in records[0]:
        a = np.stack([rec[key] for rec in records], 1)
        result[key] = a.reshape((-1,) + a.shape[3:]).astype(
            np.float32 if a.dtype.kind == "f" else a.dtype
        )
    check(
        np.isfinite(result["x"]).all() and np.isfinite(result["y"]).all(),
        "Nonfinite simulated data",
    )
    return result

def positions(split, n, visit, case):
    rng = np.random.default_rng([ROUTE_SEED[split], 31, visit])
    bias = rng.normal(0, BIAS_SD_M, (n, 1))
    if case == "gps_drift" and visit == 0:
        bias += DRIFT_M
    if case == "gps_backward" and visit == 0:
        bias -= DRIFT_M
    return (
        np.arange(LENGTH) * DT * SPEED_MPS
        + bias
        + rng.normal(0, JITTER_SD_M, (n, LENGTH))
    )

def make_history(source, position, device):
    # The only history inputs are observed channels and measured coordinates.
    n = len(position)
    obs_only = {k: source[k] for k in ("slip", "force", "available", "obs")}
    dummy = np.zeros_like(position, dtype=np.int64)
    rec = assemble(
        dict(obs_only, mu=dummy, terrain=dummy, wet=dummy, loose=dummy), PRIOR
    )
    pred = frozen(rec["x"], rec["base"], "M5_residual", device)
    proxy, ok = feedback(source["slip"], source["force"], source["available"])
    rid = rec["route"]
    contact = rec["issue"] + rec["lead"]
    valid = ok[rid, contact] & (contact + DELAY < LENGTH)
    err = np.clip(proxy[rid, contact, None] - pred, -0.5, 0.5).astype("f")
    err[~valid] = 0
    bank = dict(
        position=position[rid, contact],
        valid=valid,
        residual=err,
        terrain_vote=rec["x"][:, :5].argmax(1),
        share=rec["x"][:, :5].max(1),
        weather=rec["x"][:, 5],
    )
    return bank

def nearest(pos, target, valid, past_group, current_group):
    # Each group occupies a disjoint interval. Check membership again on both
    # candidates to handle empty groups and observations near group boundaries.
    eligible = np.flatnonzero(valid)
    if not len(eligible):
        return np.full(len(target), -1, np.int32), np.zeros(len(target), dtype="f")
    span = (
        max(pos.max(), target.max()) - min(pos.min(), target.min()) + 2 * RADIUS_M + 1
    )
    keys = pos[eligible] + span * past_group[eligible]
    order = np.argsort(keys, kind="stable")
    ranked = eligible[order]
    j = np.searchsorted(keys[order], target + span * current_group)
    a = ranked[np.maximum(j - 1, 0)]
    b = ranked[np.minimum(j, len(ranked) - 1)]

    def gap(ix):
        return np.where(past_group[ix] == current_group, abs(pos[ix] - target), np.inf)

    left, right = gap(a), gap(b)
    distance = np.minimum(left, right)
    hit = distance <= RADIUS_M
    ids = np.where(hit, np.where(left <= right, a, b), -1).astype(np.int32)
    return ids, np.where(hit, distance, 0).astype("f")

def match_quality(current_share, old_share, weather_gap, distance, visit):
    # Predefined reliability heuristic, not a probability or a learned label.
    share = np.minimum(current_share, old_share)
    accept = (share >= MIN_SHARE) & (weather_gap <= MAX_WEATHER_GAP)
    quality = (
        share
        * np.exp(-distance / RADIUS_M - weather_gap / MAX_WEATHER_GAP)
        * AGE_DECAY ** (visit - 1)
    )
    return np.where(accept, quality, 0).astype("f")

def retrieve(x, target, group, bank, visit, rng):
    # Only observable previews and past measured residuals enter retrieval.
    # Each group fixes one simulated road and lead within this visit.
    category = x[:, :5].argmax(1)
    current = 5 * group + category
    past = 5 * group + bank["terrain_vote"]
    coords = bank["position"]
    ok = bank["valid"]
    pos_id, pos_gap = nearest(coords, target, ok, group, group)
    index, gap = nearest(coords, target, ok, past, current)
    hit = index >= 0
    check(np.all((pos_id >= 0) | ~hit), "Terrain match outside location set")
    # Safe indexing for rows with no neighbor. All outputs on those rows are masked.
    idx = np.maximum(index, 0)
    check(
        np.all((past[idx] == current)[hit]) and ok[idx[hit]].all(),
        "Invalid terrain match",
    )
    quality = match_quality(
        x[:, :5].max(1),
        bank["share"][idx],
        abs(x[:, 5] - bank["weather"][idx]),
        gap,
        visit,
    )
    quality[~hit] = 0
    valid = np.flatnonzero(ok)
    # Shuffle values only within the same road, lead, visit and predicted class.
    ordered = valid[np.argsort(past[valid], kind="stable")]
    shuffled = valid[np.lexsort((rng.random(len(valid)), past[valid]))]
    perm = np.arange(len(target))
    perm[ordered] = shuffled
    residual = bank["residual"]
    n = int(group.max() + 1) * 5
    counts = np.bincount(past[valid], minlength=n)
    sums = np.column_stack(
        [
            np.bincount(past[valid], weights=column[valid], minlength=n)
            for column in residual.T
        ]
    )
    mean = sums / np.maximum(1, counts[:, None])
    return dict(
        location_id=pos_id,
        location_distance=pos_gap,
        terrain_id=index,
        terrain_distance=gap,
        quality=quality,
        weather_gap=abs(x[:, 5] - bank["weather"][idx]) * hit,
        historical_confidence=bank["share"][idx] * hit,
        route_hit=counts[current] > 0,
        M61_route=mean[current].astype("f"),
        M61_location=residual[np.maximum(pos_id, 0)] * (pos_id[:, None] >= 0),
        M62_terrain=residual[idx] * hit[:, None],
        M62_shuffled=residual[perm[idx]] * hit[:, None],
    )

def local_features(x, rid, issue, lead, split, case, device):
    n = N_ROUTES[split]
    size = len(rid)
    # Motion model advances today's noisy issue-time position. No future fix.
    target = positions(split, n, 0, case)[rid, issue] + SPEED_MPS * DT * lead
    group = rid * len(STEPS) + np.searchsorted(STEPS, lead)
    d = {m: np.zeros((size, len(SEEDS)), dtype="f") for m in SUPPORT}
    for name in ("location_id", "terrain_id", "reliable_id"):
        d[name] = np.full((size, VISITS), -1, dtype=np.int32)
    for name in (
        "location_distance",
        "terrain_distance",
        "quality",
        "weather_gap",
        "historical_confidence",
    ):
        d[name] = np.zeros((size, VISITS), dtype="f")
    d["route_support"] = np.zeros(size, dtype=np.int8)
    second = np.zeros_like(d[MAIN])
    count = {"cold_start": 0, "one_visit": 1}.get(case, VISITS)
    for visit in range(1, count + 1):
        past = road(split, n, case, visit)
        bank = make_history(past, positions(split, n, visit, case), device)
        del past
        a = retrieve(
            x,
            target,
            group,
            bank,
            visit,
            np.random.default_rng([ROUTE_SEED[split], 43, visit]),
        )
        for key in (
            "location_id",
            "terrain_id",
            "location_distance",
            "terrain_distance",
            "quality",
            "weather_gap",
            "historical_confidence",
        ):
            d[key][:, visit - 1] = a[key]
        for model in ("M61_location", "M61_route", MAIN, "M62_shuffled"):
            d[model] += a[model]
        second += a[MAIN] ** 2
        d[STRICT] += a[MAIN] * a["quality"][:, None]
        d["route_support"] += a["route_hit"]
        del a, bank
    # Do not use a third-oldest record on its own. Reject all if neither
    # of the two most recent visits has a sufficiently compatible match.
    trustworthy = (d["quality"][:, :2] > 0).any(1)
    d["quality"][~trustworthy] = 0
    d[STRICT][~trustworthy] = 0
    d["reliable_id"] = np.where(d["quality"] > 0, d["terrain_id"], -1)
    for kind, key in [
        ("location", "support"),
        ("terrain", "terrain_support"),
        ("reliable", "reliable_support"),
    ]:
        d[key] = (d[kind + "_id"] >= 0).sum(1).astype(np.int8)
    for method, key in SUPPORT.items():
        denom = d["quality"].sum(1) if method == STRICT else d[key]
        d[method] /= np.where(denom > 0, denom, 1)[:, None]
    d["resid_spread"] = np.sqrt(
        np.maximum(
            0, second / np.maximum(1, d["terrain_support"][:, None]) - d[MAIN] ** 2
        )
    )
    return d

def design(d, method, seed):
    i = SEEDS.index(seed)
    baseline = d["M5_residual"][:, i]
    # All calibration heads have 22 input channels; only channel 22 varies.
    return np.column_stack([d["x"], baseline, d[method][:, i]]).astype("f"), baseline

def delayed_trace(votes, support, proxy, valid, base, memory):
    # Fixed layout is road, lead, issue. A forecast at issue j has a usable
    # measurement no earlier than issue j + lead + sensor delay.
    width = LENGTH - max(STEPS)
    shape = (-1, len(STEPS), width)

    def blocks(x):
        return x.reshape(shape)

    usable = blocks(valid & (support > 0))
    cls = blocks(votes)
    gain = blocks(abs(base - proxy) - abs(memory - proxy))

    def stats(mask):
        counts = np.cumsum(mask, axis=2, dtype=np.int32)
        changes = np.cumsum(np.where(mask, gain, 0), axis=2, dtype=np.float64)
        num = np.zeros_like(counts)
        total = np.zeros_like(changes)
        for k, h in enumerate(STEPS):
            delay = h + DELAY
            num[:, k, delay:] = counts[:, k, :-delay]
            total[:, k, delay:] = changes[:, k, :-delay]
        return np.log1p(num).astype("f"), (total / np.maximum(1, num)).astype("f")

    n, g = stats(usable)
    same_n = np.zeros_like(n)
    same_g = np.zeros_like(g)
    for category in range(5):
        match = cls == category
        a, b = stats(usable & match)
        same_n[match] = a[match]
        same_g[match] = b[match]
    return np.column_stack([v.ravel() for v in (n, g, same_n, same_g)])

def gate_inputs(d, seed, b, m):
    # Explicit allowlist. No scenario identifier, coordinates, route ID, target,
    # true terrain, target entry flag, simulated looseness or future sensor sample.
    i = SEEDS.index(seed)
    support = d["terrain_support"]

    def avg(name):
        return d[name].sum(1) / np.maximum(1, support)

    x = d["x"]
    votes = x[:, :5]
    top = np.sort(votes, axis=1)
    current = np.column_stack(
        [
            x[:, 6],
            support.astype("f") / VISITS,
            d["terrain_id"][:, 0] >= 0,
            avg("terrain_distance"),
            avg("weather_gap"),
            avg("historical_confidence"),
            top[:, -1],
            top[:, -1] - top[:, -2],
            x[:, 5],
            abs(d[MAIN][:, i]),
            d["resid_spread"][:, i],
            abs(m - b),
            d["reliable_support"] / np.maximum(1, support),
        ]
    ).astype("f")
    history = delayed_trace(
        votes.argmax(1), support, d["sensor_proxy"], d["sensor_ok"], b, m
    )
    z = np.column_stack([current, history])
    check(
        z.shape == (len(b), len(FEATURES)) and np.isfinite(z).all(), "Bad gate inputs"
    )
    return z

META = {'m63_backup_sha256': 'd35e9b6e33c6b91a8528584d0073782026a1326c266255009bf341f54738df4f', 'lock': '4126914e265247b7852bf64b5014e085afaefd24069512262da2f4c94f871964', 'checkpoint_hashes': {'no_memory_42': 'eab89c4274c20d5e49b34a2226255006b9343d5d94c9de1b570aaa45b65b66b6', 'M62_terrain_42': '0d13eeac8fa23e0030e6222eb4f9f2ca5299ac14b9a6071371e0832dd49249c8', 'M63_adaptive_42': 'a792d86a9083f8734ce43559dae80b0afc5eb7a364f96539d490c0ca5c783c21', 'no_memory_43': 'eab0c06b73d3ef7afff328e727b98d7e114bb385e0e5715adfdb22498b6cb34f', 'M62_terrain_43': 'f18300d243d71d4cd1f558727051d7d647e626d86abe38c9d0e45684fc2ec5a0', 'M63_adaptive_43': 'f2e428e72d4b33c18cdd991f4312001ef60fba28216e9cab062d50d4d75cddda', 'no_memory_44': '0715386a7d8ecbb36b8237396137028cf313753cf6944ee50ca90c769fbe120d', 'M62_terrain_44': 'fd505d831ce1161db919de559755c667123d793a94eb035c31b6c0f69fe6ea1a', 'M63_adaptive_44': '96a2db0821a54c632e7f0e22a039b73ba891a748051b055589e1a8a74d06c698'}, 'provenance_m5': {'source_sha256': 'abb1a696be47bc0336a051bd6d6f82eacce155026f152ffdbdabe578ff4c655a', 'm5_signature': '49bd441797a50c4de06f44626c3b83528574c49e6454d58ae2080c518dfbcd4e', 'checkpoint_sha256': {'B2_direct_42': '82cc40abc601310d8c557e5299d6a6502535e6e2c5102dec09f13d75c267ccba', 'M5_residual_42': '7cda2dceb84036c93d9c732cd66317545aab03e84f96809456688395608e2e3a', 'B2_direct_43': 'fae51a1d0aca0064dcc1784d960447e1fdb5151b6672941394967e6617affd7f', 'M5_residual_43': '896b8ce1a11b6d427f4208b8bbf61f7fad06cc1e33056445de92bde47cdd7c8b', 'B2_direct_44': '608180fbc216f740f0f81b356a1fc4021cb2ae9d706594a608e9058538c8c5ca', 'M5_residual_44': '65c3d49d973092aa45f34a3814c30b63b93d2de547db43cfa87c738c96b4da36'}, 'prior': {'weights': [0.8743807900781084, 0.5807712568253973, 0.7307152969026962, 0.4936254622267503, 0.4158018684514807, -0.22254781396981965, -0.11157981931740521, -0.21758781739866084, -0.1811976514433341, -0.14604035097410106, 0.010600656871040823, 0.0009524050587695535, -0.023103025694282076, -0.014187213027526267, 0.058827633835460906], 'lookup': [0.7591252907300747, 0.5016896602324694, 0.49236453149256265, 0.40574197796529915, 0.3943561212204595], 'center': 0.6017426710964328}, 'old_route_seeds': {'prior': 1101, 'train': 2202, 'val': 3303, 'cal': 4404, 'test': 5505}, 'perception': {'backup_sha256': '2c38918fd7465ff829e5f095a5e02206c562c924c64f53acf584030b3c229f11', 'counts': {'2022-08-30_siegertsbrunn_feldwege': [[[179821, 2374, 389, 1077, 1031], [8153, 752929, 19892, 36301, 3679], [4099, 9837, 160539, 48123, 14077], [1368, 37288, 19182, 959157, 385461]], [[178912, 3345, 62, 994, 1379], [8907, 754168, 12764, 40811, 4304], [4572, 10902, 173489, 41478, 6234], [1217, 31704, 24069, 943748, 401718]], [[175385, 7139, 111, 950, 1107], [6160, 742754, 27342, 36539, 8159], [5050, 8301, 170114, 45080, 8130], [1551, 29392, 25496, 920064, 425953]]], '2022-09-14_garching_uebungsplatz': [[[186862, 3547, 147, 1202, 798], [1246, 486904, 792, 65285, 2761], [287, 2, 624, 354, 68], [10423, 110417, 530, 1007384, 209981]], [[185116, 4052, 17, 1943, 1428], [1173, 475972, 104, 77266, 2473], [189, 82, 293, 739, 32], [9159, 90680, 122, 1043473, 195301]], [[187441, 2976, 35, 1439, 665], [1254, 474712, 252, 78317, 2453], [238, 35, 584, 434, 44], [10514, 96279, 549, 983154, 248239]]], '2022-09-21_garching_uebungsplatz_2': [[[64645, 0, 0, 251, 230], [56, 406093, 4450, 69069, 4388], [571, 18893, 1944, 32737, 4025], [1083, 73250, 1279, 851035, 215860]], [[64317, 76, 0, 310, 423], [45, 398375, 14915, 67051, 3670], [500, 13131, 6623, 33457, 4459], [888, 63912, 2688, 864396, 210623]], [[64608, 1, 1, 211, 305], [194, 392719, 17329, 69100, 4714], [569, 12974, 4196, 35324, 5107], [1377, 64774, 3089, 815011, 258256]]], '2023-03-02_garching': [[[0, 0, 0, 0, 0], [5191, 139765, 4166, 12766, 4063], [30, 12372, 2518, 15829, 201], [842, 61844, 10193, 275124, 22676]], [[0, 0, 0, 0, 0], [11939, 125555, 10868, 12333, 5256], [22, 9922, 3563, 17147, 296], [3187, 46871, 32073, 262552, 25996]], [[0, 0, 0, 0, 0], [17008, 126763, 3422, 15184, 3574], [153, 8778, 3991, 17875, 153], [4781, 55455, 21110, 260291, 29042]]], '2023-03-03_garching_2': [[[164539, 0, 18, 832, 516], [8975, 339365, 6924, 36523, 3772], [3322, 68859, 9554, 66916, 3662], [8995, 197386, 28950, 1042810, 159876]], [[164600, 0, 17, 584, 704], [17355, 306671, 10422, 49498, 11613], [2166, 59923, 13950, 70968, 5306], [7646, 129629, 50762, 1065532, 184448]], [[164654, 0, 34, 438, 779], [19269, 305406, 11056, 52605, 7223], [3719, 65705, 7859, 69989, 5041], [10022, 163371, 48065, 1051427, 165132]]]}, 'groups': {'development': ['2023-03-03_garching_2'], 'evaluation': ['2022-08-30_siegertsbrunn_feldwege'], 'fit': ['2022-09-14_garching_uebungsplatz', '2022-09-21_garching_uebungsplatz_2', '2023-03-02_garching']}, 'label_ids': [23, 24, 31, 50], 'labels': ['asphalt', 'gravel', 'soil', 'low_grass'], 'model': 'CurrentMLP', 'program': 'c9d5ecad14eb57332a83ef6e029042cd7a08ac435ffd646ee00339a4d3922cb1', 'seeds': [42, 43, 44], 'source_hashes': {'counts_CurrentMLP_42.npz': '9b6c3f536104c31ea7e46f237e35611125e806ce5f70a56c012ec6440ef15951', 'counts_CurrentMLP_43.npz': 'b70c5a72de9121e9c95aee567b576b803810958fa07d2f1e3daccc253f44af51', 'counts_CurrentMLP_44.npz': 'a57f8d3ddb3ea927031adec09e07e8b4f0affdab0555a2f51e46ebbba2987a07'}, 'source_split': 'M4.1 validation'}, 'parameters_sha256': '4f43ad78287ca810ede16bc6fac2d7283c0d8fd0ddb923ac0967fa4715b40e0e'}, 'used_streams': {'archive': 63131, 'train': 63233, 'val': 63337, 'test': 63443, 'gate_train_standard': 63500, 'gate_train_stable': 63501, 'gate_train_independent': 63502, 'gate_train_resurfaced': 63503, 'gate_val_standard': 63600, 'gate_val_stable': 63601, 'gate_val_independent': 63602, 'gate_val_resurfaced': 63603}, 'arrays_sha256': 'f16199abb8b9c762f21d1bd40207806fc02f4bc3b07bcb92108247f7062c9ad8'}
PAYLOAD = (
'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'
'2p9Vwjuz1biRR+H6/cP59lV3qB0dzm6afdljUwov0z4qOHqVCCoKQ8UJN3ah72M1TCwzRhaq4YHPcFRQVECl8KaLmpm24B6hw2mb'
'/utJ4bnJA8tMKOfdC3FYeSb9TtdFsz+7UD3wOXnt+wFvAhJwwa2fVLd7FeXNSSG5Xkc+b6HBdqUlMEj9A6VJPaFwr6G0US6FlunP'
'wMuvr4ixgc1wd70Mms2U5okLrHCYihQWnMjCt+75LNmVBYs3yuJdj14aktUGCxQ8ce2Mq+KZNXr41ztN4ixXnhx4FWrGqODdQw48'
'2fOGMFdtHecq9cBMdV+0UVAG/7pYXu1cS8ef14kN0X9Ad8lorBr3C5pPz6IHre8lT38poP3i7eBeEoNFpbps+nMH7juyUCh5mcu6'
'5Mmupke5JCiGi7XThZ7om5Uxevm47nQeaj79xSlFL2jIo9sg5ZbIYYovwOLLOQrftUpSv3gqZvWacdvXWLqmO2pazbdaiJrSw31f'
'7WWFsNNE933J2SwXZ3jLIR6WrTp57w6X+l2jK4fKBavVbTRCejL77ewEbQWlaZ9OpKPlyxH432bi/wBQSwMELQAAAAgAAAAhAHrr'
'5c///////////xkAFABNNV9yZXNpZHVhbF80Ml8wLmJpYXMubnB5AQAQAIABAAAAAAAAVAEAAAAAAACb7BfqGxDJyFDGUK2eklqc'
'XKRupaBuk2airqOgnpZfVFKUmBefX5SSChJ3S8wpTgWKF2ckFqQC+RpmJjqaOgq1CuQDrgd7eff91vXYa3OhYk/kf4F9MSaO+w5O'
'/2lrWrXJ9lmE876VYYW2cj1HbW0n/bL1W7XNNkHI2M5x4sO9J9Zts+1/zGd3uNFv37EnNvt+x+vY8li/sf3Ks3fvrhptm8rCV3tu'
'WF+xicwW39c++ZGteuxPW/t0g32rz52x/rBlzo6/kxfZblofYSfR4rJXgS93b+9NYTueiJd7Fy9Zu1f94rw9DZeD912qnG1Tk/hz'
'75W0+TaztTj26D57aPN8sv6+dsH4fU/3LrZVc7a104y23DdrT7tt92XBfU4Rpnt0tyjandTktVO767hP4uEmW+sMK1tXF3bbf4+i'
'7ObYzto7rbh9b0khy75L13Jsjk14ZgsAUEsDBC0AAAAIAAAAIQAQlaAN//////////8bABQATTVfcmVzaWR1YWxfNDJfMi53ZWln'
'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'
'+zl7Ef4fUEsDBC0AAAAIAAAAIQCpMAXK//////////8ZABQATTVfcmVzaWR1YWxfNDJfMi5iaWFzLm5weQEAEACAAQAAAAAAAFUB'
'AAAAAAAAm+wX6hsQychQxlCtnpJanFykbqWgbpNmoq6joJ6WX1RSlJgXn1+UkgoSd0vMKU4FihdnJBakAvkaZiY6mjoKtQrkA66a'
'v0z73Euybe5KRu6+7L99r/jVGzYvFQxsdv9O3muym3Ff2c0Jtu8vs9mZZm2xXqs5ae8jKTbbVeHBtut+quy6c/Cd7Unl9r0v7jzY'
'/Zvnqe10jjt7Fwrd3ssXa7X3uUb7XlHFybYzpq+11bM6t5dh5Ya936yd9ogvmLg3hnfbXrPMjXsrjLfbNki02TJ94La9qNG4J2oC'
'7z6Zl3/3zPRl33P7UfNepqJjtiI1z6xfqNjtfnfVx3bDvXLbeZ+W7H24JNTmTAz7vuI+i71zTdbveXF2gW11Ftu+FVmnbQx0GfY9'
'+ytly8+w1caAJ2PvMj8b24+Hj9lGCgfb7vvxe6+BqNxe6T8fbP8GltqI6S63AQBQSwMELQAAAAgAAAAhACEUYw3//////////xsA'
'FABNNV9yZXNpZHVhbF80Ml80LndlaWdodC5ucHkBABAAgCAAAAAAAAAAHgAAAAAAAJ2X9z/X//fGjeyZEdGySpSKBl6P8yxJStGi'
'MhoqSpGshrQoM6MIyUiJkpGQ8XqcZxm9yS4rRKWMEkokND59/4Xv+e1cv5zb7fxwXfcr0sLKfKs1L89JnrMLDjl4HHRfYDhvAXFc'
'vmDRvAWOru6e7vbH97m6H3L4P329vbOHwz/d44j9CYd/u6ae7qJ5K5cvXDTv3Lz/54jK592i7PM5qGmUxLX86MkZVGiHMgMdVOWR'
'wI+SqTT8nSwWVfIz8dJx4OwYbni14TrOdj0Ff4UtIHtKHhhVMbApicLdchPIH5JAH2fep158LDTbhXENkk/Q2NO8OB7sTZ1M9qBj'
'ghH6SrgX868OhYmZj6Craw0cP1+IfflfYFtVLBgdtMW7S81pjHs/bJh4SwLvHIWuDfpQEvAQ/sw+AhnaQoxsUjv8+HoeY/mt4Uf/'
'H7qG+xBHnqRB198aWprniPfUv2LA62p0fBxClM+PEU/zZLB8og8ZvXKMjT0f+5RfHTf5HgXNu8NYwXkNRu/sAW4wuMz5GszKsoWY'
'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'
'70WX4nfHIHAdEuJcK2ZDycoSmmMrwY4tqiLRQ++gb7CJF6hhiu0bt9Emt0+QW54EX6ZFYFrGP742uY9WdDrLOPoRR48UYsjst+j3'
'yY2qbY+EBGlbdJy/CVXDb0LNllC8/EaIrR4xoCh2G99qxZGh59n0ykVGdT+HgXnyWtAQV+AOtLaCjpQ1J7nMAK70zmQeZ+7Co33F'
'9M78OLi0cTXgMgaS/WJcVNQFlBaahG6bw+AJ64GpptNByiYXRBd2A9uzAL3Vw3HaXjGuZrMF0VppBW6TbMjz6j7oUrfhbMqHUPqF'
'MKuJaoJo+e3obBcKVHMKS4k5W5lwajw52S2LWxQmcM9H1mHjAlesar8I5T9n8YTDy5FXehDuvahABeUglvRgJX4+eAcMpw3TC9lp'
'JInFEAHNQTjwSIT52mnDoZPjmLKXG25R76Tl53bC/wFQSwMELQAAAAgAAAAhAK3gH9n//////////xkAFABNNV9yZXNpZHVhbF80'
'M18yLmJpYXMubnB5AQAQAIABAAAAAAAAVgEAAAAAAACb7BfqGxDJyFDGUK2eklqcXKRupaBuk2airqOgnpZfVFKUmBefX5SSChJ3'
'S8wpTgWKF2ckFqQC+RpmJjqaOgq1CuQDrikrxPdWnX211/3Nsr0drtNsu9r37k36dn+v0MPfe/KsH+9tPbjOlu0A074A91l7mwpO'
'2y6yXrX33OYntooPrux9t6p675+0yzYf2/bufSCVaTvphvpeQcUJtnJnT+/9v6fF9skLd9sAhhe2m5wf2F4Lm2Zbn7fV9nmg6N6+'
'tOs2F7p27bV9UWW7O/DmXr737bZ5JdusL62T38v0nXFfQP8c6+ryUlvNa3P2btCfuVdWStl2j0+dzbdZ0/d+3n527ymJDtsbd2ts'
'i9Kn7Fl6c+5elTnTbGsuKe6dvNlp7/aJRnvdcjr28k96uvdqx3zbhCCTve6TvG15nU7s3lRyfK/hqm7bXR2HbVX4ntvOeMVmAwBQ'
'SwMELQAAAAgAAAAhAM+0Jtr//////////xsAFABNNV9yZXNpZHVhbF80M180LndlaWdodC5ucHkBABAAgCAAAAAAAAD5HQAAAAAA'
'AJ2X1yPX//fArchWCQlpapFUlPfzvFKkJKMhSSpFGqQURcMoKzN7puwdUsb7eV4UoiJEQqWMJqX4ZBT59vsXfufunKtzcc7jPE64'
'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'
'Ups5Djxml3sPQ96EVDhtLIJpGRHM5XocFv/eDz9DxxN+SyBlLSOylrXnXv+dTZq8E2sOusuy01Rxoek3Zgsv2XtDFdj/nzwl5qTC'
'fT8JUIr5zZS7RlK+2ytme7eev95xDcfPWwoXp0RSiagUdtefYdvvzoDlcUng/ckSZK97YVNAEste3gU7B9fygSutcXAcJ5wy+iQd'
'/cf7xxAJUp6bxKtLObF+hfdoc2ASzsgZAf0vJtN0dz80HyzmIvK3sLF2p+ne4Uv8BlpGMzzV4X9QSwMELQAAAAgAAAAhAHqsXa7/'
'/////////xkAFABNNV9yZXNpZHVhbF80NF8wLmJpYXMubnB5AQAQAIABAAAAAAAAVAEAAAAAAACb7BfqGxDJyFDGUK2eklqcXKRu'
'paBuk2airqOgnpZfVFKUmBefX5SSChJ3S8wpTgWKF2ckFqQC+RpmJjqaOgq1CuQDrgQ1s32aX+T23XhxYe+39Tv2MfTa7Ts5S27f'
'iYZlthFZi23l023suq792lus4Lhv5xcvOx6GMFtbTX5b2W5mu6cN52w9uB/tfXP80N79KxP3dbz5u5fnteTeb1dl7H5citu3fPPO'
'vZMaZO0uqe/b+99fZl/5shrbo3/l9zFa3djrbi1iV33ura3nqYt7n6p22Z6oELPTV5++V/1n4D7fLZJ22duYbO32GNudlk/a96lD'
'eJ/Gqfq9gmtW7fne8W9vm6Wsba7SWdtuyxM2NjVttnHWc/ZtfMpod3Qev+0H1ic2G5Kz9i2J0bNrWJ2+z2WDls3zWZf3Tjs31/rA'
'N9G9vRxi+46GK9kFMb6yLVjduQ8AUEsDBC0AAAAIAAAAIQAmw1f9//////////8bABQATTVfcmVzaWR1YWxfNDRfMi53ZWlnaHQu'
'bnB5AQAQAIBAAAAAAAAAvDsAAAAAAACdl+lfDs7XgFuVdqVNUZEKERUt95xRSH1RSJRsoSjKFhWJ9o0W2lQqKUSlElruOZPKVopE'
'luwSUpItsv48/8Iz7+bMm/mcmXPOdaU4LXVctFxUJEAk2NDTy3/9DkNrXUOywdzQWNdww9YdO3es3bJm6w5Pr/+Lz13r6+/1L+7v'
'vXab17+90QxzY90Z5hOMdUN0/59LpmxFLewxcsQTw0vZj7xHqHH7IE741YkOn2IRs0Ro1uERND+sEzuPWwu7U0+yTM1J1O1jHxwX'
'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'
'Opo6CrUK5AMui3+T90oHnLdOXFm81+oq576bWwv37vn9fw/vTOe9E5dn2R7XWL3H3fG8bXDXFZtULo59FTv220jXXrKd3Pd271+3'
'f3sBUEsDBC0AAAAIAAAAIQDHFnfc//////////8ZABQAbm9fbWVtb3J5XzQyXzQud2VpZ2h0Lm5weQEAEADAAAAAAAAAAIoAAAAA'
'AAAAm+wX6hsQychQxlCtnpJanFykbqWgbpNmoq6joJ6WX1RSlJgXn1+UkgoSd0vMKU4FihdnJBakAvkahjoKhmaaOgq1CuQCrq7s'
'xTa7+N5b70/ZtMdCwGhPvRLPXvlGtT3TCthtl6x7s2uBpfmeCuNOmylBbTb7xf5afc9h3eubOMNKXm2uzaLHl6wBUEsDBC0AAAAI'
'AAAAIQAX0tGv//////////8XABQAbm9fbWVtb3J5XzQyXzQuYmlhcy5ucHkBABAAhAAAAAAAAABIAAAAAAAAAJvsF+obEMnIUMZQ'
'rZ6SWpxcpG6loG6TZqKuo6Cell9UUpSYF59flJIKEndLzClOBYoXZyQWpAL5GoY6mjoKtQoUAK4DhSK7AVBLAwQtAAAACAAAACEA'
'lTzgvv//////////FQAUAG5vX21lbW9yeV80Ml9tZWFuLm5weQEAEADYAAAAAAAAAKAAAAAAAAAAm+wX6hsQychQxlCtnpJanFyk'
'bqWgbpNmoq6joJ6WX1RSlJgXn1+UkgoSd0vMKU4FihdnJBakAvkaRkY6mjoKtQrkAy7nc/fturgX2W1k3W5zZJmj3WphftuTav/t'
'BAUF7RdvkLL/dKvR+uTkPOtq1Tt2vqlOdomrje0NwhbYHTRPtrv+v8zmXiyznd2d/TaCu77bzT6y1k70oIw9AxAAAFBLAwQtAAAA'
'CAAAACEAy71bZ///////////FgAUAG5vX21lbW9yeV80Ml9zY2FsZS5ucHkBABAA2AAAAAAAAACiAAAAAAAAAJvsF+obEMnIUMZQ'
'rZ6SWpxcpG6loG6TZqKuo6Cell9UUpSYF59flJIKEndLzClOBYoXZyQWpAL5GkZGOpo6CrUK5AOuKU/f252Yst+O62KlraVct52G'
'zErbaVPX2fV9XmHX/1/OrtFyv+39qDu2B/uX2yWZT7RzNn9lt/nlI7tt2hvtJL/7215pLbV7OqHPtvntObu+4sN2lo16dv2HvtoA'
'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'
'TZzPsg8AUEsDBC0AAAAIAAAAIQBLJt6i//////////8bABQATTYyX3RlcnJhaW5fNDJfNC53ZWlnaHQubnB5AQAQAMAAAAAAAAAA'
'igAAAAAAAACb7BfqGxDJyFDGUK2eklqcXKRupaBuk2airqOgnpZfVFKUmBefX5SSChJ3S8wpTgWKF2ckFqQC+RqGOgqGZpo6CrUK'
'5AKuhbUKtgt54m0r2+btOcMttsf/8addC8v/7ekV07G93cG/W8H8wp5TRY42fpvKbQy5AveylynsNQgOtBbk0LUxUJiyGwBQSwME'
'LQAAAAgAAAAhAHqFoq///////////xkAFABNNjJfdGVycmFpbl80Ml80LmJpYXMubnB5AQAQAIQAAAAAAAAASAAAAAAAAACb7Bfq'
'GxDJyFDGUK2eklqcXKRupaBuk2airqOgnpZfVFKUmBefX5SSChJ3S8wpTgWKF2ckFqQC+RqGOpo6CrUKFACuiqlOVgBQSwMELQAA'
'AAgAAAAhAKLW9jv//////////xcAFABNNjJfdGVycmFpbl80Ml9tZWFuLm5weQEAEADYAAAAAAAAAKEAAAAAAAAAm+wX6hsQychQ'
'xlCtnpJanFykbqWgbpNmoq6joJ6WX1RSlJgXn1+UkgoSd0vMKU4FihdnJBakAvkaRkY6mjoKtQrkAy7nc/fturgX2W1k3W5zZJmj'
'3WphftuTav/tBAUF7RdvkLL/dKvR+uTkPOtq1Tt2vqlOdomrje0NwhbYHTRPtrv+v8zmXiyznd2d/TaCu77bzT6y1k70oIz9YvGs'
'3QBQSwMELQAAAAgAAAAhAMAiWqf//////////xgAFABNNjJfdGVycmFpbl80Ml9zY2FsZS5ucHkBABAA2AAAAAAAAACiAAAAAAAA'
'AJvsF+obEMnIUMZQrZ6SWpxcpG6loG6TZqKuo6Cell9UUpSYF59flJIKEndLzClOBYoXZyQWpAL5GkZGOpo6CrUK5AOuKU/f252Y'
'st+O62KlraVct52GzErbaVPX2fV9XmHX/1/OrtFyv+39qDu2B/uX2yWZT7RzNn9lt/nlI7tt2hvtJL/7215pLbV7OqHPtvntObu+'
'4sN2lo16djNurLEFAFBLAwQtAAAACAAAACEAXcj9f///////////HAAUAE02M19hZGFwdGl2ZV80Ml8wLndlaWdodC5ucHkBABAA'
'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'
'd0vMKU4FihdnJBakAvkahjoKhmaaOgq1CuQCrsn7vu49yOFsx8dgZ2cf0rlX9Te/HR+but33OIt9jrOT7DbzK9vx69nZdep+2cst'
'w2Jnk61pt9wtcF/y2qh9k2NO7wUAUEsDBC0AAAAIAAAAIQDF66Jn//////////8aABQATTYzX2FkYXB0aXZlXzQzXzIuYmlhcy5u'
'cHkBABAAhAAAAAAAAABIAAAAAAAAAJvsF+obEMnIUMZQrZ6SWpxcpG6loG6TZqKuo6Cell9UUpSYF59flJIKEndLzClOBYoXZyQW'
'pAL5GoY6mjoKtQoUAK4A5xf2AFBLAwQtAAAACAAAACEAFWecNP//////////GAAUAE02M19hZGFwdGl2ZV80M19tZWFuLm5weQEA'
'EADEAAAAAAAAAIwAAAAAAAAAm+wX6hsQychQxlCtnpJanFykbqWgbpNmoq6joJ6WX1RSlJgXn1+UkgoSd0vMKU4FihdnJBakAvka'
'huY6mjoKtQrkA64L7wTtJSq47E+q8tizByyz1/5w3I4hM9D+j22gfftPLftNmxnsheJn2k6/9NBmlzaD7cGCy3ZWr0QdQrgnW2Wf'
'jbIPYvpjCQBQSwMELQAAAAgAAAAhADRRYd///////////xkAFABNNjNfYWRhcHRpdmVfNDNfc2NhbGUubnB5AQAQAMQAAAAAAAAA'
'jAAAAAAAAACb7BfqGxDJyFDGUK2eklqcXKRupaBuk2airqOgnpZfVFKUmBefX5SSChJ3S8wpTgWKF2ckFqQC+RqG5jqaOgq1CuQD'
'rkUyK+3+qGTZmdz4Z3fWstJe4GupnYb0d9vpFYJ2YSw1dvJ/1trd5M+1vZelauv574LNvB+P7DZatdhX/BezWXOmxz5ZOcAGAFBL'
'AwQtAAAACAAAACEACOrDOf//////////GQAUAE02M19hZGFwdGl2ZV80M19maXhlZC5ucHkBABAAhAAAAAAAAABGAAAAAAAAAJvs'
'F+obEMnIUMZQrZ6SWpxcpG6loG6TZqKuo6Cell9UUpSYF59flJIKEndLzClOBYoXZyQWpAL5Gpo6CrUKFAGuAOcYewBQSwMELQAA'
'AAgAAAAhAD1rrhb//////////xkAFABub19tZW1vcnlfNDRfMC53ZWlnaHQubnB5AQAQAIALAAAAAAAAqQoAAAAAAACdlOkjl4sW'
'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'
'cHlQSwUGAAAAAGMAYwB7GwAAEQ0CAAAA'
)
VOTE_META = {'archive_sha256': '4fa2bbd3cacc1bc9fab24cd885a5c685f88f32ed4e8071e9e35242119e2faa6c', 'checkpoint_sha256': {'42': '34123130b9904aba82c0fd8bbf348cceee8a1b994ad615f586034b38e39c6035', '43': 'fba2e5e013d6283c7c2e36dd1987553f23edcafcbad56702b2a329ea0402b250', '44': 'e36c895109d7ad386a9904794f69099c5523258e08ea6c0700cb16d2ee260ac1'}, 'group_counts': [14590, 22808, 11542, 38682], 'bank_sha256': 'b074a1b439fcc6e5d7c1a0f4880f2b77b21c909436df150c6246b6e1f51501cc', 'group_key': 'ab03f3461982c726cee3ca31a9d92b125d0b478ea28d5cb753962907a9e61e23'}
VOTE_PAYLOAD = (
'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'
'ZZCnNFwyeNOT5UqFWmMEzk8uaFA0QOlR752XNY1mRKmiOS9SkkI7252oQujmTiFPZJJX2psshK/8oOU5acs46lMJQTr1tK+pz6pi'
'wd27n0HWoMHd4PpdtU2fk4Edhy7I6twRMgy85cH1PG1QCd+mJD8NqvQbuFZCH2TLt3lDRRLydjJb3G7DGuP6j9IhgPHzZwIL7Izj'
'lAvFlfwmcy8oiOJRAEXG61JVyXzOHNkuTvfW1rEybfRIqWCDBm8L2KpRMObPj3wxmLVaoRFBobVL/eRix2EyTDYvWsgw3bAe5jqo'
'EJ5dLvQQoILy5RZRNXfyD9zP0vCDW7mY2TKKReYq5gjw2CtSVj9D+RUbcmkKY/pbxW7Jypv6LQu12Qd5PVO38R3RIvjooyWHfFZp'
'mDF4C3zNwzfDjYm0jIfeDzQfS/1rkJd2BDk6mfmlC83W41Mq51CslZgrqbxZtJ3GjvMmEYkH8mt5RaCY6kHjba4oxRjxylQTEeMj'
'QZkbMc3C16BltrzXMLbckkuDtwFB6cbGuNGD7slH0W61tPmPw+8tDLw3V8D2C483Xi4ksPt2pnudzUE7ruSXVBalioBw/29Uwb3N'
'gzXVRtXIMmlPI8ww58JHuhvb6Y+TX5h9mG+DhFpGZgud+siNAD4slqLIBZAcSo9bX0iwW9RUWm4nx41x3glGOWOoa17X+frZde5b'
'+3BUqWOZ0X3G5it0BiZBP/pDox82SkC9L8hcBV59huWnaLXsdsWnjQiZL/OLHsiv1FWTF9+WPN6IBfO3SSq6Q+rrpJGkIE11PwcY'
'Ifzxa/wgt33tG1wGGxJrm80bJOAls02EFaEymkMXQvOv5XQMWWEWV16FXSQnq4/4nUovqApP08Lz37rRAEh+MMCwP+7k41B0u3Ck'
'Q6GBCXFQVZ/2h7IaIn8VzBsaUsXzVOHFrD2gKmjlIvKj63s1MvxFSgWnWSEgt1ZAlgwnXuGLGMQzX7RT35avBSMjsSUgwLZMp4+l'
'tMjJ0IKck7ebCyqNLF0B3v089/JZpSvtP2NJC0n7+4zLcLMKfAbt0G8ZGZ4LtJxR7nK28fQRF7cF3EDOdn7u5ynclkj4eDXhtTn3'
'ujucS18gTKGooz2NAvs7PC6zrnzhTeiZu81nRZHzoVtyzqdd3TKRMBQcLCUidDBVBeSCZsA97f/Qqs3w6XX7ups7mbnso+35Sth8'
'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'
'i8N23By24//7H//n/+F/+l+my/9z+c9///f/9C//2z///b/729//y//93/z9H/729//wH//5//rnf/w//9f/+M///p9ev//3//h/'
'/Ms//fr9X/73f/xP//Tr/b/61//u3/67//Yf/vav/+Fv/+a//oe//b9/y//7V5df/54V3O6/wPXR/SYPl+ftcrlfug8Cpq8K5FXy'
'4nUjQKHRou637ulrMhqjgceVmhoBvyr4+pXv8Xq4vuq8Xr0c1A5BTZBEK4GGvEpaaYw8UTvkw/XxKmFJLOXJkxRfElckH9Mry73D'
'ZfoSrv4C061+JSTNVylFqixACCHtmGakGgZI2yQHXqUJaKA8AbXCUCm6it7XZAgh2L1b9AqohJVCC36/frstWF2XD/kqtRwJ0QsJ'
'dbR4IZ3wQ0uCt4ci3hA4JAZDCdNax23uKUiMHCCn3yCqg8hJjQkQCFKsfcbQQr0sxTf6CfSjHk+UFPrVbLVfrZdMX6PyUh5qPSkJ'
'A5l88dZwSQm/314CVJvJ5BdoPmLkMnFMEadHHKRakbpnV6Eq1Fpeszv3gPnUl9z8joTB5nOrurzMv6+XvGHhoNIZUowBWaMGOicB'
'aoIymjUSel8QSnHfxAqvhD19XdBopNaUjajU0fBqNqEXDR5o2s+3eQ4WJGdMfdlw0fOFMPfaA1UI0UK3XpYPv0VRVpAkaXlpsqFs'
'Ij7tQsQBU1kY6oP5zMPnRVaHRikQVqcxIgQv+JKE61Lb9BWYRCSHLJ2NdZ1J9suzw0z52vBXYVnDX19EX7DpbmU57eUwhyCSdq0J'
'tLbox3EaFDoRvV1uRdoL2b1FqZBd2lGeHmVpUeVK0mH806TTp5pGEr/jENW0LVmqNjxp/NDWnRpWKAWs8BNrgJarpW89ar8pLX49'
'3V8d8+vFjV913q+C/qvixzT/n+VPE0B5oEmOGoju3O7kpKKu5CVHI3C00yT2yIiEr6WiexllSos6ciJvGdKo3iqOsrMGtvdb3c22'
'xOmo2zawYIUaaQsLyWOWSQPB89u9vOY3XhXMq5xXS/VVfLOHfYGu/woNKkn67f6FRpWuy3xdtLa1oI5mj2vVYChipW39tAb+qk3Q'
'l/HnNaZMeJ3ZZ736eekViWcy9HmTnKEhwky3R69Q6dcyT+HW0Om2ASmA1CrmUCdL3euLuIIkjZXm+OnT6lwg6qrbMrocWHLT8NWO'
'Ey9q2kkrmnnQ6Pn11Wkbnkh1L3Y3LOoRahIrOEMk6dVsYPPVSjyq9VpAwonnaekuwnOtZAzos7Av6bgodN8XhdSm2vJ9jIQFFFvf'
'BsigKs/z+v64kgfB2V8olOn05TtQ8gccCmQO1dcqHwD9glt+jmTDm0BXKbkLUEUHAv2McHtR2sqcBszPs3sEdTvydVnVCxxQkWwY'
'ZeHz+ZZXsOxY7EXmnwxwanlc8486w/wBWWCoLAZgbOE3A+ndAJtKKVqXqs+JZnPUldA41PaKjJuqsBSAVk3eM3lhMsGbZbMo7dzl'
'aPCO8Q/tf7VonjQxXGhH09R8/Eiv+G1SlBRkxKHlBdD0RVo7XuB267rZnea23iZm/krEplPBKClpwYFCTRkiAYxWZBYVlZdAUSbZ'
'YViUIo7WL/PSClpPlbBzSYFs5el6uRYLpUn0gHpi1iCoRQ2v0wXqRNdiASLfnwlHmJKSCLxiiPOFEM0XAKHWDEroeCDKRtH9axJv'
'FuUWR3ZedkK/+S+gnuGSFGuygVftaIZ+I6asM7Q1r7OoZtKqJbv3NU12BqQXxh5Uq7clIrY84wlvgKGB5pfaxkXRmpxm2n8WWJFJ'
'XxhSDA3kDdj17f66B+woWV36LUCVBfdkvgGpVanAJYf81OgjxRb23h8mRoFplny0Ihl1LCvLhsa7i9dLmdUYr0EEZ5CX+EJ9tzia'
'RDSF7RdHZXMo+BYtTD/Wd6IwlCJfL0sjVxCUB39hY+oNzRZpWrYONJnsU1+f7MdvtYTWQvXOGGAP4/0mRAeKjwIDSTGvFnOg+PEo'
'BqxPNQbr3U7k1YX5iUBkHnaN9JWExpehA8F5FVHJdEx7MhoBw4JjJqAtIDbmbJyJ6X1jXvjZbCzAb4KDpBBHnqvT0NEMeIe+TsDn'
'JEyAcFDIucpLgeQtBg5GlUm7R3lNGMoh0Py9/aotenFgBFx2q07bZiV6RWkMVnRklDkj98JXLKHQyqYIt47qXnfp7RgLuuO+djMN'
'Fi3W9JjtNRpi61jJ47VYEJXtkjyhKP8QZDsQaPa8l9BMxYj8sqaUPRqrXhIbpZq8m7bEl6VzbulCiWzRvMCcjtejSIIQgf1g248K'
'uJ5ySJ0inT6qYHioKuW1ngJwbGOgpMiPf3AOTM5g6OxHtwjTWDcE/YCPAIEb81rmHBgJVKtWTUThJb6nMa2nvExKIvhb7L1VcLD9'
'xjpgXtmUHIelIW9eLCpwigoo04nTXkU6Q+XRdAc2wL2qDTc1Pw9oCetLiSHogq7MjMWwXDt8Xm35GlffJLsDfwO9G/hpLfcprsmG'
'wJEVjjyf1/wA7aN2BVoSTPTa12j0BgFmKQeSJLC8zB+vROl8dF46HtWSUGJteDDPsc3KNddLqu1XoTKWyE7tsb7ckllT1MJbfFv2'
'UDIF0FOyiplpPmaLrTdmni6j8vHtOEZ/RaV0y5RfS+0l0JF8pWGTaCAQ5XVkKmdZ9fW2otLz2YO+8Bz8qB6LK8lVtXJMTa7a2Vh0'
'Dddhn+eLCI1Nn75QECKQF+lmAXhxwkeDXJ42gtn3263tmDpaunQncdfL/eX1fL03hz7XRR93qwGg5ldm52KSUgx4SffgIVaOdGsd'
'IvxFA1bRlQ9loOjyYgS+jcq9+hQzTUQB2rEd7JIL6Tq/t9lT+kU/bWyfZs/xZ1t82/1S7u1ka9q5SQ+Id2UJU9p68ZVOmqG6Mv1y'
'KTwPBZnqEgvfWtTMsGOgRnS/qv1YsSpqJi1UVeDcvm/q3CPAI21sRwFmUSDTIpOzZaaW2I8xozRfNXzShJ9KHq3CApQ3gXB6WnTY'
'G0vByApvYzqLNvP6A7L/NTAC0w8Qb23cWCsqShBT2jeBEnDEMAEtasTp0QQ12QLUFi/dYNUS5tDmd2/EKC0P5iPieUo2IMoDxZ9r'
'PYUSzzEirXM1+gXTojZZo3iocjAp0cKQvmK1Psy64BECgMorAhvgFYkpbxWQsiSuLb9ebpZSwhwn6yANztyaGEd1npnYW8fEqsNP'
'i6nzawk0NcShHMOK22uCLCZa7l/dGbET9BLU6XqtLSfEzW6ltReHxeNX9JQSO6c7rBlY0VUEWdNEtH2BSRDQ0ObfWgd61LU53K1f'
'y+mL8OO27FdrWa231ahgJ3TRG0uvqGxMOoj+wmVofh0dB2+05/J1CYnDEgtXISSmr5dyCke7jksjjiAsefeTbqTuiaWoNkyEJldm'
'LzPl+bIWsED/qnUwbYk9smL4ShEu6KvvkqB5NyAb5dISm9o8wtT3MPKXkgtraYR6XJRCl9fmd7xSOo3TS2iUxzVYVA8oMWEV0a2B'
'GrS96V12VDSCX30EvjOguFsZYAr7KWC/s8kSqefNJO7fSWbEHfPxWkc0C2TBFD2+30CTjY7K0B3o7mcoijkZfE3JbcVWnE1FwHcC'
'kBJFBFIBbHcBrB7eQKv3DkEQEphHfAPGvwOkR5UJG6I9VcqjKUjmnHAyNcw68mhsPLdKpVbe6Kn/Om+RtSGDc+ygYnMOSEUFol9q'
'v6fGAovsvpPjBqyiHDwwsZW3CftulnJge93P03LXx3mxuGwAUYGsBY6/A6Y0GwF5sL+XGp8HuwPcmJqiFDh0wTI6RRShmRH+9f8+'
'/+qIGSLLQuDa+Fdwl+r0RkWUlyOKxk/kZel/ny7NCeWWo7fbpR4U1JIptbk0eiy+D2ZegOtDmgBatZbkrLtrtHjz6rOWtOAC2ti7'
'QD947wKwldw6fNG+G1+O7ltmYJMe5PZRWvxrXVTorXLQvADo6OafB+jaM7MJ9+Wir7f52AnARsxcyW0E37OojZUfXah59YKf+Gta'
'DUm3LXbbqeC1TRDd1W1/NE7zSPIo8DbVX3RK1W4dLEA0gtNrXhf7rFXZaN+rcVa5LtFIHI0y375JaJU6cj+myimKhGUW0NYL3yXv'
'9AwFaEXpSMaAtdyXh9tiE9d9rguMaYnPpWVeJnU7MBFeyXqWGmOG/msXzI/lFiCcoRtE1IpqhyCkaE/OVwBmNZzcDsJVSSfqbpN0'
'frQ3U5o0a3//tSckPal5tfBuJk1AF60mWvbQ7KxtZeg+FaeBsjIfoyhoomf1I7NpnZhO5VaYW2c0VNuCRb62Ru9KffE8GkzSjk/d'
'Y2+LQS+YXbpiRyBINjiKT3ZA09u/k31jpB/1WPGazRLgA4HVlhZYswY5zewHpBKwjr+xQw5UPq+IL+6pkUYJLQSfkne2DKRxc82D'
'ewDq/X7aAZR/86JJiPcrmHack5y0EhyAw9VEkk2ATNbz4HfUGKasDkziIB4PxbYWsBGrzxPnB7wPyEMu23nbyHxgk01AM67/AT/g'
'YEAWv3uKKgr9uj+Fcb0mxfigffWxkntxp+t06/bS60BZT8LUtjz9erxfplUd3u1+GTU9r//LmNDaXV8nvEoYyjVMEXD2a2qRnG3Z'
'KQOdRGVYRq6ScyHiZKG4mCBSQ2nMdJ3B9NpeYgkNE1KT3cz9HrPZPEpqEyyWZl0vyjodSzNEyl1Ay9qR+9O1JlFL/lCXnInI/nmf'
'BkybTF6MDBu2GdBbBszj/EOejc3Xbj1fSm9WtXTF6EZA7/1b60GRbuAeGmhFaSGDA1gdw5RoUaajgIazKmF+Zqv5prDi+gVN6STo'
'4jR4DzVmse0P1iGyz/qgZp7tF15x4PJBjFhk3VNoH40cQAF9ewk0Ro8LwMv9Nn5N1RtFY06Rqsivdz0H/LVYa+0XleJ3D3AgRqWb'
'fj/y1OjXFB5pBcx/gsoBlQvBFqnCu7xCy6mW1L9jjPCDO30eyMOMbiYCzYqkIF6BuHya5wbP6rzoU0gelGGzybt+eY6DfrSByxcS'
'6lRRAe8wxLlkAfSwL6619R0uzM0amHDWTn78W2s2eDL45OgAluzFp9XXzPp6Gr/KoBys11uiqt7uNQhsoh8NXpzd1xWyuoQdEpOo'
'mGuQcVlAIaMoPdas+qH1avPNpgZEJc6ywPxhnuj4Qed8wNTqe6IWm2V5bSrTStZaREiS2mDqrT202DZUW7S9pqVE1xeKC/jlyQ77'
'UxM7BsHe9xzN+Js1whk6BmqCNr7QbyAimmrGee8aWOIU3e5GbyQuUL0krIFLXrSSzTB/lARb9WjJZg84BuypA4/324q6UgPRqCAp'
'JIe8JuJ+ZEYPZ4RS2BhOdgitQkuFlO2lT04q5Rwh2gbe5nfIF0fqADEGD4hCTpZOujFZBRq76+sQnITy0pUeRwNjYTicPkCnrBmY'
'CbgvV7GSxGKlThP482KMKtmuMRB29+Utux2dNIPJ1XmhuMjU0ectnUcDTV9abb5zUEVs9KV4t9bYtNUISlNzswjl7QErz0xc3HpN'
'BsvfW/TuJNKfoJcFg0jQ3lmZY+bB0qYINGoI+GAssuZdDBVla4q0ivB+zNUBGjUgSKOHbyPj17r5HgJnmsTSmAcASvYDhXqm6ZdM'
'HQLrdq1/bKck47Q8U+xUGuXlN8x5gdg4ZkUbQXQJS6FeU3mp0X76+MJaO80h7y6cr5hSp/2mSZyWjXo3neHQVSCUg5Ckoigd1Ut5'
'zSbIK5pAaGgDvNmtaAAABpp2j3y0Ne7Jh/y6eFRPxBNjAAjk1Yqiu4SOCWVCp9QdOUU9K5qOYowyuwiUEMf06heF11Le9TqfxpQt'
'ACUmdneUHOr1otUmkaSvxCOjRZS3qIYCvv/+V4DULXx06+BG0QhURKsMv4EUVXmHwDYAndgPsreI0KI1bE9WgV+fFRq9IjoJ3GiD'
'Yad1cW7oTF8tEbVLDyCuUZe+0hTzNTXh3LGiwPSJoPBmtUVX/zXVfbfm00V81L7e7hWNawkPT9nKycV1qvys2Yai0LFpjNWinWtT'
'dPSUR6O99uqDuq0vp9uPi+0hCY+UEihBTNLqogchfxnj5bnEmU30BamthH8VK73LbfGKKfUKzlo81baBl+U2QJGr0SgQIXCL1k88'
'cESLOC1D8+3W+Zbdrx2tQHHS9tBaD1j5s7g83G9d9O8o6a6PZqnbBqpNAVISaY6joygLmfA7XNw6F0GlX2p8QweT88ZfrBDL0dZ5'
'7rIQm7p4145BJs2e8qzdcBmHSIqHFahWVEVD8HzMIZNHDupY+SUL0DQT5rRhLu3NgUJbIWM08++1pHppM9ANeIWDj+kSOhLygXlp'
'gnnVO8lzStu4Uc9F641AHdGiA0XRxEL2U7TDSNF+I9Cu+DHrTWGFx+mrES5cUtIaXSCx5vjo1YShudV+oJTu4pJyAPrVS7u2Eavh'
'3HUkL89mjkI6GXfbJRMq6qgxIEmH8pBOOQq4Xyv2UKz6t5ygM9Fvj74oOnKhxDV2PjRyQr/ySl9Jzx8VQEmMjTEFITe1KVQABTCn'
'xFpRAugS1lTvNr9qiTWFLoFRy6Rf35Hq3YE0Js57hoJjKImvbhjvJfGB/kc6LsZXnE87uusqjlB0a6PKGtUCE2RqWvzjHWDfFZc4'
'J1cAOKowWfHV7orgALYmpwFpyuOsXeyD1/cuXaj5XZW+w+AaftGv+aZ2iTEKDIsEAeYJKoThNthKhlqE18Bo0eXlb/0P/lcC8AGE'
'ZgerQ7qni/ISa2HUCppqV8+UJaI3HoCm2L0DA0pPxRf1RMUKpWjzAhUF7du7QmAYQCPOBwZQgWa92ka7u7t1S20mNQgXM3gR7dTx'
'QYv7Zi6YV69rJ0snbkqvpte0uvR1DIHU10szk3/uB0AbXtJ5gELaPZQae+iDWW8gL4CmJCfuB45hAssonHUQhTYKq9kibA81xBc6'
'b7ApRJW3+3w38iSK6E6jXHS8VJta1Kv5vyg3S+BrsCzy2yWezxfvOABUy0NFy2ZvXIzg+0yoJb7PEOmnIc7QhOKl3+w217l/v3ri'
'3TD1BaeH2xdM8fHlNL3Sv1WVyl07MSCc6d7TtFw1oQ/IZO65MCoQV03zG5kZijCE+f5GnU5jivt17jI48DCVyz39jrb6bYY6TWlC'
'gRGPq9eUHI1ye5iSilG9uwlRSVnJrNnnvAMEGhLIu8dEwb+X4lzQjFIb3X3eG9r7aKBZki/AtppZ3wfgrQm6EoibYBVlxqfwzUa0'
'yHCakngGvTV946qCkRDGJLAJvCuL7wDZyS5FIR0XFZA1up/dT9yQ93GZI0/zB8J5i5jtm3BX4g+R0zKdoRFXCex2STD5jeIPoF8H'
'9lzis7tyArsnqu+kj/3TQTNE+ocHj6vY99QQG7c1dTSvJ3l5aVZ0m6+jqYr513axQfIlXE1RUDinlgtlkO5adO+l7lVoR5w6XkkI'
'68ckO9xFOXkdTWdohIK/AehesJcCLkvHkSxybD0/6T7a5BhX5oA50WOOp1MN71qE2qNkmSJFT1SNpNrYV3RXwFzy14y5ZspFRyn0'
'ii0FOWMANW2HgZKX32qFsCoDHmt8p/dsb9HiIujehM8eK1hujINjIzEZza5vx6c2PkccBqSzPJXQP+DbgseVV27z4HGtAdEPrC1S'
'3ua4tRhAcTLQNbN9lQdtn2IudrRFTFRzAhdD+jDyYkASWMHxhyZczeDFxwWFymMq9CGGegrcoDUQiS9lyhkiA5BvMx3r0K0a5vk+'
'yVmVIf2YAxsJ2A2j5d0usxyliOHTVZkZSDY0WiFdSqDppz33YPs2T35+P3GgXsIgmndPvfkmkOEs5OBknKNI7gECA6EUA9z3QGun'
'DwX+SMQ2uMFhrZyaCy9/C0BcSFHD52A32cy/LJYXbULtKNQsle4aBM7mfGmW/Lzw+FxOtqthb3ukSF4Go5N8WWObe13yYSOstFNa'
'rQm+CmRTkB/dvc6sKBCf2z8w05oPUfFFSoB7jLXioeADM5LBxv5hBlJLYUXvWH2hjuj6z2TFKpKDXKXaQNTw8UsR55i8Aeb5FQk8'
'+WBJK9lEUpNYkykk9+M4BMO2e71McbXeQDvyebGQC6jQAzJZQKeSurTOHUrsxaoAo4oothJKvmUESUBgHNLoojF+AU1xArVovVrJ'
'e44qovylIc0Eg6JxJ2oBwu4Et/mSRFyyAc5E0RDoh8LDkzk7u5heJ2VPZ9am3Qy5MK8Jxa15vmirf817L0pif4YNVKTUptIQ0kmr'
'G5DEpxpet51KNyAazKES5zZlvAnV2gKr6z0tygONC5aURUDNgit0ymmEz1BCiNhDhxZ72kvvXvPnCi/WGNMgGRhyA9FIjgbvsHCx'
'/HDfFvFyBiesGLdsAElsTflbL2XWCl92rBlSWP1mIMDufNxLcoN6W2M05zGKmbkRaK7YnwJKNL+Pgfc6TWJnuC6T8vCC8ZNmgWbv'
'9j0Tf2cgg2PIdw5kIu7T9uFxrfFVUuUF/M8ph9cieZrTq1UC0ObWT6whdBZTPi8bfz1wKlffAujEOZrtxIXmOKi2gTR+BP0H9MAL'
'+HwOkAepUnNppddIUV6SRXc9TSkHZ79k/6t2AkbGHWah9FWLpHUyZzQ00gCKc9OQcTPwkd4B0pcP/94AFxv+KS1Hi+JL7B/wDQHM'
'uj+KxhEYIELThyNs/OEAwSbiF+btvmZGgBmpn5LsVGbSL5uL0jANNCFVfAAE7JD9QszzvPHWjzUQqCh6BJaqCI/aSAMy5SUneNh5'
'edYYy9XeYbXklFpOt4rosNootikO5gXYjKSD2jQMoq+0jqcNw/Q1GLF6SAvfro2VQVjqBMCJyJdneaCNIp78nYlJDRMh+o2MeFuE'
'iifCbHlA2V7udUy+ls7inzeVMBlIqAVLNYlTPowsQyni5fdQYl7g3qBU18Dj4jmu5r08RYE/4/Cq2Jd8M7GQmBIjCbLhVeY7My83'
'5/Ug6cRcyUznF/W4VMssFCXHN8iL4vFBa76PpEbJy1oX8ikQBdqP5OToO+D45fuJiyhfdAVHqiI/yPLMjWVfatpOBwg7dNNYtmOA'
'OfGR066D85z8ItfoNIFb6fQmUGVKuN5BnAoYibdW/gN04DMFIS/xGr0J7gf8IcA8QE6V4t94tAc/vyg/85uICNW4flGLlxeReOV1'
'ONnrUg8aEa9o8oqi7/XunXtztwnCHpfTlnu5LAkXBbX+UfLt10RVlGLTveCkNr8uwBHVVk98XxwTxgZiXS4/4EkLdqCB1lk4weCv'
'GgdjvFjqUvzbcZkd3CrkN8khH/L1DqDbUZXabje92/S/+F8JlO2nsHZV17lWMnZ8X9MYY1/jPqIg+/2IcL6WgWzI+1SI4xVVHjqf'
'Rycv6QR9Dvr1+tm630TMhD0imCn+0hsFSWlapsYQwcvqadNQXtVOaf2IwLAQGZt/aRg/CrDQRSRNasPNY5QYEtlihchBz0HtT1IM'
'BpQy6w0pJum6KLeL3OOaLbpnarz9SmOUNFDnkbzVvVpxAMNFAEisRZM0hVC7HM8UdBJ5dLCKH2yd/eMVTE+tG3KgG9Xmu05hBroE'
'zOOGQPNNgIhPq4kxWdPxaLN6ALJLOHyzvRvNiShY/pZGR0GnBh9ikvtU8wN9dAA0PbpFdKINgAscTiEiRUfw70mP94qdAC+7z/cH'
'luFzR3s0n25naEH3jru76BZ1aoIGfAHWppNWBLrMg2wkDjsZiX7prNHKAaYKPXC6jjpSVZogepDmV0SjSp1/88MhhJCuwgVrZ7Qj'
'B3N43KgE3GRwvybA3wL4SBKxdXZvt/HVL1R7GzDr9UMZe+WZG+0DsNKQfLajaHy6w/hC1/LmLxSviXHjT+mSARellBeTuX7ugD7v'
'18S0wMXk1Q4j014O/oABJNJiMVEYhSAIN2VXrokj1YvXTtuDOUWfRLr32+V6XV3N9WFTF6CraGod6L9f9dqVZlmBbGXN5RIWeE80'
'sh7N1Cx/6WDkoIrQ5nQToInRN7z+5vsXedsFX6y29/qYcHtycXu9og7E78D20urwU3R+W71nAvO2qgDA4+fb8WmwxfL2HQC+eYGt'
'Lx6jCsmu+fL0ni4ZXU/SuzwUaa9a8GhRe8yDzS8mklgDm+FHNBPBPUSkAhDnONVA7TXAlBQHjyE7NRo/Bm47QxI/mq72SuEZ/QZq'
'ldOtjYHmB0Ld5ChrgbxBe4BHAZy1LXwcbxxq1MB2+ByIxBElrPaqJY4ironylubTO4LnGHOZo7PsbH9NWuX564vKB5ykAlgF2B0v'
'udL0ce2MtLfw18B0DyE0EIhp7CsV/YpSX8l5OEUcKpRGfi0dXV1mSicJcAoNU1RSr+Ycf3RFPp3X+dnMeWkNPQJLay3aI2UpPmlf'
'A6UE1DuMZP8jFv9NmqXTZRrk/BgtwarXb5GaWCAu9BOQngjsktPcJ6HrzQG3EHYPCAYUhXBpixt8NYe6SLtud7vkDXHy3M+g+MHb'
'8NmY71G1tCs5gMFbtAGHRNLRfbR3X9N4KoA6fxaND6HBEvpxuuQBeH58rJLvD6R3Yxd4a88336jNO6Ze2SBQUfQb5eiM+kLc97Z4'
'x2cLAXIl21MUVktHxxqSB9/xLyGxsGNO5YWp/X06OUQM3TqlUQOA3umuYC1v1HJcy3uMqMiDbUdA6J9G5xRhOxIjJNi+zhmIniQP'
'fhh/AXsikmg7gMb4IxND4qo5WeCi0X5ZG2BvcxbzNSWbxUX1P6hJLPGmdJ5xrwQFqPOHXNK77dhlrHcqLlFyF3G/xNTYbxbvYzBX'
'1Boxr2HaIznRxcUsV700aWlM2TAw/+KI+6uUdIRQIBqPL+aAdL32TcLpsCLtAgJXXaZwNtsx47c3VpE2AByzxUkNLT5JbFFZRreN'
'RaWA/9lPbH99sTCPRrSijXllGNrYInPzrRY1jKDtrNusNhHyCErPPKvpyr543jGQi1kyuk/qxBggdaHVNwbGTLr5Noo8wCNdCuRH'
'nzomAtx3BzEvpt8WQOGsiVlO/njXi3ulx8StL9nzYljAAmxvIPzeZ8lN53WSpJCkaHRvux7IuzpFxmk4XQXKO8pW7TD+UilFE/Vc'
'hAtf7/2H1ZJRVNKHyPwaTTwKoWOFfixwiEPvnvMs7nIubte7K6+gdQHPCuH9FX/sOmuvpFNsvyYFA2OIKTCkIuu7r+nytVjMwKUy'
'0iW/pl79el28IK6LZuar77Dd12Z619h7iNAUOmMtGr17tK6OO/1y8JT2V224KgbL0QGrBfHm5kWQo99w9HVIRPw2sAnGdt+SLXqR'
'b6XBPDtPOIqXD4hat0qNUxyccUzZiCjCTs/pquXFbHX/uibz+rrOlVvbUFwL6oZXzfFMe8VSzaPQgEaAKRu/EqAdWiqvUi+Ezk38'
'1W/N/OZTFKNhbTYmpggRcEcq39AH0T8MzQeq9JEsIYA65yc4SWFQ1Zx3ZnFTAyKN/ddHg6IKXJrOcC+hQeBIRNQdemg0nOxFCQHk'
'cV/w068g1wZkgbCc0noZAOVN7cXxqAkDhrlYEImjAsX7n1fRoEu9TB4d6vqBiE+rCkVzstbj55hR5qKUjBLWLxSP44YSQ8ZUrV3t'
'orC00naaQ/Pl79fURPoxGeq3DTGYBmV9XibzAmJ4rM/C06xkKJtniYrQqurx/4KnQJpTUqRrG62drAPTVdLp/I0m9tDTSzYk9rLI'
'VaioPLs3ggADnsPsPPsdg8kN0n7UpvE2Rjw4LSeEuhlnuCOSEo+NWauo+w2zSxF+a4c2JzSq1OhqojEf/F6W8f04dguZ5nrRq5rd'
'4bWKrVovsN6pHJU71mdK+qbxhMtEKxmXxHMpL/uVWx36hUVQgKklcXv7y1X9LnOldZ17hXHQYIjuo0c8AK0JzDCfVEperG0pLQ3h'
'KxX5AErimQZ7Lvb2s5HbiCJhCCvZOzjP1LV2WQ35NuDs+ocCi0Dff8AF7dgTMT9I9cD9biZGNieKQheQMLDTLPK38eDw2e4Mm5Bg'
'UypCjguW7lzmo+n9h0j+zTt7AB6NJETEdrQYdTz6oY9fb9ZfA3Voi0+oDtogSQluyd92aXAPrXKH0HBa4tqTk+E36d1PDG2UL00a'
'YQWn29IH3+RS2SgbG72oTw3zazTMwbOcIMxFWtIeBTKVX++9lUYOdOFV75MWjzEVvUEDe8SM3k8ZjCB1mzy55nXno5Jufl20Xu1+'
'pm/kKe0IlgyhbWYwojqtpK2lC/Jq4xWKa3ZUVlFiC9VUG5acuttrvhGSD+8rGTk1cSCn1TX1PCVcF9tcNzEm1ANEAPbA64kn3H6l'
'iPf0pQxBRreHnnoW9ImsO4gPvpufDwIDj+/gvJGweOyYvGWQlsOraRkQOm75d0asYWXWqRW/cHl+8kPfm/Wal/Jpif3NBlkFo+S6'
'FMdQitV6U40j6X0rn+VTOyrjCNuMoGKU3mg51UgtJl2e60ZEbNLdoiEUaPMm5qhmUrrfRozd5kNL16qp8qb4e756/AiwbEu9ZMIY'
'KIqWX7EWOcYZuFDjdtqKZwTNjYnqxJdgShMide6RqVtczetT85NIMAf0xctP85EaloQrghQV1hHMFG+0vami7u3sMm9Bp9WFSKgJ'
'gT3dRvA1NVvkZqJSV1BEiE4O8PPs4bRyhruJPVHxmW4m2bUmbBcVHJZwKTT1UAGv/83SW/naTGpgvh+TzJ7nF8kxhU5LbMvB+0GP'
'rrqTs4HJX4UhN3P7kJcSc4w9xFbIrvK8rfkCYKEw/4ZZdz0gIeafeTDfLRc+mSrgb5QaqmslL3QyukOoh9XMl0XhF8feBGZcFyoZ'
'5zDCFHDmdm/Xzy/4HtcUi1T+ULiR+/1pC0xyuXezEK5XtlJ5U+r42ZNQo6j+N/tskbFM0EpAIOLlVmCan50GrvU4eLAHDsQg+E4g'
'ePgnLTvPo4CItgwlSFXOKz3CyvlCmziFxqWERpl1k4EcWxXxbwPbHRY04pQnZfJfFOL68YrBrS0Ay4/1NQhEKhA1wgdSyGUxMHUT'
'M+H4B/S3V1mPamp7sjThCJuwandP5x0CG2DtuF9hw0ZwN8wRTgeEuJYGoSP9vAHiLCs3sHLh5wal9h026gLyhiL9O5x6wsZpnlfo'
'ZoDlalUGDSr06GJih2DiLW+c9vuDNnDYyTqAcdb4XtcnxMAHdk+wINl9C+SBTUjeD/unA4pXfGDJnb750JJTloqnAd/Q6zxw3mWy'
'KB5P3DZMwu8jdvaml+8OnBtqqdHKB5wz7dWI0C/hvM9M4hQ4r+Q9YJb2272LM3RSbVOnFxpMFF7g5Q+tyoYsUUZ6RoHGCwJlJU3x'
'lqTel3HY/bUdXV9st/sA0QF3TdVW61AVbyKsMj7fu1LXT5ud4oUf0vyXkeWK0mRxF77JU12/wi/lI0F9O6m7L02gDVt5FdRwx3lH'
'K5Nq2lf8Ni2REcprJ2F0VwU6hObOgFcz2K7vvRdoQtsXjMSlDtkkyo+115LLiRaHwOySVJH2mw987YwW8zeAht9nzNdh9pqlaQ5A'
'sWGB4X/eU1Qq7x6Ax3eq0X4jwNzBOe/JlX/g9iZfSrwk5B0iT9EtCkVJW6sSEUEQO6EOzYz2jkbrt4q/w8eJ3rWdyPUxRrogac3W'
'ppPOzOc7dHotKtvXx2So0VLEkge/pwgkbcNvGtrRj5kJb4mWgwTOH+XhUJtXwR0a56QDoatnNNn1kAyMcPLXOTAiAPNvX0THcYib'
'cq4QvlfuPwpShH1vMMO/LkgxJVWUD/iHDxmD0hyAAw9tcMPLj0yuUfIbgN22HwAH6swnBJ4CeBN7Djw0w9CsFtoHhqfsH5OIb2Jx'
'/jYwU7t/6jkoT/ILQv/leXQiV8kYA6+3aJTX88EHzhGjWIVzmNvQb2/q+B3BloFW4KcRV7H4PEJp4N9W8AMcAKqdZ6cQAnjUlIX+'
'jTXnqRcb99lBsTAQzD8h2kiNTwvIewDoHA0F/3mcEwAvgzqrk93QTCKw7lEQu0OPPUF5yaSerprs8jolr+Ln76x9gLwb992Dia8J'
'9pR8gmzMGGfyhowjjR7VCIVKZ1iriz1N3VCWmO7VEOM6X2qYoGlTw/qdPkMwNHzWbKq0nmJ+hUOj+K7PcUDvMSYL7IJB6vWaebcL'
'oQ4wjPxmhzTNdZrWLP5i1NFXJx+O5OfBHvxI5UUf3tYEhO78xmYVIooINSi/kV4vxYWSuJ51LZfYdumWs62rZwXnqxfp/kbTVK+x'
'tluMV82So0H2tDgWPl38z4E6zEJB9pS0+zhTXl8EAs3fmDgucCeUHAVa74aByvEmPNcL3b1cwcsgJN1Xock/cF5AKbhc4RRHd0IX'
'/Ry3kdGNIWgvnPQCBxlEHPq8UWKpZHkHwTS5AuIaznRsFBBbYjyJBc0LVJF5BtRfBG/friJAo4b5ymEyn13x5DEHGgRIIlA7ZIlG'
'lw285lUqBy7QiL+pvIjtr11VhEdtxkEOs5e98zDxewF02KOnCXrXkhy/Gq6rPlyNHUBDE9E3gpkPrw2zesPPSeBThr1avf7I0MVH'
'itfhJ8bco8kGvUbFQpvKh60MHEg6dseuYDsNdH3GxP5k8NFdKi3Q4nnhfVadXjTxNpe1tD1MsqxDHJ+Hoob4uL8eOm87KoAWqX5R'
'Ab5RpEwrVFqz/qGwoki8rIemR7q7oCj8SF/9RcKz+H4NdwdrRd1vXH1B/EvJYWLVXyC8cDfeaFpik5olf5cuvQeaoH39xWqh43ti'
'WfjCkGoCAeivdg9f2gbVLJSWxLqwrpaiMVQDJsG8wXLw6jQZcPQ8E2UesTFasoCNq9eNBwr5Fh2T1wO+J4gNDjp9IOk8hs57wRz7'
'BRqa1Jb7XWFi/3zwQ8nvBeCwupsp0Ou99zQtCk7eM9Fy//Pt1QC9H5j4PDROYdRuNQsQDzRhj2zkWeZbEW5vLzaYa6lxvOLvYoDk'
'KZ3z0l48nqRzir/nMXQb2G/f/gYkvx+g47O3KdlwJuwRG95JZVe+bSUdvqnkGLmCfV1AkDSpS+letR+JxHn2UFEQi/z9klqSsYHt'
'rjxAtQ4r3UzyQIMDaCDp7g8DoSTAgaDWITYq4kmC8Zt5SG06R2olT19DPeG8qa/1aZrto35RSA3LBZN9EK0olJWITylS+jKZLyrA'
'Mi2xb8/g7+1NI8A8GiYwr+db5GV+IlasXwYzXzslgdqmm3IwpAD0mUDxG8HY3ukVtk3kVEfSp7PPX/+r2XzzJgtzVNkowC/Y2Kwj'
'mJyZxTzuR0B9CLUZYB2jGWrDbZGjjVIZRkSkHoqO26TBr8oHZzS3gXOIQcRLMk84xipFcXe93pZhjfYV2u2TAjSjH80nxNwPgh89'
'XTi8udkEYEqJLT+guWRTHeObQFHzzRMiUzsTXR7lXRJAXS0vuefQeBVAyKzX6mSNESBOeNH8wKYVLfJXVdqQC9Z+ync/EPrBZ7dZ'
'qEarHWAeYNCNTEyxFiVdyymRxC1AvpLvjOde7QXapxUwT8zHhMJvGn29lhl/jpxJgk4muWZnVw5K55lAJj/x5F1oPd2v7SJjuvfz'
'YOfidWHxVuKH401MGWTymkcMzMQ0g2m3hVMDsQcjeYF0Ut4eSUajSPvUBsgFQB1aAOSFBmrPWDqTNno1xMFs9Vyatrw2l+cqWDEX'
'nk1iw9wOj63BqbiSGImlCYHbr5aQatdbR0keJjVhxcCzW11EPMe460/00eJPOXjNHPUsG+t4kD1wmvQMpFEyt7QiBq/RYe7/fTTs'
'g+7TtDtSB17DVxu90En8WMJZ14JJKDWFWnmdJJZ36RaaqS1dJBaQyWjiPxR8TaEVkyrKLaiKs5b7dfSmxNdHl1i4OikMhe3bdDfY'
'jYqumdWI32Da1FBif8WoL3rrMvxmN+FSArFfvoQ477TK9vm79x6xbyDjPpKmOouWOGiMx25ck1cmAp8apmBidYLfTJei/FbLR8NL'
'XNaMvv2VRqvfDtTV13fA5TBwTHSwAyM1mgKH19T8pPlXHIN4Mu+1LLkXHaWazrzYIkAhgBSnfbz3IBkoag/jfQbIg6851rDy/TRp'
'Z40cMjzc5qmjDhT+Ad70VW+sWSMEAgXIFR1YKCUIS7TySae7InbjX0BUoGzop9SGi+Y2Mr5ul5WREMe7tUc7GNGUmTjrJVwo72Dk'
'JGhcBQl9Sah5kJmU3A38kt+7vTGVxgIpVAbUO2jCotg6PGKM9qN5yI/HMW/ZwoL9ZIRAvQJ0gYzXJCUaE5ZwtJqD/wyRQ7uHfaRY'
't9Memn9trhDDB23CfVoOM1HbWrPva4tegFXToVAPMIdm7QDZLB5N3aO12mOMTHd3mSzzhd/c8qRsmXwko6wQGLXe0RRlps7Id7CP'
'0gpCSGjgXE0rAV/95YfGvBQwt4ckaxpxNIZCQOiE199kygNGHxqHwPjA2TbWEXmK4IQomW1EKCB/W/AbywtMQABmPBkfKzCU7CiK'
'TlWSdAvNITJKdxhBaz2iX3vU0zl548qqp1WRtlYhP1Ias7WvWntTZxiU+AOuHybjh34OvtUnTWe5McZRyqLMb4LG1U/5TJ1u/yy7'
'k2LNNu9TtFhDIVygDH67Wtj/fKBVBN5MS7YoVhowF3f4jb5qmzqMKpQ4v1ExW6TRgBKbiw6NOD7p/CNsGq79irAoQo6Aykz7nUZb'
'PpU/hM74GrWiAWeiStSUfU5KvUhCqO0ItMQa+GxY1r3A5++eQvPZzOEh2oSoNZoBmBbNi1+y9rsmJdpQcHnOJ13tTX+B9pJhKgmw'
'sSDABYtDA6PN0hqI38DBitBwVUxgreJzn5awPtnpaxfvWkvsBE5PVWQmPnp2TiwvEcj+nbaHC6jCyq19MxoAmF00D4V6QCtUgxSv'
'2+dcBlVinqsduF5ux1phqkATwgNvgfNpNYro/XJNWpIXp4rbNAM/8dpXMrZM5TUBuXKmQsJqiUE6bWeN3Tt4aW448i0yP5pfzDk0'
'qjXFxKKNont2pH6z/JZD4QImE85RHTxAoDEoL1VylBq+oiwgB3u4ECh5T/Nhn21uGkxtLd7MMwx/f+nn9Wlg6vmxsEmRTouMrB24'
'AZCjGNRP0a0qhQj0E5toECX9os6ytmkXi0fvArUD/XzeBBitJJ51nXiytZIGfA0BxT0/muwbtSR76qVDOOCilTy6MrUeLgQ0wTzD'
'Gytc3vUxL6Lbi5u6JFhnyw+IajHXwGWSWNS3UrI3kaIiXLjVlMs5aEYk5ZSG1fh12D5oqPlfxznAsSalouhYJ8pL1GuiRh/8EAla'
'yZq68lKuURNBKUzxiyLzKZOImuRobUsdf/taxLEbxCkE4K9a+jfVe+/owVyZbHjIoRx7lK0bwXOxu1YjZrtSooFUX/DAoFjwc/jy'
'4p96UCnaB20WyhIH41AZgQNhbM29hom4T3azKN+QLy8HJlOipPM+4/LIOWmuvamvgcTVIOfezty9bWi+ohSt/D2O3yXJygIqYG0H'
'RMf9qBJP5hK7MzTU1tRrzdeaECCs1ve1QqkdATCGBgm1I899AVe5jmqdahTmPlr8/cYBkPT21pILB0VKdp4upYDUe2sWv9OCkGCv'
'aZmIAYY1EGace+NPJ1/9uPEaolE50KSY0mmhUOiSpj0aPpNghvWYfmSlkbgKDeSq5IXQoGS0CIEHNHvlPeID1IiwmhoyWl40sQay'
'S06s08oKltYHXkXwjsaWsWkANyuF7nae0A5t2LCZGDwv1Ur+2Q9GZhO06yLwSnezkYjShZf5DuZffIBXMuzVmELWkL7ni4kGIlwF'
'mqA1mohDmpNachE4hJNF756+miBY5albH2C6Kwsqn/Z05xC+ADXS4FaG0gCFbdCkWvyivXSvjBkXEXM3BbHrehRWj+Vo9Xbtrlai'
'vFqcLH8TbAIiop9Y62XRzTc6Ijod5MX0mMNsoM3dhLPffBTgG1xpaFAd5oa8fsWmuvUo0zxuqKndqeWa/srLqyf2uv30stl29GbY'
'a5CltmYqQIoFKoryEuJd6tJ7nr010LMmzUl7gAumyGvdJeA9KgNApcGkeH9jCCqLT9rOBZAk0tHiydgGFYXz9drpxMbYBFPvnF+Q'
'xIyIOuogKDxqcLLluZOcVjsNicBWy/TD1UZ5ot/q09elaeM0t1IQIg34IHXS2R9lf/SL1wumGNc0RpkgldjMG7Uo08SMkuA1YGD2'
'vDQhe1qTKlpfdRJhBn2g1aGZJKQnxKSJFd7ov6DZMqGONqLmqnpHJnCsvTFy6aS7PGsN03JrgJYYTaBuYLY84FiI19VlAE4fhHX0'
'nT6UxLdLE79EyKnlJVy06nHq4YPiSv2LmHhFoVhVyRNWfUUYp3YMozUh01ZpR/SrSToBkDr/UjntqwhSGb4urWyUKMNfbTqIqC51'
'm4CGVZnKZdmt3S+pCWYMgEzUy2gE0Sl5SIN/wCr4OAJp0N76lzUgCUxeWuIDADYDfmh+DXSJyzhYtwVDUeREI7+Tkg37LbMi+Skg'
'NFHPF02/ET2GBuk0nFM2i1gfrC7G6BeHBjtBO79d2nOcNmaDCXystCxRLROFIDBLxisZqgesdyCT5tcoKQOJacdi5tX2lweiEWWZ'
'Ye1v8heh6QdnFnJJRa6UT5yGaV7k8agNUGbi6KGP2aKuooFCxwDaApjNipKdFOKUwjxLjcYBMi9hSICyMr715+y+5JgE60Bz1cK8'
'LaB5H9qeMfISlgbt6SGRyQTaYXtACDUARnX4OSIaLdnHvvtNnFRkN9Gqveq2hmt1sVpL7OVFp9Mdu2jnH2gqGeP51nwm0ApV4pvN'
'gC6M0gAFvTYPSqnlmgZ8jxx4EjG0V9OcaCeyvsMRIe67lmneZ1onCdxk4ZNJK0q7tMi8WihKZzMajoY9/ebzyDeIDYTs0VxJjhGu'
'PNhk938oOLDlOMHKY2ACrQ5TmnxAOejYzsfK/6qNttHASQKh86WTYErsr4ICFeGV9qHabQXPSzVjApKXZ7OimMu1FgllE1f5Bv0k'
'5tqBpnmp+9WE9hBzY1EQBo1WXfPb1+egFy1HC7fl9T41pmH0Vc63sJYr6s/LV1V5yjn7r61v0RdTXvGbxTqwe8UZfftai5IjIVmp'
'FlVszVsqorzUou4r1dvO8buHggMTJ4oirfi+kjuwp+QhL/VVSLFGHBP41/TQKyrywhQXu4Kre+iD8uSJLJjIaIVsj7SBkeYFdOe6'
'EGmxopKpFJjrYBFjeptEXzWm0OCrLffxlYoKdIgoVj6SWl6tXlpLmZffkGFCTUJ7sIGhVCX4e2+NQooawxc7rYGnAIqq3FGjtViY'
'rMW2iSSpF1NYaUJIhRrcb7Ww3vJDvwYiKqwonuYPrTdSNm1koGihKEArxUMSpj46aqgo4CquNdq0jT9NQmdwemDAUwFkV/sMvZ65'
'Sdd03LQcjIYAMoWQgB+DTgMmGmbigIKOMDWtNsixJoqzRt0AgNlqtYDFknM41POZAhs+M/5zDMgyXlbNIQchbXigwLc/YOBClCla'
'zHm/Dq2imDDIshHmOk400slyU00BSM70VbdftV6yu07W1r3hpHVufO+DQO3FzrAk9ivCCi+gjPOQHNaJmguQBnwLUy0CdRRJzWuL'
'Wm56vqT02ZTYN3vT6k0AMelrXSEC2QTmVXDfE6QWQG9DK3AL2m8N4FWi2p5qZJenwJGuX9QxonK08NO7pqyORg6nd7pwtROuohG5'
'Pqr6rroFzbW+foXtJQUKmJY7oAYF7KW1wSgG/L6g0+80PtcVaNE7VsGhcBl6FMFaQDk/14bhCrbYmhqntDKoiiMgKNkaaQc4aNpz'
'4XGM3koAngLxFq0CsjYctC7PoZUlMMKvnAUNoLt796kFkDH42y5OHtdGCSPdYIUlzG4PVCPpR+doNPVFPYtKRZIWRfxF2Tx27zpW'
'AHRSjc70tFoUE++GhI3N9lIRXbW9fC2JTaZA87n4by0Ft85Zl2dDnMZaaR7HYM5meLTI/m2oXGswRKr7AO/HwYqmK1TXQAKNd8SF'
'/TxwbXpDA+A2cF7YOwhXKhCiKWYnA/NEm56iOPtG2vLgWxvGEG/qP1gSKThE6Yi0ZzLjXZuNXsWgnOte3H3jKVJiXcJFg+ds7jMb'
'xH0ZS3HDIVlb9en4vOCNpjbTZLMCjBOajRztHmaBX2RoQKHrEORvxSLTrArGgwzEuw5F/t8NKI5NPrToewE5L9JmJVWUlpe2Cvfb'
'Rbdc1mTSWKhzTvswdpRxbEJufOER8sLTlrpk10C0g2xDW98WEysqhUin6Q9qdx6a/3T2KWtmq4cBMuCnrzM7leX0ACCExt7ZXJmf'
'DgwOOlJHVqK1l8k2Q4x5StwZP/JSoJfRV5I67zIOU7wHQJEuustWBpnU5jKglqekCbRYdXj18wbYTa/RpeQpAjhWTq7E5XX6Ms68'
'TDqb7fVblEqcJ46f+HYfh4KNRUWxijqFQTBNuaqAv/WlyN+iEMLwrRUaPR0xgPwZKGngvKIBkofpSynl2S7V9E0lRdbSSBe4NQAk'
'gbqNnCxMYtTHab72G1+gskhRlyqnFKZq3EcSSeiEja4JkHQUxlE7dtJWQfWVNkTQ4AZiSJIJQOvCDOrCSlmOLu+XquNGs7pD1qGo'
'23IOZrirtDbReNWKug5jbNl6aPeajwfIw75R29bXomYBmG11L3dOzNL8SiWrq7aHarKGOlBe6uYEX8YNfmg4D3k1wx1jhVz0f7d7'
'XSN1tekV1ZFhDY0OXSm+LMaqCTeOV7CsLXIgeSp1i33dZYkyV+ffYoRQB+6iU+1oVQxUUG8NU4cwL5K3SDZxkIqiu3VniVnEto4C'
'03yJMhGickG+lg3MtBgSXAviRUTvfcepcYra9cYxwcW79hY6G+dWel5T5CFrXWMu88hwm2b7ztYV4hhA9Rpf4XPRCjCpE8xrEeg1'
'BQLHlFhs00CrXXzlBw72fbmZAL1caaj5ZNdKXj8X+lrURYUNCi/N4qMSsTFvXvQ2YmWA4vmC6D9e4jLGkr23VhFRIzqWBETgaJoC'
'5CN9Ayt/MWv+BgGmr1GCdbFTHSTzEkZIasJQHaxClpmBdpzHWoD8rGYSovtQdrBX5cwhKnpE9jx+aKBZVKAxMQCXhHYDSI0hJZZp'
'DU5Yaa+mYEYvcssDDcnoVw0c42WQwkoDYEA00q3ZmEe/GtZwof5mutaa4XO1QjXzea0xFB5ZK883afbJTk8VdGYnCrguu4661wDA'
'eBoAoJqWlyqSLYDsimBkbAIkLtYxXd6h3rrzgrE0XouSvFNrglYDVtcCQhuE7o2ImOw4ZjxfSEmgRwU8UHxAYbypPKiG8jaQJv20'
'7mKOAlopWH74jmxUsk9TM2b1qPaihWtrvGQCcueHMsQPlYGxhFjmnw6bEqbJkE8SnEbSmFPN3gLLD8zYZaBABhO/+ttQUUemokqU'
'0+FRBZcEpuxSh/CF+gecCUynsJEL7S7hQB6NOwdKVOaUy0OdU0RJVA1aDvYRo58SWw/5A1chvbwK5G9r4uuX7hWVbNGBiSlHN/Fx'
'QZw4Va+2P4oWZZY85oX5dyhCbKoJ24tqb6NLDM/loE/mivv1glt2ovUitGjRx5KO0V83RaOFdgzVzZPo+Kz7qouZgPF4r+1vUc4c'
'47giULseQwMUbSt1eLoHSdp5Bejix0QN4JwnIh1ZRQ+kzd+o0CprMFws52CPpSN8tcNDQAE7XBgqH6K7Do2w1HL/HNsEedqb2bp3'
'OcfRr/HzW6SRJNGEYaWgSWzgHs98rE5NkPJ5qYDdu0UznTk0R8fsQEXmyKCli4qjphCqFbV2palob3kPQQ+0I8NlUQn4Ahy77WtG'
'9lX8jFNSOHpAs0tHXZn3i9nqbrtVaPhSZhCB4JcmOQHINnn14r9WK24G0Y4KK6GhVURF1YGn3dRoPYU4SM0n/a6GLsI4aj3Fc/lc'
'+0p10G9m7BhNExMgrJaYxEdzDKZS6C4hsw50F4pdFI0jFz0vA0kMZX8ZWo4Oj5I/edSAf1Z0oEcGXZdNPNLOCJ6XTl3eIYrtEvRr'
'2DO1bgWS43ZvdmWIkN1GvULiaqRT9GvPS/d0H3rUoOHT9MrAqgvvVnQjtwUDkOS5xAZ6lEKLEZEU9Zgaj80ym0qwyvuCgdnfnpc5'
'VLjkKC16LpNIXfS2e0mcHz0vfHNRKRk30DUr7yKic9+eX0k0yPTq0vvJaUsIvPpRQS7PxqIM7hal5I7n+ECAfPA1NErb6tHIpRkU'
'NNS0rrbxKwH/lJY+0D28VKXp6bOx79c+qH/VAkqN9phkBN1ejfPsDWyBsxHVdqCG9hoA/gicCImj74W019u9O86sIXXl63AsoRn3'
'jVihfwxOf1lGH3/TxhHgjW5QAsXz9HUZJe35M0W150duXjL48BXg13GYG37Q1lxfy7RTi7/ibHyFGpdnU4Dv9dbOKVjmRckuYMQe'
'qqHQDXRmHat313zO2y4Axo17sd5+EwYhrXhMEfCpQQZ3HLZ+HV9nICRQ8zE2E/tfjRtg1/IKiIWwAV1K78bcOC6EcTPp6XwTaK6M'
'ulUa53RLHhKjeDOf56Xr1NuVrNcL4OXVbSBHDg7noQEpiaKx2sWHi83MQqPcj/E3GbjF7xUgNm1RanDsoagKhlBaMPr5KifV7b20'
'UsJXv0Pr9moO+FS4Vlqi0CthlVJDfgq8zbJaIxiB1L1a54GocPn3ef3FAf1E79GATXvq9dP55nbjKwW9kU/6Eclz7WvoVbvty0w8'
'Xi7ovJoacNSrvYJgQK3WC+Jsjr3j63KPATCO9H15NtYbFb1jZFwbeLqZE8pRHXTZ9Gtb62vx0vWL0q6GILo8x5z9D1hdtwYMSKIF'
'RakLDFoFYa+mF2VQbWg+XW9DDTTVaFqcbV82tNPD6BDZxVzRLRVNvj2Xzc/lUZnS9RmYqW25QMSnbl7uTSn2iaM51EYrSuFH2opU'
'yYl6sc5uT3g3VkSBmLpV/VrD33ZJSWDbIkBLh/XGbhcMD5COsR5x3Y3zI68sWPfOSdV04y1Z8SDGtQD+tiLeWlGm91QHylHotIQR'
'8KghzW+xMuiMryddl/02gEdDzwDWDiw7EA0/RpnJ/ehNnZqFqWYQ0Q/XE2lTPFkb7uCmxAKh3/CVOloIa3nS8vZNwPrjJZQIMNLO'
'oXR1j4/G1fKkNgVp/Dp4COLztXfDu6xHtO7eh5L9Fvn+dH6LYnJQAEVFOrKrPC9YW1BcF0pXaCoHoFG/p5ip3qcA7g94XGw7g8Ie'
'Z2g2zrxaPWFUNjR7W984jd6NEOUh4MtkSmJTwu/bQpCcdlmxdoSioql1pV7j91bxS7pcc+1d9y7lvsUA6R5X4wQwQdn2jgzzcgot'
'OKxXEXZe0s9bD+7rsghMEBYdZ4iiEGhg9bWM+0qT+4t5gEd7g5xAx5vfmshogwfsSmGJRTN2DAwXlaK8gKcACKads+NDIPAycqzi'
'PGwAu69+nN5QiwLdikzvU0V1tD/+6oEjnKn27CYcbx1y4ocoR8muKZ12L6hOWWpINLrHsi31E1eqtXagmpZzXLJjnNRXI1hL1e6H'
'yH1rdAGjvMtGS7wb6JXRz6vWuUxZ0EZ1UQWce0yQGBH57gth72XmxE3ybWM0VWLX1M605YxT1Wexd9xdSlKeDQBLGP2oIlWymdjs'
'zmYvo/Dh5g3n+G0sZBhzUreNTEuoFvjjbKcz9pL68kMrGa+ahsBskZYY3W/pkhOMbm8vy+ppICzj1NDl2PmpzM73qauoGwpwQxmy'
'6VtL8hRdrVcGDyr5dIsK7yBDxmz0y0HWPCFsSOLYu68j5J/jKMIP2SKpbdICezpv1KJemZiiKFpxp8/Pm1WW0qIDQZGu+trMs8c4'
'/liA7DMJDZWmy+vJF2ecA3x7JB+YIlAPgtpAWwrBGvB5Qlyeoy1iqgDSVmgkkScjnsxwN6V5ZYbPwQDLnqFQAHnSzYvouWAz5ALQ'
'iF72TT9h0ErNOGkzK+wemvutwF8tAIXV3rmA232DkzKd2QwpzMPi66P5OOyeyJO6K1S9KGyFKUDjcW1Gax1nKsXUBYHdAf0kikeL'
'oM+h6dO33fKF8LA+I6AsqK793sqsiCiOV39azAp/a4g7rhhnrr0+OYYi2tpCQXK+HagxdMvQD2SCIMEK2JdY7evGUx5CI5U4ldcM'
'gYZkfgxYaCXpfiafOATQYftt5Izeoqmcx5El8R3XIgAXq44JTuPkwK7pVM27ouheLVMYArKhgX71PkHxiyS0lyTg65rxuNPmJLky'
'RWssxtgCCwvJ/sN+5WA04cn21BuXH+b9Ltc+bCDZNUfNnM0wiZdiCSN79rWT1ot+ZA8ve9RRvmKRFL31qCaBzhCTDVKSO+GAlfYz'
'+tG9RAW+Tld9hCuTl6/uqNmABp1zru0X5CG6yk2BY3qKWbJ5MEfa6VSnRnnmcH2M+8ZGslPi7AmgU5TGMp+XPs/xGFCGmMdYyBs1'
'1tLcJzfK5A728jsFiqcGUt5ACK+U6ZovTYHmB+4ECdQLy1str5ljd70AWFR24f9x8VULsIDUAkX5Qk2n4X6zsEgdr3AaQLeHhQyV'
'U7JrG9J+jRqgX+rOF5/s+aJOBvKAC+6+rP3g7jo2ggOLOrDejdzPf43WS18DSAo42iRy42LiO4FRyyRLe/lh8Hyp7S2XTKJFGsu0'
'K5zwgb6mfNP2UPK5eCjclQaiZM0SFV9NLbFJXb8Jqz5TMqIX8NXuP1q7EeKCxpTxVQKLmcaqxZ/uawk7RiWT/wy+0LxlOnVG1aT+'
'K5QSmiD5jNJ+978CoN5AYr/ejfIMoA1GfnzgKCFSLQqIN34zd0/m16iqJL8viw7mZvPNuIj42v2kXxqoxcijAjSE8nu/VVCMqy6P'
'qoTZI89+bXmZxNEloq1GRXQjGnkhDBQF4G3/hQFDuDhNwhK4FHPAq3LzrDkd57tVKrHftugRSRdG1NkdU+KA1EUJSybcu5tPQDuy'
'jxrTUnvNUcULUQcPCjIi142HBZqzc0B8zBalKEc5AitQL7ReHCvta32C8evaJj0wPZn1au0wTGNDYDWOq4Of+TVvVy/AVPymZIMK'
'CCSO+f/GxdGXMA1oyp/zgM9zk/sUBj0qu4FwWH4BgeLlcfeNEoF66ZW0ED/BlE4HKf7ukTotMby/o2jkr8yIJg4UFSWdPFCcGL8d'
'AmkBaS4I/LUeCJva4Z4HogsbuKYE6Oy/ViAreJ0Lx1LD2X+kKtIE6QMsi4LdSmNtE6I13+DvoUALFJ8HqbzawhXdxQ+Cn13Y0C9O'
'yeb9M89LNXDsLFHhqvFEwQvAMl6/m5IiyiVaFHdnpWyBYNECo77DEOUu4s6www1cYCMQ+0EvvlkIqzFdyImV7NxQLxEHw3V0ZU5r'
'5S68zBCqRWsRXskQiAhLQWTpq/lKwCRsR85ygcNdmek0r1WNJBpWAf5q7X0Ud65qoN7b9sgnbc1l6q+oG2DMRtu0hToVGp3ZAchJ'
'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'
)

CPP = r'''// Offline experiment only. This four-wheel planar plant has no vehicle I/O.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
using std::max; using std::min; using std::clamp;
constexpr double g=9.81, M=1600., R=.32, I=1.45, Iz=2710., H=.52, A=1.16, B=1.54, L=A+B, W=1.58;
constexpr double toDeg=57.29577951308232;
using Row=std::array<double,12>;
using Result=std::array<double,14>;
// The peak and post-peak branches vary independently of whatever the controller believes.
double shape(double slip, double peak, double end) {
    double q=std::abs(slip)/peak;
    double scale=q<1. ? (2*q)/(1+q*q) : 1+(end-1.)*(std::abs(slip)-peak)/(1.-peak);
    return std::copysign(scale,slip);
}
struct Loop {
    double u=0, last=0, sensed=0;
    bool fired=false, applied=false;
    double update(double slip, double speed, double traveled, bool rear, double guess,
                  double grip, bool cycle, double lead, double gain) {
        // One control tick of measurement delay. No road truth, scenario or target label.
        double s=sensed;
        sensed=slip;
        if(cycle) {
            u+=(s>.20 ? -.16 : (s<.12 ? .06 : 0.));
        } else {
            u+=.34*(.16-s)-1.05*(s-last);
        }
        // A single prior adjustment near the forecast crossing. Slip feedback stays active.
        if(!fired && guess>=0 && guess+(rear?L:0)-traveled<=lead*speed) {
            fired=true;
            if(s<.25) {
                u+=gain*(.97*clamp(grip,.12,1.1)-u);
                applied=true;
            }
        }
        if(s>.32) u-=.16;
        last=s;
        u=clamp(u,0.,1.20);
        return u;
    }
};
struct Wheel {
    Loop loop;
    double omega=10./R, torque=0, target=0, one=0, two=0;
};
Result simulate(const Row &q, bool trace) {
    const double edge=q[0], asphalt=q[1], gravel=q[2], loose=q[3], guess=q[4], grip=q[5];
    const int variant=int(q[6]), cycle=int(q[7]), div=int(q[8]);
    const int delay=variant==5?1:(variant==6?2:0);
    const double dt=.01/div, speed0=q[9];
    Wheel wheels[4]; for(auto &w:wheels) w.omega=speed0/R;
    double u=speed0, v=0, yaw=0, rate=0, x=0,y=0, distance=0,time=0, de=0, decelSensor=0;
    double peakSlip=0,excess=0,locked=0,maxYaw=0,maxLat=0,maxHead=0,slipIntegral=0;
    double cross=-1, response=-1,firstAdjust=-1,maxDecel=0;
    for(int step=0;step<2000*div;step++) {
        const double speed=std::hypot(u,v), c=std::cos(yaw),s=std::sin(yaw);
        if(!std::isfinite(speed)||u<-.1||std::abs(yaw)>1.45) break;
        if(x>=edge && cross<0) cross=time;
        // Identical terminal approximation below 1 m/s. Record the resolved distance too.
        if(speed<=1.) {
            double slide=0;
            for(int i=0;i<4;i++){
                double side=(i%2==0 ? 1. : -1.);
                bool past=x-A+(i>=2?-B:A)*c-side*W*.5*s>=edge;
                double ratio=variant==1?1.-.13*side:1.;
                double mu=past ? gravel*ratio*(variant==2?1.10:.89+.06*loose) : .76*asphalt;
                slide+=mu*(i>=2?A:B)/(2*L);
            }
            double tail=speed*speed/(2*g*slide);
            return {distance+tail,time+speed/(g*slide),peakSlip,excess,locked,maxYaw,maxLat,
                    maxHead,slipIntegral/max(time,dt),distance,cross,response,firstAdjust,maxDecel};
        }
        double fx=0,fy=0,mz=0,absMean=0,worst=0,frontCommand=0,frontTorque=0;
        const double loadRatio=clamp((B+H*de/g)/L,.30,.85);
        if(step%div==0) decelSensor=de;
        double usage=clamp((B+H*decelSensor/g)/L,.30,.85);
        for(int i=0;i<4;i++) {
            Wheel &w=wheels[i];
            const bool rear=i>=2;
            const double side=i%2==0?1.:-1., ax=rear?-B:A, ay=side*W*.5;
            const double vx=u-rate*ay, vy=v+rate*ax;
            const double belt=w.omega*R;
            const double slip=clamp((vx-belt)/max({1.,std::abs(vx),belt}),-1.,1.);
            const bool on=x-A+ax*c-ay*s>=edge;
            const double mu=on?gravel*(variant==1 ? 1.-.13*side : 1.):asphalt;
            const double peak=on?(variant==2?.30:.17+.09*loose):.14;
            const double end=on?(variant==2?1.10:.89+.06*loose):.76;
            const double fz=M*g*.5*(rear?1-loadRatio:loadRatio);
            if(step%div==0) {
                const double scale=w.loop.update(slip,speed,distance,rear,guess,grip,cycle,q[10]/1000.,q[11]);
                const double cmd=scale*M*g*.5*(rear?1-usage:usage)*R;
                w.target=delay==2?w.two:(delay==1?w.one:cmd);
                w.two=w.one; w.one=cmd;
                if(w.loop.applied && firstAdjust<0)firstAdjust=time;
            }
            const double lag=variant==3?.050:(variant==4?.010:.025);
            w.torque+=clamp((w.target-w.torque)/lag,-24000.,15000.)*dt;
            if(i==0) {frontCommand=w.target;frontTorque=w.torque;}
            // Combined friction limit, reduced lateral force at high longitudinal slip.
            double f=-mu*fz*shape(slip,peak,end);
            double lateral=-fz*9.*vy/max(1.,std::abs(vx))*(1.-std::abs(slip));
            double bound=mu*fz*max(1.,end);
            double force2=f*f+lateral*lateral;
            if(force2>bound*bound) {
                double factor=bound/std::sqrt(force2);
                lateral*=factor;
                f*=factor;
            }
            w.omega=max(0.,w.omega+dt*(-R*f-w.torque)/I);
            fx+=f;fy+=lateral;mz+=ax*lateral-ay*f;
            absMean+=.25*std::abs(slip);
            worst=max(worst,slip);
        }
        double a=-fx/M;
        if(response<0 && a>=.25*g)response=time;
        maxDecel=max(maxDecel,a);
        de+=dt*(a-de)/.035;
        if(trace && step%div==0){
            std::array<double,10> row{time,distance,speed,worst,frontCommand,frontTorque,a,rate*toDeg,y,yaw*toDeg};
            std::fwrite(row.data(),sizeof(double),row.size(),stdout);
        }
        double du=fx/M+rate*v,dv=fy/M-rate*u;
        x+=(u*c-v*s)*dt;y+=(u*s+v*c)*dt;
        distance+=speed*dt;
        u+=du*dt;v+=dv*dt;
        yaw+=rate*dt;rate+=mz/Iz*dt;
        maxLat=max(maxLat,std::abs(y)); maxYaw=max(maxYaw,std::abs(rate)*toDeg);
        maxHead=max(maxHead,std::abs(yaw)*toDeg);
        peakSlip=max(peakSlip,worst);slipIntegral+=absMean*dt;
        excess+=(worst>.30)*dt;locked+=(worst>=.95)*dt;
        time+=dt;
    }
    std::fprintf(stderr,"Unresolved stop at edge %.3f, asphalt %.3f, gravel %.3f\n",edge,asphalt,gravel);
    std::exit(8);
}
int main(int argc,char**argv) {
    bool trace=argc>1;
    Row input;
    while(std::fread(input.data(),sizeof(double),input.size(),stdin)==input.size()) {
        auto out=simulate(input,trace);
        if(!trace)std::fwrite(out.data(),sizeof(double),out.size(),stdout);
    }
    return std::ferror(stdin)||std::ferror(stdout);
}'''

import platform
METRICS = (
    "stop_m",
    "stop_s",
    "peak_slip",
    "high_slip_s",
    "near_lock_s",
    "max_yaw_deg_s",
    "max_lateral_m",
    "max_heading_deg",
    "mean_slip",
    "distance_to_1mps_m",
    "edge_time_s",
    "response_025g_s",
    "preview_update_s",
    "peak_decel_mps2",
)
TRACE = (
    "t_s",
    "s_m",
    "speed_mps",
    "max_slip",
    "front_command_Nm",
    "front_torque_Nm",
    "decel_mps2",
    "yaw_deg_s",
    "y_m",
    "heading_deg",
)
def compile_engine(folder):
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    check(cxx, "A C++17 compiler is required. Use a Kaggle image with g++ installed.")
    code = folder / "plant.cpp"
    exe = folder / "m7_plant"
    code.write_text(CPP)
    subprocess.run(
        [cxx, "-std=c++17", "-O3", "-ffp-contract=off", str(code), "-o", str(exe)],
        check=True,
    )
    return exe, subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]

def run_engine(exe, a, trace=False):
    check(np.isfinite(a).all() and a.shape[-1] == 12, "Invalid simulation input")
    if trace:
        check(a.size == 12, "Trace is for one event only")
    run = subprocess.run(
        [str(exe)] + (["trace"] if trace else []),
        input=np.ascontiguousarray(a, dtype=np.float64).tobytes(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    check(run.returncode == 0, run.stderr.decode(errors="replace"))
    out = np.frombuffer(run.stdout, dtype=np.float64)
    check(np.isfinite(out).all(), "Nonfinite dynamics")
    return out.reshape((-1, len(TRACE)) if trace else (*a.shape[:-1], len(METRICS)))

def load_replay():
    global REPLAY
    buf = base64.b64decode(VOTE_PAYLOAD)
    check(sha(buf) == VOTE_META["bank_sha256"], "Wrong M3 bank")
    REPLAY = []
    with np.load(io.BytesIO(buf), allow_pickle=False) as src:
        for i, n in enumerate(VOTE_META["group_counts"]):
            v = src["g" + str(i)]
            check(v.shape == (n, 3, 5) and np.all(v.sum(2) == 7), "Invalid group")
            REPLAY.append(v.astype("f") / 7)


def draw_groups(terrain, stream, visit, h):
    rng = np.random.default_rng([stream, 719, visit, h])
    n, t = terrain.shape
    repeated = rng.random((n, (t + 3) // 4)).repeat(4, axis=1)[:, :t]
    u = np.where(rng.random((n, t)) < PERSISTENCE, repeated, rng.random((n, t)))
    scores = np.empty((n, t, 5), np.float32)
    for i, items in enumerate(REPLAY):
        take = terrain == i
        scores[take] = items[(u[take] * len(items)).astype(int), REPLICA]
    return scores


def scan(raw, case):
    d, pred = forecast_scan(raw, case)
    count = len(raw["slip"])
    width = LENGTH - max(STEPS)
    result = {}
    for h in STEPS:
        rows = d["lead"] == h
        shape = (count, width)
        check(
            (d["issue"][rows].reshape(shape) == np.arange(width)).all()
            and (d["route"][rows].reshape(shape) == np.arange(count)[:, None]).all(),
            "Misaligned forecasts",
        )
        result[h] = {
            "mu": pred[:, rows, :].mean(0)[:, 2].reshape(shape),
            "vote": d["x"][rows, 1].reshape(shape),
            "sd": pred[:, rows, 2].astype(float).std(axis=0).reshape(shape),
            "support": d["terrain_support"][rows].reshape(shape),
            "history_sd": d["resid_spread"][rows].mean(1).reshape(shape),
            "weather": d["x"][rows, 5].reshape(shape),
        }
    return result


def at_pedal(issued, route, brake, noise, h, span=None):
    if span is None:
        span = h
    ticks = brake[:, None] - h + np.arange(span + 1)
    check(
        ticks.min() >= 0
        and (ticks <= brake[:, None]).all()
        and ticks.max() < issued["vote"].shape[1],
        "Forecast outside causal window",
    )
    votes = issued["vote"][route[:, None], ticks] >= 4 / 7 - 1e-6
    pairs = votes[:, :-1] & votes[:, 1:]
    fired = pairs.any(1)
    gap = pairs.argmax(1)
    mu = issued["mu"][route, brake - h + gap]
    return np.column_stack(
        [np.where(fired, np.maximum(0, gap + noise), -1), np.where(fired, mu, 0)]
    )


def records(block, n, case, stream):
    ROUTE_SEED["test"] = stream + block
    N_ROUTES["test"] = n
    raw = road("test", n, case)
    issued = scan(raw, case)
    terrain = raw["terrain"]
    route, edge = np.where((terrain[:, :149] == 0) & (terrain[:, 1:150] == 1))
    edge += 1
    check(np.unique(route).size == n, "Missing transition")
    first = np.r_[True, route[1:] != route[:-1], np.zeros(n, bool)]
    rng = np.random.default_rng([stream + block, 703])
    brake = edge - rng.integers(1, 5, len(route))
    # Every route starts with at least 27 m of asphalt. Include one true negative.
    route = np.r_[route, np.arange(n)]
    brake = np.r_[brake, np.full(n, 12)]
    edge = np.r_[edge, np.full(n, 12)]
    neg = np.arange(len(route)) >= len(route) - n
    noise = rng.normal(0, 0.35, len(route))
    previews = [at_pedal(issued[h], route, brake, noise, h) for h in STEPS]
    # The decision features come from observations up to the brake request.
    obs = issued[5]
    grid = brake[:, None] - 5 + np.arange(6)
    v = obs["vote"][route[:, None], grid]
    majority = v >= 4 / 7 - 1e-6
    pair = majority[:, :-1] & majority[:, 1:]
    idx = pair.argmax(1)
    r = np.arange(len(route))
    j = (route, brake - 5 + idx)
    k = (route, brake - 4 + idx)
    check(
        (k[1] <= brake).all() and np.array_equal(pair.any(1), previews[1][:, 0] >= 0),
        "Alert alignment",
    )
    extras = np.column_stack(
        [
            np.minimum(obs["vote"][j], obs["vote"][k]),
            np.where(idx > 0, v[r, np.maximum(0, idx - 1)], 0),
            pair.sum(1),
            abs(obs["mu"][j] - obs["mu"][k]),
            obs["sd"][j],
            obs["support"][j],
            obs["history_sd"][j],
            obs["weather"][j],
        ]
    )
    extras[~pair.any(1)] = 0
    base = raw["mu"][route, edge - 1]
    peak = np.where(neg, base, raw["mu"][route, edge])
    return np.column_stack(
        [
            route + block * n,
            edge,
            first,
            neg,
            raw["loose"][route, edge],
            raw["wet"][route, edge],
            base,
            peak,
            np.where(neg, 100.0, edge - brake),
            *previews,
            extras,
        ]
    )


def paired_records(block, case, stream, n):
    global REPLICA, PERSISTENCE
    PERSISTENCE = 0.0 if case == "independent_draws" else 0.60
    condition = "standard" if case == "independent_draws" else case
    reps = []
    for REPLICA in range(3):
        reps.append(records(block, n, condition, stream))
    x = np.stack(reps, axis=1)
    check(
        x.shape[-1] == len(INPUTS) and (x[:, :, :9] == x[:, :1, :9]).all(),
        "Seed mismatch",
    )
    for j in (9, 11, 13):
        check(((x[..., j] >= 0) == (x[..., j + 1] > 0)).all(), "Missing grip or alert")
    return x

def inputs(x):
    return x[..., list(OBS)].copy()


def features(o):
    # Local basis functions capture different behaviour at different distances.
    gap, grip = o[..., 0], o[..., 1]
    strength = o[..., 2]
    basis = np.exp(-0.5 * ((gap[..., None] - np.arange(0.0, 5.1, 0.75)) / 0.65) ** 2)
    return np.concatenate(
        (
            o,
            basis,
            basis * grip[..., None],
            np.stack((grip**2, grip * strength, strength - o[..., 3]), axis=-1),
        ),
        axis=-1,
    )


def predict(o, model):
    z = features(o)
    x = np.clip((z - np.array(model["mean"])) / np.array(model["scale"]), -5, 5)
    x = np.concatenate((np.ones_like(x[..., :1]), x), axis=-1)
    d = x @ np.asarray(model["mean_effect"])
    logit = x @ np.asarray(model["risk"])
    return (
        d[..., : len(ACTIONS)],
        d[..., len(ACTIONS) :],
        1 / (1 + np.exp(-np.clip(logit, -30, 30))),
    )


def fit(rows, results):
    observed = inputs(rows)
    fired = observed[..., 0] >= 0
    z = features(observed[fired])
    check(len(z) > 10 and np.isfinite(z).all(), "Too few fit alerts")
    center = z.mean(0)
    scale = np.maximum(z.std(0), 1.0e-4)
    u = np.column_stack([np.ones(len(z)), np.clip((z - center) / scale, -5, 5)])
    effect = (results[..., 1:, [0, 2]] - results[..., :1, [0, 2]])[fired] * 100
    target = np.column_stack([effect[:, :, 0], effect[:, :, 1]])
    penalty = np.eye(u.shape[1])
    penalty[0, 0] = 0
    coef = np.linalg.solve(u.T @ u + 30 * penalty, u.T @ target)
    long = effect[:, :, 0] > LONG_CM
    # Regularized logistic fit per candidate. A weak intercept penalty
    # keeps estimation finite in small development checks.
    reg = 10 * penalty
    reg[0, 0] = 0.05
    risks = []
    for y in long.T:
        b = np.zeros(u.shape[1])
        for iteration in range(40):
            p = 1 / (1 + np.exp(-np.clip(u @ b, -30, 30)))
            H = u.T @ ((p * (1 - p))[:, None] * u) + reg
            step = np.linalg.solve(H, u.T @ (p - y) + reg @ b)
            b -= step
            if np.linalg.norm(step) < 1e-8:
                break
        check(np.isfinite(b).all() and np.linalg.norm(step) < 1.0e-6, "Risk fit failed")
        risks.append(b)
    return dict(
        mean=center.tolist(),
        scale=scale.tolist(),
        mean_effect=coef.tolist(),
        risk=np.stack(risks, axis=1).tolist(),
        n_alerts=len(z),
        fit_long_rates=long.mean(0).tolist(),
    )


def decide(o, model, price, restrict=None):
    # Index 0 means leave slip feedback alone. Other indices are 1-based.
    stop, slip, prob = predict(o, model)
    loss = stop + SLIP_PRICE * slip + price * prob
    if restrict is not None:
        loss[..., np.arange(len(ACTIONS)) != restrict - 1] = np.inf
    best = loss.argmin(axis=-1)
    return np.where((o[..., 0] >= 0) & (loss.min(axis=-1) < 0), best + 1, 0)


def select(model, rows, results):
    o = inputs(rows)
    delta = (results - results[..., :1, :]) * 100
    cost = (
        delta[..., 0]
        + SLIP_PRICE * delta[..., 2]
        + RISK_PRICE * (delta[..., 0] > LONG_CM)
    )

    # Each validation road gets one vote, averaging its events and replays.
    def value(i):
        losses = np.take_along_axis(cost, i[..., None], axis=2)[..., 0].mean(1)
        r, ix = np.unique(rows[:, 0, 0], return_inverse=True)
        return float((np.bincount(ix, weights=losses) / np.bincount(ix)).mean())

    fixed = [value(np.where(o[..., 0] >= 0, j + 1, 0)) for j in range(len(ACTIONS))]
    prices = [value(decide(o, model, p)) for p in PENALTIES]
    fixed_id = int(np.argmin(fixed)) + 1
    return dict(
        **model,
        price=PENALTIES[int(np.argmin(prices))],
        fixed=fixed_id,
        val_loss_fixed=fixed,
        val_loss_policy=prices,
        validation_roads=int(np.unique(rows[:, 0, 0]).size),
        features=[INPUTS[i] for i in OBS],
        actions=ACTIONS,
        penalty_grid=PENALTIES,
        slip_price=SLIP_PRICE,
        risk_price=RISK_PRICE,
        long_cm=LONG_CM,
    )


def plan(x, model):
    # The first nine fields set the simulation environment and never enter decisions.
    o = inputs(x)
    stop, slip, prob = predict(o, model)
    fixed = model["fixed"]
    proposed = decide(o, model, model["price"])
    neutral = decide(o, model, 0)
    gated = decide(o, model, model["price"], fixed)
    check(
        (proposed == 0).all() or np.all((proposed == 0) | (neutral != 0)),
        "Inconsistent risk choice",
    )
    shape = x.shape[:2]
    ans = np.zeros((*shape, len(METHODS), len(POLICY_FIELDS)))
    ans[..., 0] = -1
    settings = np.array(((0, 0),) + ACTIONS)
    for index, name in enumerate(METHODS):
        if name == "ABS":
            continue
        k = {"preview_2m": 9, "preview_10m": 13}.get(name, 11)
        gap = x[..., k]
        action = {
            "fixed": fixed,
            "risk_off": neutral,
            "risk_fixed": gated,
            "M74": proposed,
        }.get(name, 1)
        a = np.where(gap >= 0, action, 0)
        row = ans[:, :, index]
        row[..., 0] = np.where(a > 0, gap, -1.0)
        row[..., 1] = np.where(a > 0, x[..., k + 1], 0.0)
        row[..., 2] = a
        row[..., 3:5] = settings[a]
        if k == 11:
            for j, metric in enumerate((stop, slip, prob)):
                chosen = np.take_along_axis(
                    metric, np.maximum(0, a - 1)[..., None], axis=-1
                )[..., 0]
                row[..., 5 + j] = np.where(a > 0, chosen, 0.0)
        else:
            row[..., 7] = -1  # No probability model for other ranges
    return ans


def simulate(exe, x, decisions, case):
    a = np.zeros((*decisions.shape[:-1], 12))
    a[..., :4] = x[..., None, [8, 6, 7, 4]]
    a[..., 4:6] = decisions[..., :2]
    a[..., 6] = VARIANTS.get(case, 0)
    a[..., 8] = DIV * (2 if case == "step_check" else 1)
    a[..., 9] = SPEED
    a[..., 10:] = decisions[..., 3:5]
    unique, inverse = np.unique(a.reshape(-1, 12), axis=0, return_inverse=True)
    y = run_engine(exe, unique)[inverse.ravel()].reshape(*a.shape[:-1], len(METRICS))
    off = a[..., 4] < 0
    check(
        (y[..., :2] > 0).all() and ((y[..., 2] >= 0) & (y[..., 2] <= 1)).all(),
        "Unresolved stop",
    )
    check(
        np.array_equal(y[off], np.broadcast_to(y[:, :, :1], y.shape)[off]),
        "Fallback differs from ABS",
    )
    check(
        (y[:, :, 0] == y[:, :1, 0]).all() and abs(y[..., 5:8]).max(initial=0) < 1e-8,
        "ABS or symmetry mismatch",
    )
    return y


def menu(exe, x):
    a = np.zeros((*x.shape[:2], len(ACTIONS) + 1, 5))
    a[..., 0] = -1
    a[:, :, 1:, :2] = x[:, :, None, 11:13]
    a[:, :, 1:, 3:5] = ACTIONS
    return simulate(exe, x, a, "standard")

# Road streams are disjoint. No evaluation result is used for selection.
FIT_STREAM = 1274101
VAL_STREAM = 1274201
STREAM = 1274301
DEV_STREAM = 1274401
FIT_BLOCKS = 8
VAL_BLOCKS = 4
BLOCKS = 16
PER_BLOCK = 128
DIV = 40
SPEED = 10.0
DRAW = 10000
REPLICA = 0
PERSISTENCE = 0.60
SWEEP = CORE + (
    "independent_draws",
    "cold_start",
    "asphalt",
    "delay20",
    "slow_lag",
    "early_edge",
    "late_edge",
    "step_check",
)
VARIANTS = {"delay20": 6, "slow_lag": 3}
# The first action exactly reproduces M7.3's nominal preview.
ACTIONS = ((35, 0.85), (15, 0.45), (15, 0.85), (35, 0.45), (55, 0.45), (55, 0.85))
SLIP_PRICE = 0.12
RISK_PRICE = 12.0
PENALTIES = (4.0, 8.0, 16.0, 32.0)
LONG_CM = 10.0
METHODS = (
    "ABS",
    "M63",
    "preview_2m",
    "preview_10m",
    "fixed",
    "risk_off",
    "risk_fixed",
    "M74",
)
LABELS = (
    "Reactive ABS",
    "Original 5 m",
    "2 m preview",
    "10 m preview",
    "Best fixed setting",
    "Risk term off",
    "Risk with fixed setting",
    "M7.4",
)
PLANNED = (
    ("ABS", "stop_cm"),
    ("ABS", "peak_slip_pp"),
    ("M63", "stop_cm"),
    ("M63", "long_pp"),
    ("risk_off", "long_pp"),
)
INPUTS = (
    "road",
    "entry_m",
    "first",
    "negative",
    "looseness",
    "wetness",
    "asphalt_mu",
    "gravel_mu",
    "edge_m",
    "gap_2",
    "mu_2",
    "gap_5",
    "mu_5",
    "gap_10",
    "mu_10",
    "pair_strength",
    "prior_vote",
    "pair_count",
    "adjacent_grip_diff",
    "grip_model_sd",
    "past_matches",
    "history_sd",
    "weather_cue",
)
# Explicit allowlist. No route ID, true location, future feedback or grip labels.
OBS = (11, 12, 15, 16, 17, 18, 19, 20, 21, 22)
POLICY_FIELDS = (
    "offset_est_m",
    "mu_hat",
    "action_index",
    "lead_ms",
    "gain",
    "est_stop_change_cm",
    "est_slip_change_pp",
    "prob_over10",
)

def selftest(exe):
    global REPLICA, PERSISTENCE
    sets = [
        set(range(stream, stream + n))
        for stream, n in (
            (FIT_STREAM, FIT_BLOCKS),
            (VAL_STREAM, VAL_BLOCKS),
            (STREAM, BLOCKS),
            (DEV_STREAM, 1),
        )
    ]
    past = set(META["used_streams"].values()) | {
        1062001,
        1062101,
        1082001,
        1092301,
        1183001,
    }
    for first in (770001, 971001, 1072001, 1173001, 1193001):
        past.update(range(first, first + 16))
    for ids in sets:
        check(ids and not ids & past and min(ids) > 1200000, "Road stream collision")
        past.update(ids)
    check(
        min(OBS) >= 9 and ACTIONS[0] == (35, 0.85) and len(set(ACTIONS)) == 6,
        "Invalid design",
    )
    REPLICA = 0
    PERSISTENCE = 0.6
    ROUTE_SEED["test"] = DEV_STREAM
    N_ROUTES["test"] = 8
    src = road("test", 8)
    first = scan(src, "standard")
    cut = 36
    alt = {k: v.copy() for k, v in src.items()}
    for k in ["mu", "loose", "wet", "terrain"]:
        alt[k][:] = 0
    for k in ["available", "force", "slip"]:
        alt[k][:, cut - DELAY + 1 :] = 0
    for j, h in enumerate(STEPS):
        alt["obs"][:, j, cut + h + 1 :] = 0
    changed = scan(alt, "standard")
    for h in STEPS:
        for field in first[h]:
            check(
                np.array_equal(
                    first[h][field][:, : cut + 1], changed[h][field][:, : cut + 1]
                ),
                "Future sample used",
            )
        check(
            (first[h]["mu"][:, cut + 1 :] != changed[h]["mu"][:, cut + 1 :]).any(),
            "Ineffective time test",
        )
        mock = {"vote": np.zeros((1, 25)), "mu": np.arange(25)[None, :] * 0.01}
        mock["vote"][0, 12 - h + 1 : 12 - h + 3] = 1
        args = (np.array([0]), np.array([12]), np.array([0.0]), h)
        check(np.allclose(at_pedal(mock, *args), [[1, (13 - h) * 0.01]]), "Wrong patch")
        mock["vote"][:] = 0
        mock["vote"][0, 12:] = 1
        check(np.array_equal(at_pedal(mock, *args), [[-1, 0]]), "Future vote used")
    x = paired_records(1, "standard", DEV_STREAM - 1, 12)
    y = menu(exe, x)
    model = dict(**fit(x, y), fixed=1, price=8.0)
    commands = plan(x, model)
    test = x.copy()
    test[..., :9] = 999
    check(np.array_equal(commands, plan(test, model)), "Policy read hidden road labels")
    test[..., 11:13] = [-1, 0]
    check(
        (plan(test, model)[:, :, [1, 4, 5, 6, 7], 0] == -1).all(),
        "Missed alert activated preview",
    )
    # Counterfactual fixture. An expensive high-risk action should be rejected.
    o = inputs(x[:1])
    o[..., 0] = 2.0
    toy = dict(model)
    cost = np.zeros_like(model["mean_effect"])
    cost[0, : len(ACTIONS)] = -1
    toy["mean_effect"] = cost
    toy["risk"] = np.zeros_like(model["risk"])
    check(
        (decide(o, toy, 0) > 0).all() and (decide(o, toy, 8) == 0).all(),
        "Risk term ignored",
    )
    res = simulate(exe, x, commands, "standard")
    check(np.array_equal(res[:, :, 1], y[:, :, 1]), "Nominal correction mismatch")
    v = np.array([5.0, 0.8, 0.33, 0.9, 2.0, 0.4, 0, 0, DIV, SPEED, 35, 0.85])
    t = v.copy()
    t[2] = 0.64
    p = run_engine(exe, v, True)
    q = run_engine(exe, t, True)
    check(
        np.array_equal(p[p[:, 1] < 4.9], q[q[:, 1] < 4.9]),
        "Hidden grip changed early braking",
    )
    for control, value in [(10, 55), (11, 0.45)]:
        t = v.copy()
        t[control] = value
        check(
            not np.array_equal(p, run_engine(exe, t, True)), "Inactive actuator setting"
        )
    print(
        "Passed timing, road separation, hidden-label, risk, gain and ABS fallback checks.",
        flush=True,
    )

def table(name, rows):
    check(len(rows) > 0, name + " empty")
    with (OUT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def group(raw, result):
    # Make a single row per independent road for each method and metric.
    roads, ix, count = np.unique(
        raw[:, 0].astype(int), return_inverse=True, return_counts=True
    )
    total = np.zeros((len(roads), *result.shape[1:]))
    np.add.at(total, ix, result)
    return roads, total / count[:, None, None]

def boot(diffs, n_draw):
    n = len(diffs)
    rng = np.random.default_rng([7051, n])
    means = []
    for k in range(0, n_draw, 125):
        b = min(125, n_draw - k)
        i = rng.integers(n, size=(b, n), dtype=np.int32) + n * np.arange(b)[:, None]
        m = np.bincount(i.ravel(), minlength=b * n).reshape(b, n)
        means.append(m @ diffs / n)
    return np.quantile(np.vstack(means), [0.025 / len(PLANNED), 0.025, 0.975, 1 - 0.025 / len(PLANNED)], axis=0)

REPORT_FILES = (
    "primary.csv",
    "means.csv",
    "paired.csv",
    "actions.csv",
    "calibration.csv",
    "risk.csv",
    "by_road.csv",
    "by_gap.csv",
    "comparison.svg",
    "sensitivity.svg",
)
UNITS = (
    "stop_cm",
    "peak_slip_pp",
    "long_pp",
    "high_ms",
    "lock_ms",
    "stop_ms",
    "to_1mps_cm",
    "accept_pp",
    "apply_pp",
    "before_pp",
)


def report(paths, model):
    tables = {n[:-4]: [] for n in REPORT_FILES if n.endswith(".csv")}
    baseline = METHODS.index("ABS")
    proposed = METHODS.index("M74")

    def evaluate(case, roads, scores, entries):
        ids = [j for j in range(len(METHODS)) if j != proposed]
        common = dict(case=case, roads=len(roads), entries=entries)
        avg = scores.mean(0)
        effects = scores[:, proposed : proposed + 1] - scores[:, ids]
        means = effects.mean(0)
        intervals = boot(effects.reshape(len(roads), -1), DRAW).reshape(4, *means.shape)
        for j, name in enumerate(METHODS):
            v = avg[j]
            tables["means"].append(
                dict(
                    **common,
                    method=name,
                    stop_m=v[0] / 100,
                    peak_slip_pct=v[1],
                    over10_pct=v[2],
                    time_above30_ms=v[3],
                    time_above95_ms=v[4],
                    stop_s=v[5] / 1000,
                    to_1mps_m=v[6] / 100,
                    accepted_pct=v[7],
                    applied_pct=v[8],
                    pre_contact_pct=v[9] if case != "asphalt" else None,
                )
            )
        for col, j in enumerate(ids):
            ref = METHODS[j]
            for k, unit in enumerate(UNITS):
                if case == "asphalt" and k == 9:
                    continue
                lo, a, b, hi = intervals[:, col, k]
                key = (ref, unit)
                row = dict(
                    **common,
                    method="M74",
                    reference=ref,
                    metric=unit,
                    change=means[col, k],
                    low95=a,
                    high95=b,
                )
                tables["paired"].append(row)
                if case == "balanced" and key in PLANNED:
                    tables["primary"].append(
                        dict(
                            **row,
                            low99=lo,
                            high99=hi,
                            finding="lower"
                            if hi < 0
                            else "higher"
                            if lo > 0
                            else "inconclusive",
                        )
                    )
        if case == "balanced":
            for i, road_id in enumerate(roads):
                for j, m in enumerate(METHODS):
                    tables["by_road"].append(
                        dict(
                            road=int(road_id),
                            method=m,
                            **dict(zip(UNITS, scores[i, j])),
                        )
                    )

    def describe(case, x, d, y):
        delta = (y[..., 0] - y[:, :, :1, 0]) * 100
        harm = delta > LONG_CM
        for j, name in enumerate(METHODS):
            a = d[:, :, j, 2].astype(int)
            accepted = a > 0
            active = y[:, :, j, 12] >= 0
            eligible = x[..., {"preview_2m": 9, "preview_10m": 13}.get(name, 11)] >= 0
            if name == "ABS":
                eligible = np.zeros_like(eligible)
            for action in range(len(ACTIONS) + 1):
                take = a == action
                tables["actions"].append(
                    dict(
                        case=case,
                        method=name,
                        index=action,
                        lead_ms=ACTIONS[action - 1][0] if action else None,
                        gain=ACTIONS[action - 1][1] if action else None,
                        events=int(take.sum()),
                        share_pct=100 * take.mean(),
                    )
                )
            r = delta[:, :, j]
            common = dict(case=case, method=name)
            p = d[:, :, j, 7]
            supported = name not in ("ABS", "preview_2m", "preview_10m")
            cal = accepted & supported
            phat, actual = p[cal], harm[:, :, j][cal].astype(float)
            brier = ref_brier = None
            if cal.any():
                base = np.asarray(model["fit_long_rates"])[a[cal] - 1]
                brier = ((phat - actual) ** 2).mean()
                ref_brier = ((base - actual) ** 2).mean()
                for lo, hi in zip(
                    [0, 0.025, 0.05, 0.10, 0.20, 0.40],
                    [0.025, 0.05, 0.10, 0.20, 0.40, 1.000001],
                ):
                    use = (phat >= lo) & (phat < hi)
                    if use.any():
                        tables["calibration"].append(
                            dict(
                                **common,
                                lower=lo,
                                upper=min(hi, 1.0),
                                count=int(use.sum()),
                                mean_predicted=phat[use].mean(),
                                observed_share=actual[use].mean(),
                            )
                        )
            tables["risk"].append(
                dict(
                    **common,
                    entry_seed_pairs=r.size,
                    alert_pct=100 * eligible.mean(),
                    accepted_pct=100 * accepted.mean(),
                    applied_pct=100 * active.mean(),
                    fallback_on_alert_pct=100 * (~accepted)[eligible].mean()
                    if eligible.any()
                    else None,
                    p05_cm=np.quantile(r, 0.05),
                    p95_cm=np.quantile(r, 0.95),
                    p99_cm=np.quantile(r, 0.99),
                    over10_longer_pct=100 * harm[:, :, j].mean(),
                    over10_shorter_pct=100 * (r < -LONG_CM).mean(),
                    selected_count=len(phat),
                    predicted_long_pct=100 * phat.mean() if len(phat) else None,
                    actual_long_when_selected_pct=100 * actual.mean()
                    if len(phat)
                    else None,
                    brier=brier,
                    constant_per_action_brier=ref_brier,
                )
            )
            if case == "standard":
                for gap in range(1, 5):
                    take = x[..., 8] == gap
                    if take.any():
                        tables["by_gap"].append(
                            dict(
                                method=name,
                                gap_m=gap,
                                entries=int(take[:, 0].sum()),
                                mean_vs_abs_cm=r[take].mean(),
                                accepted_pct=100 * accepted[take].mean(),
                                over10_longer_pct=100 * (r[take] > LONG_CM).mean(),
                            )
                        )

    core = []
    for case in SWEEP:
        pieces = [[], [], []]
        for path in paths:
            with np.load(path, allow_pickle=False) as z:
                for group_list, prefix in zip(pieces, ("x_", "d_", "y_")):
                    group_list.append(z[prefix + case])
        x, d, y = map(np.concatenate, pieces)
        delta = (y[..., 0] - y[:, :, :1, 0]) * 100
        applied = y[..., 12] >= 0
        reached = (
            applied
            & (y[..., 10] >= 0)
            & (y[..., 12] + (0.02 if case == "delay20" else 0) < y[..., 10])
        )
        values = np.stack(
            [
                y[..., 0] * 100,
                y[..., 2] * 100,
                (delta > LONG_CM) * 100,
                y[..., 3] * 1000,
                y[..., 4] * 1000,
                y[..., 1] * 1000,
                y[..., 9] * 100,
                (d[..., 2] > 0) * 100,
                applied * 100,
                reached * 100,
            ],
            axis=-1,
        )
        roads, summary = group(x[:, 0], values.mean(1))
        check(
            np.allclose(plan(x, model), d, rtol=1e-10, atol=1e-10),
            "Policy replay changed",
        )
        if case == "standard":
            common = x[:, :, :9].copy()
            base_roads = roads
        if case != "asphalt":
            check(
                np.array_equal(x[:, :, :9], common)
                and np.array_equal(roads, base_roads),
                "Unpaired roads",
            )
        if case in CORE:
            core.append(summary)
        evaluate(case, roads, summary, len(x))
        describe(case, x, d, y)
    evaluate("balanced", base_roads, np.mean(core, 0), len(common))
    tables["primary"].sort(
        key=lambda row: PLANNED.index((row["reference"], row["metric"]))
    )
    check(len(tables["primary"]) == len(PLANNED), "Missing contrast")
    for name, rows in tables.items():
        table(name + ".csv", rows)
    return tables["primary"]

def render(primary):
    def chart(name, title, description, panels, notes):
        svg = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="795" viewBox="0 0 1100 795"><rect width="1100" height="795" fill="#ffffff"/>'
        ]

        def text(x, y, s, size=15, color="#18344b", weight=400, anchor="start"):
            svg.append(
                f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
            )

        def line(x, y, x2, y2, color="#dce4eb", w=1):
            svg.append(
                f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>'
            )

        text(28, 34, "M7.4   /   SIMULATED BRAKING   /   36 KM/H", 13, "#007467", 700)
        text(28, 70, title, 26, weight=700)
        text(28, 98, description, 15)
        for j, (head, points) in enumerate(panels):
            y = 139 + j * 307
            text(28, y, head, 18, weight=700)
            text(1072, y, "Mean change  [interval]", 14, weight=700, anchor="end")
            span = max(0.001, max(abs(v) for row in points for v in row[1:])) * 1.05
            pos = lambda q: 550 + 208 * q / span
            step = 224 / len(points)
            svg.append(
                f'<rect x="16" y="{y + 11}" width="1068" height="{step}" fill="#ebf3fa"/>'
            )
            for f in [-1, -0.5, 0, 0.5, 1]:
                x = pos(f * span)
                line(
                    x,
                    y + 11,
                    x,
                    y + 235,
                    "#647e91" if not f else "#dce4eb",
                    1.6 if not f else 1,
                )
                text(x, y + 254, f"{f * span:.3f}", 13, anchor="middle")
            for i, (label, v, lo, hi) in enumerate(points):
                mid = y + 11 + step * (i + 0.5)
                color = "#007467" if hi < 0 else "#ad4316" if lo > 0 else "#506982"
                text(28, mid + 5, label, 15, weight=700 if not i else 400)
                line(pos(lo), mid, pos(hi), mid, color, 3)
                svg.append(f'<circle cx="{pos(v)}" cy="{mid}" r="5" fill="{color}"/>')
                text(
                    1072,
                    mid + 5,
                    f"{v:+.3f}    [{lo:+.3f}, {hi:+.3f}]",
                    14,
                    color,
                    700 if not i else 400,
                    "end",
                )
        text(28, 744, notes, 14)
        text(
            28,
            771,
            "Each road has equal weight. Intervals cover road sampling only. Simulated stops cannot establish real vehicle performance.",
            14,
        )
        (OUT / name).write_text("".join(svg) + "</svg>")

    with (OUT / "paired.csv").open() as file:
        data = {
            (r["case"], r["reference"], r["metric"]): r for r in csv.DictReader(file)
        }
    with (OUT / "means.csv").open() as file:
        averages = {(r["case"], r["method"]): r for r in csv.DictReader(file)}

    def point(label, case, ref, metric):
        row = data[(case, ref, metric)]
        return (label, *(float(row[key]) for key in ("change", "low95", "high95")))

    order = [0, 1, 2, 3, 4, 5, 6]
    chart(
        "comparison.svg",
        "Does M7.4 shorten stops and reduce peak slip?",
        "M7.4 minus each reference across four material conditions. Negative values favour M7.4. Lines show exploratory 95% intervals.",
        [
            (title, [point(LABELS[j], "balanced", METHODS[j], metric) for j in order])
            for title, metric in (
                ("Stopping distance   /   centimetres", "stop_cm"),
                ("Peak wheel slip   /   percentage points", "peak_slip_pp"),
            )
        ],
        "The five planned tests in the results table use wider 99% intervals. Read those before interpreting this breakdown.",
    )
    cases = [
        ("standard", "Standard"),
        ("independent_draws", "Independent sensor draws"),
        ("cold_start", "No previous visit"),
        ("delay20", "20 ms extra delay"),
        ("slow_lag", "Slower torque response"),
        ("early_edge", "Edge 0.75 m earlier"),
        ("late_edge", "Edge 0.75 m later"),
        ("step_check", "Half simulation step"),
        ("asphalt", "Asphalt only"),
    ]
    chart(
        "sensitivity.svg",
        "How sensitive is preview braking to the assumptions?",
        "Each row changes one condition. Outcomes use all relevant stops, including missed alerts and fallbacks. Exploratory 95% intervals.",
        [
            (
                "Stopping distance against ABS   /   centimetres",
                [point(n, c, "ABS", "stop_cm") for c, n in cases],
            ),
            (
                "Stops over 10 cm longer than ABS, M7.4 minus original 5 m   /   percentage points",
                [point(n, c, "M63", "long_pp") for c, n in cases],
            ),
        ],
        "The top panel compares mean distances. The bottom panel compares how often each policy exceeds the same matched ABS stop.",
    )

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp


def save_backup(out):
    path = out.parent / "goose_m74_backup.zip"
    tmp = path.with_suffix(".writing")
    with zipfile.ZipFile(tmp, "w") as z:
        for f in sorted(out.glob("*")):
            if f.is_file() and f.suffix in {
                ".py",
                ".cpp",
                ".md",
                ".npz",
                ".svg",
                ".csv",
                ".json",
                ".txt",
            }:
                z.write(
                    f,
                    out.name + "/" + f.name,
                    compress_type=zipfile.ZIP_STORED
                    if f.suffix == ".npz"
                    else zipfile.ZIP_DEFLATED,
                )
    os.replace(tmp, path)
    return path


def valid_file(path, key, block):
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) != key or int(z["block"]) != block:
                return False
            if "x" in z.files:
                x, y = z["x"], z["y"]
                return (
                    x.shape == (len(x), 3, len(INPUTS))
                    and y.shape == (len(x), 3, len(ACTIONS) + 1, len(METRICS))
                    and np.isfinite(x).all()
                    and np.isfinite(y).all()
                    and (y[..., 0] > 0).all()
                )
            for case in SWEEP:
                actions = z["d_" + case]
                if not np.isfinite(actions).all() or actions.shape != (
                    len(actions),
                    3,
                    len(METHODS),
                    len(POLICY_FIELDS),
                ):
                    return False
                x, y = z["x_" + case], z["y_" + case]
                if (
                    len(actions) != len(x)
                    or x.shape != (len(x), 3, len(INPUTS))
                    or y.shape
                    != (
                        len(x),
                        3,
                        len(METHODS),
                        len(METRICS),
                    )
                ):
                    return False
                if (
                    not np.isfinite(x).all()
                    or not np.isfinite(y).all()
                    or (y[..., 0] <= 0).any()
                ):
                    return False
            return True
    except Exception:
        return False


def restore(paths, key, root):
    def take(i, buf):
        path = paths[i]
        if valid_file(path, key, i):
            return
        tmp = path.with_suffix(".restore")
        tmp.write_bytes(buf)
        if valid_file(tmp, key, i):
            os.replace(tmp, path)
        else:
            tmp.unlink(missing_ok=True)

    archives = [OUT.parent / "goose_m74_backup.zip"]
    if root.is_dir():
        archives.extend(sorted(root.rglob("goose_m74_backup*.zip")))
        for folder in root.rglob("goose_m74"):
            if not folder.is_dir():
                continue
            for i, f in enumerate(paths):
                candidate = folder / f.name
                if (
                    candidate.is_file()
                    and candidate.stat().st_size < 32_000_000
                    and not valid_file(f, key, i)
                ):
                    take(i, candidate.read_bytes())
    for archive in archives:
        if not archive.is_file():
            continue
        try:
            with zipfile.ZipFile(archive) as z:
                entries = set(z.namelist())
                for i, f in enumerate(paths):
                    entry = "goose_m74/" + f.name
                    if (
                        entry in entries
                        and z.getinfo(entry).file_size < 32_000_000
                        and not valid_file(f, key, i)
                    ):
                        take(i, z.read(entry))
        except (OSError, zipfile.BadZipFile, EOFError):
            print("Skipping corrupt backup", archive.name)
    for i, f in enumerate(paths):
        if f.exists() and not valid_file(f, key, i):
            f.rename(f.with_suffix(".incompatible"))


def initialize():
    load_parameters()
    load_replay()


def calculate(block, key, exe, out, phase, model):
    result = dict(key=key, block=block)
    if phase in ("fit", "validation"):
        base = FIT_STREAM if phase == "fit" else VAL_STREAM
        x = paired_records(block, CORE[block % len(CORE)], base, PER_BLOCK)
        result.update(x=x, y=menu(exe, x))
    else:
        for case in SWEEP:
            if case in CORE or case in ("independent_draws", "cold_start"):
                data = paired_records(block, case, STREAM, PER_BLOCK)
                if case == "standard":
                    standard = data
                    keep = (data[:, 0, 3] == 0) & (data[:, 0, 4] >= 0.65)
                check(
                    np.array_equal(data[..., :9], standard[..., :9]),
                    "Changed roads or pedal",
                )
                if case in CORE:
                    check(
                        np.array_equal(
                            data[..., [9, 11, 13]], standard[..., [9, 11, 13]]
                        ),
                        "Changed detection",
                    )
                if case == "cold_start":
                    check((data[..., 20] == 0).all(), "History leaked")
                rows = data[keep]
            elif case == "asphalt":
                rows = standard[standard[:, 0, 3] > 0]
            else:
                rows = standard[keep].copy()
                if case in ("early_edge", "late_edge"):
                    offsets = rows[..., [9, 11, 13]]
                    shift = -0.75 if case == "early_edge" else 0.75
                    rows[..., [9, 11, 13]] = np.where(
                        offsets >= 0, np.maximum(0, offsets + shift), -1
                    )
            decisions = plan(rows, model)
            if case in ("step_check", "slow_lag", "delay20"):
                check(
                    np.array_equal(decisions, result["d_standard"]),
                    "Brake setting changed policy",
                )
            result["x_" + case] = rows
            result["d_" + case] = decisions
            result["y_" + case] = simulate(exe, rows, decisions, case)
    f = out / f"{phase}_{block:03d}.npz"
    temp = f.with_suffix(".writing")
    with temp.open("wb") as w:
        np.savez_compressed(w, **result)
    check(valid_file(temp, key, block), "Checkpoint failed verification")
    os.replace(temp, f)
    return block


def stage(phase, total, config, exe, start, limit, model=None):
    phase_start = time.monotonic()
    key = sha(json.dumps([config, phase], sort_keys=True).encode())
    paths = [OUT / f"{phase}_{i:03d}.npz" for i in range(total)]
    restore(paths, key, Path(sys.argv[3]))
    pending = [i for i, p in enumerate(paths) if not valid_file(p, key, i)]
    count = total - len(pending)
    print(
        phase.upper(),
        "| Restored",
        count,
        "of",
        total,
        "compatible road blocks.",
        flush=True,
    )
    marker = OUT / "complete.json"
    marker.unlink(missing_ok=True)
    workers = min(2, os.cpu_count() or 1, len(pending))
    if workers:
        if time.monotonic() - start >= limit and phase != "fit":
            print(
                "Budget reached before", phase, "| Save goose_m74_backup.zip to resume."
            )
            save_backup(OUT)
            return None
        done = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
        ) as pool:
            active = set()
            while pending or active:
                while (
                    pending
                    and len(active) < workers
                    and (not done or time.monotonic() - start < limit)
                ):
                    block = pending.pop(0)
                    active.add(
                        pool.submit(calculate, block, key, exe, OUT, phase, model)
                    )
                if not active:
                    break
                task = next(as_completed(active))
                i = task.result()
                active.remove(task)
                count += 1
                done += 1
                save_backup(OUT)
                duration = time.monotonic() - phase_start
                print(
                    f"[{'#' * count}{'.' * (total - count)}] {count}/{total} | {count * PER_BLOCK} roads | block {i} verified | approx {(total - count) * duration / done / 60:.1f} min left in this phase",
                    flush=True,
                )
    if count < total:
        print(
            "PARTIAL | Save goose_m74_backup.zip and resume from the saved output.",
            flush=True,
        )
        return None
    check(
        all(valid_file(p, key, i) for i, p in enumerate(paths)),
        "Incomplete results",
    )
    return paths


def read_development(paths):
    xs, ys = [], []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            xs.append(z["x"])
            ys.append(z["y"])
    return np.concatenate(xs), np.concatenate(ys)


def run():
    global OUT
    start = time.monotonic()
    OUT = Path(sys.argv[1])
    limit = float(sys.argv[2]) * 60
    check(limit > 0, "Enter a positive simulation budget in minutes")
    initialize()
    with tempfile.TemporaryDirectory() as folder:
        exe, compiler = compile_engine(Path(folder))
        config = dict(
            compiler=compiler,
            numpy=np.__version__,
            platform=platform.machine(),
            weights=META,
            sensor_bank=VOTE_META,
            actions=ACTIONS,
            fit_stream=FIT_STREAM,
            validation_stream=VAL_STREAM,
            fit_blocks=FIT_BLOCKS,
            validation_blocks=VAL_BLOCKS,
            decision_fields=POLICY_FIELDS,
            contrasts=PLANNED,
            bootstrap_draws=DRAW,
            variant_by_case=VARIANTS,
            script=sha(Path(__file__).read_bytes()),
            plant=sha(CPP.encode()),
            blocks=BLOCKS,
            per_block=PER_BLOCK,
            first_stream=STREAM,
            seeds=SEEDS,
            fields=INPUTS,
            outputs=METRICS,
            cases=SWEEP,
            methods=METHODS,
            input_axes=["event", "vision_seed", "field"],
            output_axes=["event", "vision_seed", "method", "metric"],
            primary="Five planned comparisons of M7.4, equal-weight material conditions. Paired road bootstrap with Bonferroni intervals.",
        )
        print(
            "M7.4 | CPU simulation | 36 km/h |",
            FIT_BLOCKS * PER_BLOCK,
            "fit,",
            VAL_BLOCKS * PER_BLOCK,
            "validation,",
            BLOCKS * PER_BLOCK,
            "held out",
            flush=True,
        )
        selftest(exe)
        (OUT / "plant.cpp").write_text(CPP)
        marker = OUT / "complete.json"
        for name in (*REPORT_FILES, "locked_policy.json", "complete.json"):
            (OUT / name).unlink(missing_ok=True)
        (OUT / "protocol.json").write_text(json.dumps(config, indent=2))
        train = stage("fit", FIT_BLOCKS, config, exe, start, limit)
        if train is None:
            return
        model = fit(*read_development(train))
        val = stage("validation", VAL_BLOCKS, config, exe, start, limit)
        if val is None:
            return
        model = select(model, *read_development(val))
        encoded = json.dumps(model, sort_keys=True, indent=2, allow_nan=False).encode()
        (OUT / "locked_policy.json").write_bytes(encoded)
        config["policy_sha256"] = sha(encoded)
        key = sha(json.dumps([config, "block"], sort_keys=True).encode())
        (OUT / "protocol.json").write_text(json.dumps(config, indent=2))
        print(
            "Locked on validation roads | risk penalty",
            model["price"],
            "| fixed setting",
            ACTIONS[model["fixed"] - 1],
            "| SHA256",
            sha(encoded)[:16],
            flush=True,
        )
        paths = stage("block", BLOCKS, config, exe, start, limit, model)
        if paths is None:
            return
        check(
            sha((OUT / "locked_policy.json").read_bytes()) == config["policy_sha256"],
            "Policy changed",
        )
        print("Computing paired intervals across roads...", flush=True)
        primary = report(paths, model)
        render(primary)
        check(all((OUT / f).is_file() for f in REPORT_FILES), "Incomplete reports")
        info = dict(
            key=key,
            primary=primary,
            complete=True,
            files={
                p.name: sha(p.read_bytes())
                for p in sorted(OUT.glob("*"))
                if p.is_file()
                and p.suffix
                in {".npz", ".py", ".cpp", ".md", ".txt", ".csv", ".json", ".svg"}
            },
        )
        marker.write_text(json.dumps(info, allow_nan=False, indent=2))
        path = save_backup(OUT)
        with zipfile.ZipFile(path) as z:
            check(
                z.testzip() is None and OUT.name + "/complete.json" in z.namelist(),
                "Final archive failed verification",
            )
        print("COMPLETE |", path, round(path.stat().st_size / 1e6, 1), "MB", flush=True)


if __name__ == "__main__":
    run()