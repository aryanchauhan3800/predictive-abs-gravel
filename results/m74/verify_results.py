"""Recalculate M7.4 outcomes and paired intervals from recorded stops only."""

from pathlib import Path
import csv, hashlib, io, json, zipfile
import numpy as np

here = Path(__file__).resolve().parent
archive = here / "goose_m74_backup.zip"


def digest(b):
    return hashlib.sha256(b).hexdigest()


signature = digest(archive.read_bytes())
assert signature == "f842ce9bf02cf060179b2f30c848a9d0f23c6a87696ba5276f0d45a35a240bc4"
cases = ["standard", "stable", "independent", "resurfaced"]
road, stops, policies = [], [], []
with zipfile.ZipFile(archive) as z:

    def get(name):
        return z.read("goose_m74/" + name)

    assert z.testzip() is None
    complete = json.loads(get("complete.json"))
    assert complete["complete"] and all(
        digest(get(k)) == v for k, v in complete["files"].items()
    )
    cfg = json.loads(get("protocol.json"))
    assert cfg["policy_sha256"] == digest(get("locked_policy.json"))
    assert cfg["script"] == digest(get("experiment.py"))
    assert cfg["plant"] == digest(get("plant.cpp"))
    assert cfg["bootstrap_draws"] == 10000
    for field in ["fit", "validation", "block"]:
        assert (
            sum(
                k.startswith(field + "_") and k.endswith(".npz")
                for k in complete["files"]
            )
            == dict(fit=8, validation=4, block=16)[field]
        )
    tests = list(csv.DictReader(io.StringIO(get("primary.csv").decode())))
    for i in range(16):
        with np.load(io.BytesIO(get(f"block_{i:03d}.npz")), allow_pickle=False) as f:
            assert int(f["block"]) == i and str(f["key"]) == complete["key"]
            x = f["x_standard"]
            assert np.all(x[..., 4] >= 0.65) and np.all(x[..., 3] == 0)
            assert np.all((x[..., 0] // 128) == i)
            road.extend(x[:, 0, 0])
            y = np.stack([f["y_" + c] for c in cases], 1)
            a = np.stack([f["d_" + c] for c in cases], 1)
            for c in cases:
                assert np.array_equal(f["x_" + c][..., :9], x[..., :9])
            mask = a[..., 2] == 0
            assert np.array_equal(
                y[mask], np.broadcast_to(y[..., :1, :], y.shape)[mask]
            )
            stops.append(y)
            policies.append(a)
y = np.concatenate(stops)
a = np.concatenate(policies)
road = np.array(road)
assert len(road) == 1244 and len(np.unique(road)) == 1044
names = cfg["methods"]
abs_i, old, off, new = [names.index(k) for k in ["ABS", "M63", "risk_off", "M74"]]
longer = y[..., 0] > y[..., abs_i : abs_i + 1, 0] + 0.10
values = 100 * np.stack((y[..., 0], y[..., 2], longer), axis=-1)


def by_road(x):
    return np.stack([x[road == r].mean(axis=(0, 1, 2)) for r in np.unique(road)])


scores = by_road(values)
outcomes = scores.mean(0)
checks = [(abs_i, 0), (abs_i, 1), (old, 0), (old, 2), (off, 2)]
changes = np.stack([scores[:, new, k] - scores[:, j, k] for j, k in checks], 1)
rng = np.random.default_rng([7051, len(scores)])
draws = []
for _ in range(100):
    ix = rng.integers(len(scores), size=(100, len(scores)), dtype=np.int32)
    draws.append(changes[ix].mean(axis=1))
limits = np.quantile(np.vstack(draws), [0.005, 0.995], axis=0)
result = []
for i, ((j, k), r) in enumerate(zip(checks, tests)):
    assert (
        r["reference"] == names[j]
        and r["metric"] == ("stop_cm", "peak_slip_pp", "long_pp")[k]
    )
    val = [changes[:, i].mean(), *limits[:, i]]
    np.testing.assert_allclose(
        val, [float(r[t]) for t in ("change", "low99", "high99")], rtol=0, atol=1e-9
    )
    result.append([r["reference"], r["metric"], *val])
d0 = a[..., off, 2]
d1 = a[..., new, 2]
assert not ((d0 == 0) & (d1 > 0)).any()
switched = (d0 != d1) & (d1 > 0)
abstained = (d0 > 0) & (d1 == 0)
effect = longer[..., off].astype(int) - longer[..., new].astype(int)


def rate(v):
    return float(100 * by_road(v.astype(float)).mean())


diag = {
    "changed_action_pp": rate(switched),
    "fallback_pp": rate(abstained),
    "net_reduction_from_changed_action_pp": rate(effect * switched),
    "net_reduction_from_fallback_pp": rate(effect * abstained),
    "unchanged_pp": rate(d0 == d1),
    "gentler_off_pct": rate(a[..., off, 4] == 0.45),
    "gentler_on_pct": rate(a[..., new, 4] == 0.45),
    "risk_reduction_pct": 100 * (1 - outcomes[new, 2] / outcomes[off, 2]),
    "m63_reduction_pct": 100 * (1 - outcomes[new, 2] / outcomes[old, 2]),
    "distance_reduction_pct": 100 * (1 - outcomes[new, 0] / outcomes[abs_i, 0]),
}
record = dict(
    zip_sha256=signature,
    files_verified=len(complete["files"]),
    roads=len(scores),
    entries=len(road),
    tests=result,
    descriptive=diag,
)
print(json.dumps(record, indent=2))
(here / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
