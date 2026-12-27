"""CL1759. Frozen archive, held-out film reissue and hindsight coverage bounds."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import lift_archive as fit

OLD = fit.ROOT.parent/"cl1756_strike_projection/results.json.gz"
ROLES = ("base", "global", "local", "reflected", "base_fixed", "global_fixed", "local_fixed")
RESULTS = fit.ROOT/"results.json.gz"


def probe(study, play, sim, sample, training, prior):
    e, p, x, state, old = sample
    assert old["seed"] == prior["seed"]
    base = study.base
    policies, keys, advantages = training
    ids, expected = fit.select(keys, advantages, fit.key(state))
    if len(x) == 0:
        ids[:] = 0
    selected = [0, *ids]
    controls = selected[:3]
    # Evaluate the whole bank for a hindsight ceiling. Selection already completed.
    def issue(w, learning):
        return play(p, e, fit.rates(x, w), np.repeat(state[None], len(w), axis=0),
                    learning=learning)
    sets = [issue(policies, "carry"), issue(policies[controls], "fixed")]
    u, q = [np.concatenate(items) for items in zip(*sets, strict=True)]
    fit.check(base, e, u)
    n = fit.grades(base, sim, p, e, u, range(-6, 7))
    for i, doc in ((0, old), (0, prior["active"]), (len(policies), prior["fixed"])):
        np.testing.assert_array_equal(u[i, :, 1:4], doc["pitch"][0])
        for j, name in enumerate(("phases", "high_phases")):
            np.testing.assert_array_equal(n[j, :, i], np.asarray(doc[name])[:, 0])
    k, end = e["r"]["start"], e["stop"]
    full = k is not None and end < len(e["tape"])
    motion = []
    for i, t in enumerate(u):
        if k is None:
            motion.append(None)
            continue
        y = base.run.audit.archive.measured(p, t)
        np.testing.assert_allclose(y[:-1, 1:4], q[i], atol=1e-8, rtol=0)
        m = base.run.audit.motion(p, t, k, end)
        if not full:
            m["hold_deg"] = None
        motion.append(m)
    first = [study.ref.compare_prefix(i, 0, k, end, u, q) for i in range(len(u))]
    group = old["seed"] if old["panel"] == 1750 else old["group"]
    return dict(seed=old["seed"], panel=old["panel"], group=group, offer=old["offer"],
                active=k is not None, stopped=full, key=fit.key(state), choices=selected,
                indices=[*selected, *range(len(policies), len(policies)+3)],
                expected=expected, first=first, pitch=u[:, :, 1:4].astype(int), phases=n,
                motion=motion)


def totals(rows):
    n = np.stack([r["phases"][:, :, r["indices"]] for r in rows])
    result = {}
    for i, role in enumerate(ROLES):
        groups = Counter()
        hit = n[:, 0, 6, i]
        delta = hit-n[:, 0, 6, 0]
        for r, x in zip(rows, delta, strict=True):
            groups[r["panel"], r["group"]] += int(x)
        a = dict(gain=delta.clip(min=0).sum(), loss=(-delta).clip(min=0).sum(),
                 gained_opening=((hit > 0) & (n[:, 0, 6, 0] == 0)).sum(),
                 lost_opening=((hit == 0) & (n[:, 0, 6, 0] > 0)).sum(),
                 lost_repeats=(np.maximum(n[:, 0, 6, 0]-1, 0)-np.maximum(hit-1, 0)).clip(min=0).sum(),
                 nominal=n[:, :, 6, i].sum(0), floor=n[:, :, :, i].min(2).sum(0),
                 reaches=[(hit >= j).sum() for j in (1, 2, 3, 4, 8)], median=np.median(hit),
                 omission=int(delta.sum())-max(groups.values()),
                 changed=sum(r["first"][r["indices"][i]] is not None for r in rows))
        data = [r["motion"][r["indices"][i]] for r in rows if r["active"]]
        for name in ("issued", "measured"):
            a[name] = dict(rapid=sum(m[name]["rapid"] for m in data),
                           turns=sum(m[name]["reversals"] for m in data),
                           axis=np.sum([m[name]["axis_turns"] for m in data], axis=0),
                           **{k: np.mean([m[name][k] for m in data if m[name][k] is not None])
                              for k in ("speed", "jerk_per_speed")})
        tail = [m["hold_deg"] for m in data if m["hold_deg"] is not None]
        a["tail"] = [len(tail), np.median(tail), max(tail)]
        result[role] = a
    return result


def coverage(rows, size):
    """Hindsight only. A stricter diagnostic protects all 26 grades per offer."""
    a = np.stack([r["phases"][:, :, :size] for r in rows])
    nominal = a[:, :, 6]
    floor = a.min(axis=2)
    preserve = (a >= a[:, :, :, :1]).all(axis=(1, 2))
    cost = np.array([[m["measured"]["rapid"] if m else 0 for m in r["motion"][:size]]
                     for r in rows])
    quiet = preserve & (cost <= cost[:, :1])
    def best(mask):
        return dict(nominal=(nominal*mask[:, None]).max(2).sum(0),
                    floor=(floor*mask[:, None]).max(2).sum(0))
    # An arm-conditional choice must agree when the public Ready key is identical.
    bucket = {}
    for j, r in enumerate(rows):
        bucket.setdefault(r["key"].tobytes(), []).append(j)
    common = np.zeros_like(preserve)
    total = np.zeros(2, int)
    for idx in bucket.values():
        common[idx] = np.all(quiet[idx], axis=0)
        total += (floor[idx].sum(0)*common[idx[0]]).max(axis=1)
    return dict(unrestricted=best(np.ones_like(preserve)), preserve=best(preserve),
                quiet=best(quiet), keys=len(bucket), shared_floor=total,
                same_key_bundles=[idx for idx in bucket.values() if len(idx) > 1],
                quiet_choices=[np.flatnonzero(x) for x in quiet],
                nominal=nominal.sum(0), floor=floor.sum(0), rapid=cost.sum(0))


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def main():
    from . import strike_lookup as study
    base = study.base
    cpu = base.run.audit.archive.cpu_time
    files = [fit.FIT, Path(__file__), OLD]
    assert sha256(OLD.read_bytes()).hexdigest() == "b01d95dcc663a8452eab2fccfe76d87e6a9487192ab54553a459ed1214eea3f6"
    prior = read(OLD)["rows"][72:]
    doc = read(fit.FIT)
    assert base.src.pins(list(map(Path, doc["pins"]))) == doc["pins"]
    policies = np.array([np.zeros((4, 3)), *(r["gains"] for r in doc["archive"])])
    keys = np.array([r["key"] for r in doc["training"]])
    advantages = np.array([np.zeros(len(keys)), *(r["advantages"] for r in doc["archive"])]).T
    train_ids = {r["seed"] for r in doc["training"]}
    rows = []
    with base.fit.runtime() as (play, sim):
        for sample, old in zip(fit.records(study, files, False), prior, strict=True):
            assert sample[-1]["seed"] not in train_ids
            rows.append(probe(study, play, sim, sample, (policies, keys, advantages), old))
            if len(rows) % 24 == 0:
                print(len(rows), cpu(), flush=True)
    assert len(rows) == len({r["seed"] for r in rows}) == 88
    splits = dict(all=rows, first=[r for r in rows if not r["offer"]],
                  later=[r for r in rows if r["offer"]])
    splits.update({str(k): [r for r in rows if r["panel"] == k] for k in (1726, 1737, 1749, 1750)})
    stats = {name: totals(part) for name, part in splits.items()}
    bound = coverage(rows, len(policies))
    fit.write(RESULTS, dict(stats=stats, roles=ROLES, coverage=bound, rows=rows,
                            cpu=cpu(), pins=base.src.pins(files)))
    print("Measured CPU", cpu())


if __name__ == "__main__":
    main()
