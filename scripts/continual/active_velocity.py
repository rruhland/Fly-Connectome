"""CL1876. Grade saved CL1867 trajectories on a common velocity scale."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl1876_active_velocity")
SOURCE = Path("artifacts/cl1867_body_surprise")
PINS = {
    ROOT/"PROTOCOL.md": "869cabff3e522d0b9af2ed11b190a781fca56b17600fd0f93f6d5c779e4f4dd2",
    SOURCE/"play.json.gz": "c52ad63b2bdbde1a43f80b0fa7196cd1c48301a39c1c79e4a8642319caa878dd",
    SOURCE/"movement.json": "06d429a78fcc92f0b52fbf2d96ef471447fda3c940b784fdd729be403140b733",
}
SCALE = 30.*360/4096
WINDOWS = {"first3": (0, 3), "first5": (0, 5), "later": (5, 16),
           "active": (0, 16), "hold": (16, 31)}
ROLES = ("raw", "full", "frozen", "reset")


def inputs(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PINS[path]:
        raise ValueError(f"Changed input {path}")
    return raw


def traces(rows):
    y, q, u = (np.asarray([r[k] for r in rows]) for k in ("actual", "q", "u"))
    np.testing.assert_array_equal(np.floor(y+.5), q)
    return y, q, u


def paired(rows, controls, raw):
    """Return the continuous counterpart to every encoder target."""
    for r, c in zip(rows, controls, strict=True):
        for k in ("group", "slot", "schedule", "body", "key", "preceding",
                  "law", "delay", "prefix", "target"):
            if r[k] != c[k]:
                raise ValueError(f"Unmatched {k}")
        if any(c["load"]):
            raise ValueError("Loaded reference")
    actual, readings, writes = traces(rows)
    y, _, u = traces(controls)
    np.testing.assert_array_equal(writes[:, :, raw], u[:, :, raw])
    np.testing.assert_array_equal(actual[:, 0], y[:, 0])
    target = y[:, :, raw:raw+1]
    np.testing.assert_array_equal(np.floor(target[:, :, 0]+.5), [r["target"] for r in rows])
    return actual, readings, writes, target


def velocity(path, reference):
    """Absolute difference of signed interval velocities, in degrees per second."""
    return abs(np.diff(path, axis=1)-np.diff(reference, axis=1))*SCALE


def timing(u, y, q, full, other, reads=(1, 3, 5, 9, 12, 16)):
    def changed(a, tolerance=0.):
        return abs(a[:, :, full]-a[:, :, other]).sum(-1) > tolerance
    events = {"command": changed(u), "continuous": changed(y[:, 1:], 1.e-8),
              "encoder": changed(q[:, 1:])}
    if np.any(events["encoder"] & ~np.logical_or.accumulate(events["command"], axis=1)):
        raise ValueError("Encoder differed before any write")
    return {str(i): {key: {"at": int(m[:, i-1].sum()), "by": int(m[:, :i].any(1).sum())}
                     for key, m in events.items()} for i in reads}


def compare(delta, histories):
    """Positive delta means full reduced error relative to this comparator."""
    omitted = [delta[histories != h].mean() for h in np.unique(histories)]
    return dict(gains=int((delta > 1.e-7).sum()), losses=int((delta < -1.e-7).sum()),
                mean_gain=delta.mean(), min_omit=min(omitted), max_omit=max(omitted))


def summarize(rows, controls, roles, published):
    y, q, u, target = paired(rows, controls, roles.index("raw"))
    encoder = np.floor(target+.5)
    mixed = velocity(y, encoder)[:, :16]
    for i, name in enumerate(roles):
        np.testing.assert_allclose(mixed[:, :, i].mean(), published[name]["measured"]["velocity_error"],
                                   atol=1.e-10, rtol=0.)
    ids = np.array([r["group"] for r in rows])
    slot = np.array([r["slot"] for r in rows])
    np.testing.assert_array_equal(ids, np.repeat(np.arange(24), 6))
    np.testing.assert_array_equal(slot, np.tile(np.arange(6), 24))
    switch = slot == [r["schedule"].index("B") for r in rows]
    back = slot == [r["schedule"].index("BA")+1 for r in rows]
    groups = dict(all=slot >= 0, first=slot == 0, repeat=(slot > 0) & ~switch & ~back,
                  switch=switch, restored=back)
    full = roles.index("full")
    frozen = roles.index("frozen")
    np.testing.assert_array_equal(u[slot == 0, 0, full], u[slot == 0, 0, frozen])
    np.testing.assert_array_equal(u[slot == 0, :, frozen], u[slot == 0, :, roles.index("raw")])
    continuous = velocity(y, target)
    quantized = velocity(q, encoder)
    position = abs((y-target)[:, 1:])
    result = {}
    for name, use in groups.items():
        active = continuous[use, :16].mean((1, 3))
        measures, comparisons, deadlines = {}, {}, {}
        for role in ROLES:
            i = roles.index(role)
            measures[role] = dict(
                velocity={k: continuous[use, a:b, i].mean() for k, (a, b) in WINDOWS.items()},
                position={k: position[use, a:b, i].mean() for k, (a, b) in WINDOWS.items()},
                active_by_joint=continuous[use, :16, i].mean((0, 1)).tolist(),
                active_rounded=quantized[use, :16, i].mean(),
                active_mixed=mixed[use, :, i].mean())
            if role != "full":
                comparisons[role] = compare(active[:, i]-active[:, full], ids[use])
            if role in ("frozen", "reset"):
                deadlines[role] = timing(u[use], y[use], q[use], full, i)
        result[name] = dict(n=int(use.sum()), measures=measures, full_vs=comparisons,
                            differences=deadlines)
    return result


def audit():
    inputs(ROOT/"PROTOCOL.md")
    data = json.loads(gzip.decompress(inputs(SOURCE/"play.json.gz")))
    published = json.loads(inputs(SOURCE/"movement.json"))["stats"]
    panels = data["panels"]
    return {k: summarize(panels[k], panels["delayed"], data["roles"], published[k]["all"])
            for k in ("combined", "reversed")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    path = ROOT/"results.json"
    raw = (json.dumps(audit(), allow_nan=False, indent=2)+"\n").encode()
    if args.record:
        with path.open("xb") as f:
            f.write(raw)
    elif raw != path.read_bytes():
        raise ValueError("Results differ")
    print(path, "CPU seconds", round(process_time(), 3))


if __name__ == "__main__":
    main()
