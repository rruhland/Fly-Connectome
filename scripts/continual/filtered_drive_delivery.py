"""CL1529. Matched-time public measurements for CL1516's original and changed strokes."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import filtered_drive as model
from .filtered_drive_delivery_replay import ROOT, digest


def decompose(arm, q, times):
    read = model.interpolate(q, np.r_[times-1., times])
    pose = arm.pose(read)
    pose[:, 3:] *= np.sign(pose[:, 4:5])
    previous, current = np.split(pose, 2)
    return current[:, 3:], (current[:, :3]-previous[:, :3])*60.


def parts(n, v, other_n, other_v, speed):
    translate = np.sum(.5*(other_n+n)*(other_v-v), axis=1)
    axis = np.sum(.5*(other_v+v)*(other_n-n), axis=1)
    return np.column_stack((translate, axis, speed-translate-axis))


def measure(arm, shift, game, saved, row, tape):
    request = game["requests"][0]
    p, = game["points"]
    assert saved["game"] == tape["game"] == row["game"]
    assert saved["id"] == tape["id"] == row["id"] == p["card"]["id"]
    tick = request["tick"]
    f = np.array(request["choice"]["f"])
    at = row["at"]
    first = saved["first"]
    original = np.array([[p["obs"][t][2], p["actions"][t][:5]]
                         for t in range(tick, tick+saved["base"]["steps"])])
    changed = np.array(tape["tape"])
    assert digest(original) == saved["base"]["sha256"]
    assert digest(changed) == saved["drive"]["sha256"]
    assert at == saved["edits"][0]["at"]
    q, alt = original[:, 0], changed[:, 0]
    length = min(len(q), len(alt))
    assert np.flatnonzero(np.any(original[:length, 1] != changed[:length, 1], axis=1))[0] == first
    onset = int(np.flatnonzero(np.any(q[:length] != alt[:length], axis=1))[0])
    assert onset > first

    def compare(time):
        return model.window(arm, shift, f, time, alt)-model.window(arm, shift, f, time, q)

    np.testing.assert_array_equal(compare(first)[:3], 0.)
    base = model.window(arm, shift, f, at, q)
    np.testing.assert_allclose(base, np.subtract(row["base"], row["base_error"]), atol=1e-12, rtol=0)
    effect = compare(at)
    times = at+model.OFFSETS
    split = parts(*decompose(arm, q, times), *decompose(arm, alt, times), effect[:, 0])
    return dict(game=saved["game"], id=saved["id"], effect=effect.tolist(), split=split.tolist(),
                whole=compare(np.floor(at))[2].tolist(), at=at, first=first, onset=onset,
                predicted=row["effect"], public=row["public"])


def main():
    from scripts.experimental import tt1065_rotary_transfer as body
    sources = [ROOT.parent/"cl1507_response_transfer/carry/live-0.json.gz",
               model.old.ROOT/"results.json", model.ROOT/"results.json", ROOT/"tapes.json.gz"]
    data, prior, audit, records = [json.loads(gzip.decompress(f.read_bytes()) if f.suffix == ".gz"
                                            else f.read_bytes()) for f in sources]
    for source in (data, prior, audit, records):
        for file, pin in source["pins"].items():
            assert sha256(Path(file).read_bytes()).hexdigest() == pin
    shift = ROOT.parent/"cl159_signed_gap/observations.npz"
    arm = body.Arm()
    nominal = [r for r in prior["rows"] if r["height"] == 0.]
    files = {Path(__file__), ROOT/"PROTOCOL.md", Path(model.__file__), Path(body.__file__),
             body.MODEL, shift, *sources}
    xyz = np.load(shift)["shift"]
    rows = [measure(arm, xyz, *x) for x in zip(data["games"], nominal, audit["rows"],
                                               records["rows"], strict=True)]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    with (ROOT/"results.json").open("x") as out:
        json.dump(dict(rows=rows, pins=pins, cpu=process_time()), out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
