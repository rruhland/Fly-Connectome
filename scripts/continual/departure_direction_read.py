"""CL1719. Convert public measurements to a causal stream. No grades needed."""
from dataclasses import replace
from statistics import median

from .departure_direction import Mark, decisions, TILT
from .desk_impulse import TANGENT, position
from .desk_rise import mark, cues

MODES = ("native", "left", "right", "relative", "encoder")


def pack(t, q, height=None):
    y = sum(a*b for a, b in zip(TANGENT, q, strict=True))
    z = height if height is not None else sum(a*b for a, b in zip(
        (-4.935510, -5.402941, -4.153562), q, strict=True))
    return t, y, z


def sim(row):
    """Keep exact active packet slots when isolating a moving coordinate system."""
    history = {k: [] for k in MODES}
    reference, lock, pitch = [], None, []
    stream = iter(enumerate(row["detections"]))
    for tick in row["trace"]:
        t = tick["obs"]["now"]
        pitch.append(pack(t + 1., tick["encoder"]))
        for p in tick["obs"]["samples"]:
            i, d = next(stream)
            f, b, w = d["face"], d["ball"], d["wrist"]
            if lock is None:
                if f and b and w and w["ball"] and t - w["stamp"] <= .068 and abs(b[0]-f[0]) < .75*f[2]:
                    reference.append((*f[:2], b[2]))
                    if len(reference) == 5:
                        lock = tuple(map(median, zip(*reference)))
                else:
                    reference.clear()
            if not tick["choice"] or not p:
                continue
            stamp = p["t"] - .5
            assert abs(stamp-d["gate"]["stamp"]) < 1.e-8
            y, z = p["y"]*1000., p["z"]*1000.
            a = Mark(i, stamp, t, y, z, p["vz"] > 0)
            history["native"].append(a)
            history["left"].append(replace(a, y=y-TILT*z))
            history["right"].append(replace(a, y=y+TILT*z))
            if f and b:
                u, v, radius = lock
                assert abs((b[0]-u)*20./radius-y) < 1.e-6
                assert abs((v-b[1])*20./radius-z) < 1.e-6
                ry = (b[0]-f[0])*20./radius
                rz = (f[1]-b[1])*20./radius
                dy, dz = position(pitch, stamp + 1. - .040, t + 1.)
                history["relative"].append(replace(a, y=ry, z=rz))
                history["encoder"].append(replace(a, y=ry+dy, z=rz+dz))
    assert next(stream, None) is None
    return history


def desk(rows, readings):
    frames = [mark(i, r) for i, r in enumerate(rows)]
    first = next(cues(frames))[-1]
    pitch = [pack(float(r["read_ms"]), [float(r["enc_"+a+"_deg"]) for a in
                  ("shoulder", "elbow", "wrist")], float(r["lift_mm"])) for r in readings]
    options = [(age, sign) for age in (10, 40, 70) for sign in (1, -1)]
    streams = {"relative": [], **{f"{sign}@{age}": [] for age, sign in options}}
    previous = None
    for f, row in zip(frames, rows, strict=True):
        if f.slot < first.slot or not f.kept:
            continue
        p = Mark(f.slot, f.stamp/1000, f.read/1000, float(row["dx_r"])*20, f.gap*20,
                 previous is None or f.gap > previous.gap)
        streams["relative"].append(p)
        for age, sign in options:
            dy, dz = position(pitch, f.stamp - age, f.read)
            streams[f"{sign}@{age}"].append(replace(p, y=p.y+sign*dy, z=p.z+dz))
        previous = f
        if len(streams["relative"]) == 5:
            break
    return streams


def replay(streams):
    result = {}
    for key, marks in streams.items():
        calls = dict(decisions(marks))
        for k, call in calls.items():
            prefix = [m for m in marks if m.slot <= call["slot"]]
            assert dict(decisions(prefix))[k] == call
        result[key] = calls
    return result
