"""CL1500. Retrospective measurement of CL1497 first strokes, with no physics runs."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import resource
import sys

import numpy as np

ROOT = Path("artifacts/cl1500_impact_gap")
SOURCE = ROOT.parent/"cl1497_optical_action"
NET = .76+.1525+.020
G = 9.81


def clearance(p, velocity):
    """Ball center clearance relative to the net and one radius, ignoring air."""
    _, y, z = p
    _, vy, vz = velocity
    if not (y < 0 and vy > 0):
        raise ValueError("Not directed at the net")
    t = -y/vy
    v2 = vy*vy+vz*vz
    return dict(gravity=z+t*vz-.5*G*t*t-NET,
                optimized=z+v2/(2*G)-G*y*y/(2*v2)-NET)


def tangent(v, w, n):
    delta = np.asarray(w)-.9*np.asarray(v)
    return delta-n*np.dot(delta, n)


def normal(pose, t):
    h = int(t)
    n = pose[h, 3:]+(t-h)*(pose[h, 3:]-pose[h-1, 3:])
    return np.sign(n[1])*n/np.linalg.norm(n)


def public(obs, clock, arm, shift, gain):
    """Recompute public optical evidence and the earlier movement. Ignore all outcomes."""
    pose = arm.pose(np.array([r[2] for r in obs]))
    pose[:, :3] += shift
    optics = [r[1] for r in obs]
    estimate = next(gain.detect(optics, pose, 0.))
    t = float(estimate["t"])
    n = estimate["n"]
    np.testing.assert_allclose(normal(pose, t), n, rtol=0, atol=1e-12)
    packets = [(j, np.asarray(x[3:])) for j, x in enumerate(optics) if x is not None]
    # Match CL882's launch packet, retaining its ball velocity vector.
    before = [(i, v) for i, v in packets if -.006 <= (t-i)/60 <= .050 and
              abs(gain.flight(v, (t-i)/60)@n-estimate["incoming"]) < 1e-8]
    assert len(before) == 1
    i, v = before[0]
    after = [(j, w) for j, w in packets if t+.75 < j < t+11 and w@n > .5][:5]
    assert len(after) >= 2 and after[-1][0] == estimate["read"]
    estimates = {}
    for adj in (-1, -.25, 0, .25, 1):
        at = t+adj
        face = normal(pose, at)
        incoming = gain.flight(v, (at-i)/60)
        outgoing = np.array([gain.flight(w, .010-(j-at)/60) for j, w in after])
        if not adj:
            assert abs(np.median(outgoing@n)-estimate["outgoing"]) < 1e-8
        estimates[str(adj)] = tangent(incoming, np.median(outgoing, axis=0), face).tolist()
    start = int(t)-4
    center = np.diff(pose[start:start+8, :3], axis=0)@n*60
    assert len(center) == 7
    peak = int(np.argmax(center))-3
    speed = estimate["speed"]
    ratio = (estimate["outgoing"]-estimate["incoming"])/(speed-estimate["incoming"])
    return dict(t=t, relative=t-clock, normal=n.tolist(), drive=speed, ratio=ratio,
                approach=i, outgoing=[j for j, _ in after], tangent=estimates,
                center=center.tolist(), peak=peak, peak_start=int(t)+peak-1-t, peak_end=int(t)+peak-t)


def grade(point, tick, measurement):
    """Grading data only. The public normal remains fixed for the velocity check."""
    events = point["events"]
    c = next(j for j, e in enumerate(events) if e["kind"] == "contact" and e["side"] == 1)
    impact, release, next_event = events[c:c+3]
    assert release["kind"] == "separation"
    delta = tangent(impact["incoming"], release["velocity"], np.array(measurement["normal"]))
    location, v = release["ball"], release["velocity"]
    at = impact["time"]*60-tick
    return dict(time=at, time_error=measurement["t"]-at, separation_time=release["time"]*60-tick,
                location=location, velocity=v, incoming=impact["incoming"], residual=delta.tolist(),
                next_event=next_event["kind"], position=next_event["ball"], **clearance(location, v))


def stats(rows):
    u = [r["public"] for r in rows]
    g = [r["grader"] for r in rows]
    def med(x):
        return np.median(x, axis=0).tolist()
    return dict(n=len(rows), wins=sum(r["won"] for r in rows),
                arrival=med([x["relative"] for x in u]), drive=med([x["drive"] for x in u]),
                ratio=med([x["ratio"] for x in u]), center=med([x["center"] for x in u]),
                peak_later=sum(x["peak"] > 0 for x in u),
                peak_after=sum(x["peak_start"] >= 0 for x in u),
                peak_mid_after=sum(x["peak_start"]+.5 > 0 for x in u),
                vertical=med([x["tangent"]["0"][2] for x in u]),
                below=sum(x["tangent"]["0"][2] < 0 for x in u),
                quarter=sum(max(x["tangent"][k][2] for k in ("-0.25", "0", "0.25")) < 0 for x in u),
                stable=sum(max(v[2] for v in x["tangent"].values()) < 0 for x in u),
                agreement=sum(x["tangent"]["0"][2]*y["residual"][2] > 0 for x, y in zip(u, g, strict=True)),
                graded=med([y["residual"][2] for y in g]),
                release_y=med([y["location"][1] for y in g]),
                forward=med([y["velocity"][1] for y in g]),
                lift=med([y["velocity"][2] for y in g]),
                short=sum(y["optimized"] < 0 for y in g),
                timing_error=med([abs(y["time_error"]) for y in g]),
                timing_worst=max(abs(y["time_error"]) for y in g))


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import contact_gain as gain, impact_readout as readout
    files = {Path(__file__), ROOT/"PROTOCOL.md", Path(body.__file__), body.MODEL,
             Path(gain.__file__), Path(readout.__file__), readout.gap.DATA, SOURCE/"results.json"}
    archive = json.loads((SOURCE/"results.json").read_bytes())
    arm = body.Arm()
    with np.load(readout.gap.DATA) as bank:
        shift = bank["shift"]
    data = {}
    paired = []
    for role, slot in (("original", 1), ("alternative", 2)):
        path = SOURCE/role/f"live-{slot}.json.gz"
        files.add(path)
        games = json.loads(gzip.decompress(path.read_bytes()))["games"]
        logged = [r for r in archive["histories"][role]["rows"] if r["stroke"] == 0]
        data[role] = []
        for k, (game, expected) in enumerate(zip(games, logged, strict=True)):
            point, request = game["points"][0], game["requests"][0]
            tick = request["tick"]
            if role == "original":
                paired.append((point["card"], tick, point["obs"][:tick+1]))
            else:
                assert (point["card"], tick, point["obs"][:tick+1]) == paired[k]
            m = public(point["obs"][tick:tick+60], request["clock"], arm, shift, gain)
            assert abs(m["ratio"]-expected["ratio"]) < 1e-10
            assert expected["game"] == k and expected["earned"] == bool(game["returns"])
            data[role].append(dict(launch=point["card"]["id"], medium=bool(expected["group"]),
                      won=expected["earned"], clock=request["clock"], public=m, grader=grade(point, tick, m)))
    summary = {k:{label:stats([r for r in rows if r["medium"] == which])
                  for label, which in (("stock", False), ("medium", True))} for k, rows in data.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    cpu = sum(r.ru_utime+r.ru_stime for r in map(resource.getrusage,
              (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
    out = dict(rows=data, summary=summary, pins=pins, cpu=cpu)
    (ROOT/"results.json").write_text(json.dumps(out, allow_nan=False)+"\n")
    print(summary, cpu)


if __name__ == "__main__":
    main()
