"""CL1798. Independent pitch replay and headroom at visible cues and contacts."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/cl1798_cycle_reserve")
SOURCES = {1765: Path("artifacts/cl1765_drive_choice"), 1774: Path("artifacts/cl1774_landing_play"),
           1784: Path("artifacts/cl1784_travel_play"), 1786: Path("artifacts/cl1786_gap_cost"),
           1787: Path("artifacts/cl1787_intact_play")}
STEP = 360 / 4096


def panel(panel_id, inputs):
    """Use each prior player's own intact optical history. Check against source pins."""
    root = SOURCES[panel_id]
    paths = ([root / "results.json.gz"] if panel_id == 1787 else
             [root / f"check-{start}.json.gz" for start in range(0, 24, 4)])
    rosters = (1784, 1786, 1787) if panel_id == 1787 else (panel_id,)
    hashes = {}
    for source in rosters:
        manifest = SOURCES[source] / "files.sha256"
        inputs.add(manifest)
        for line in manifest.read_text().splitlines():
            digest, file = line.split(maxsplit=1)
            hashes[Path(file)] = digest

    def checked(path):
        inputs.add(path)
        data = path.read_bytes()
        if sha256(data).hexdigest() != hashes[path]:
            raise ValueError(f"Source has changed: {path}")
        return json.loads(gzip.decompress(data))

    rows = [row for path in paths for row in checked(path)["rows"]]
    assert len(rows) == 24
    for i, row in enumerate(rows):
        source = panel_id
        if panel_id == 1787:
            source = 1786 if i // 4 in (1, 3, 5) else 1784
        item, = checked(SOURCES[source] / f"prior-{i}.json.gz")
        assert row["seed"] == item["seed"] == (178401 if panel_id == 1787 else panel_id * 100 + 1) + i
        yield row["prior"], item


def measured(p, tape):
    """Replay the nine-tap step response and recurring shoulder-triggered disturbance."""
    gains = np.diff(p[31:58].reshape(3, 9), axis=1, prepend=0.)
    wave = p[58:106].reshape(12, 4)
    q = tape[:, 1:4] - p[111:114]
    result = []
    last = np.zeros(3)
    travel, onset, polarity = 0, -100., 0.
    for j in range(len(q)):
        delta = q[j, 0] - (q[j-1, 0] if j else 0.)
        if travel * delta <= 0:
            if abs(travel) >= 4 and (j+.21-onset)*1000/30 >= wave[-1, 0]:
                onset, polarity = j+.21, np.sign(travel) * p[106]
            travel = 0
        travel += delta
        now = sum(q[j-k] * gains[:, k] for k in range(min(j+1, 9)))
        out = STEP * (p[111:114]*p[39:58:9] + .04*now + .96*last)
        age = (j+1-onset)*1000/30
        if 0 < age < wave[-1, 0]:
            out += polarity * np.array([np.interp(age, wave[:, 0], w) for w in wave[:, 1:].T])
        if not j:
            result.append(STEP * p[111:114]*p[39:58:9])
        result.append(out)
        last = now
    return np.asarray(result[:-1])


def preceding(clock, contact):
    """An exchange coinciding with the collision is not evidence of its cause."""
    i = int(np.searchsorted(clock, contact-1.e-10))-1
    if i < 1:
        raise ValueError("No complete previous interval")
    return i


def powered(after, threshold=.045, speed=.05):
    for j, c in enumerate(after):
        if c["speed"] <= speed or c["rise"] < threshold:
            return j
    return len(after)


def audit(old, item):
    f = old["film"]
    p, tape = np.array(f["params"]), np.array(f["tape"])
    trace = item["trace"][16:]
    clock = np.array([t["obs"]["now"] for t in trace])
    np.testing.assert_allclose(clock, (p[107]+np.arange(len(tape)))/30, rtol=0, atol=1.e-10)
    np.testing.assert_allclose(tape*STEP, [t["issued"] for t in trace], rtol=0, atol=1.e-10)
    q = measured(p, tape)
    err = np.max(abs(q - np.array([t["measured"][1:4] for t in trace])))
    assert err < 1.e-8 and p[109] == item["level"]
    u = tape[:, 1:4]
    origin = p[111:114]
    lo = np.maximum(-34, origin-34)
    assert abs(tape).max() <= 34 and abs(u-origin).max() <= 34
    assert abs(np.diff(tape, axis=0)).max() <= 8
    for j, t in enumerate(trace):
        if "rateReadout" in t:
            assert abs(u[j]-2*u[j-1]+u[j-2]).max() <= t["rateReadout"]["limit"]
    cs = item["contacts"]
    np.testing.assert_allclose(f["expected"], [[c[k] for k in ("speed", "rise", "radius", "time", "z")]
                                               for c in cs], rtol=0, atol=1.e-8)
    expiry = next((t["obs"]["now"] for t in trace if t["stopped"]), None)
    live = [c for c in cs[1:] if expiry is None or c["time"] < expiry]
    assert powered(live) == old["hits"] and powered(live, .05) == old["high"]

    def read(j):
        t = trace[j]
        room = (u[j]-lo).astype(int)
        return dict(t=clock[j], issued=u[j], measured=q[j], encoder=t.get("encoder"),
                    du=u[j]-u[j-1], dq=q[j]-q[j-1], room=room,
                    tight=bool(np.all(room[:2] <= 1)), h=t.get("rateReadout", {}).get("h"),
                    forecast=(t["effect"] or {}).get("n"))

    contacts = [dict(physical=j, **c, state=read(preceding(clock, c["time"])))
                for j, c in enumerate(live, 2)]
    cues = {}
    for j, t in enumerate(trace):
        e = t["effect"]
        if j and t["started"] and not t["stopped"] and e and e["request"] and e["n"] not in cues:
            cues[e["n"]] = read(j)
    return dict(seed=item["seed"], level=p[109], expiry=expiry, end=item["end"],
                origin=origin, lower=lo, measured_error=err, powers=powered(live),
                heights=powered(live, speed=-np.inf), contacts=contacts, cues=cues)


def summary(rows):
    result = dict(n=len(rows), hits=sum(t["powers"] for t in rows),
                  heights=sum(t["heights"] for t in rows), depth=[])
    for n in (1, 2, 3, 4):
        cases = [r for r in rows if r["powers"] >= n]
        states = [r["contacts"][n-1]["state"] for r in cases]
        cues = [r["cues"][n] for r in cases if n in r["cues"]]
        result["depth"].append(dict(n=len(cases), tight=sum(t["tight"] for t in states),
                                    cues=len(cues), cue_tight=sum(t["tight"] for t in cues),
                                    next_contact=sum(len(r["contacts"]) > n for r in cases),
                                    room=np.median([t["room"] for t in states], axis=0) if cases else None))
    return result
