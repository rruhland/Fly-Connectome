"""CL1844. Reissue pitch motion on the CL1840 optical records."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import bounce_effect as motor, cycle_feedback_score as quality, kernel_recall_film as films
from .kernel_recall_film import pair, action, base

ROOT = Path("artifacts/cl1844_bounce_effect")
PROTOCOL = ROOT/"PROTOCOL.md"
PROTOCOL_HASH = "3baca7457ff2ba47aa362c5029abba0bdb4569a9889f54af6c558abc40fc5f2f"


def inputs():
    assert sha256(PROTOCOL.read_bytes()).hexdigest() == PROTOCOL_HASH
    return [*films.inputs(), *pair.run.sources(), PROTOCOL, Path(__file__),
            *(Path(m.__file__) for m in (motor, quality, quality.motion_quality, quality.fit,
                                         quality.motor, films, pair.common, action.rates.player.fit))]


def controls(e):
    x = np.repeat(e["landing"][None], len(motor.ROLES), axis=0)
    assert not x[:, :, 2:].reshape(len(x), len(e["frames"]), 3, 11)[:, :, :, 4:].any()
    for j, frame in enumerate(e["frames"]):
        choice = frame["choice"]
        if choice["ratio"] != .55 and choice["ratio"] < .71:
            x[:, j, 11::11] = np.arange(len(x))[:, None]
            x[1:, j, 12::11] = choice["originalH"]
    return x


@contextmanager
def runtime():
    # Use two otherwise zero features of a temporary CL1608 copy for mode and h.
    old = pair.run.CPP.read_text()
    key = "+a[8]*h+a[9]*v[i]*h/8.+a[10]*u[i]*h/24.;"
    marker = "            if(policy==2"
    assert old.count(key) == old.count(marker) == 1
    cap = """
            if(a[9]>0){
                double b=clamp((model.body(0)+model.body(1)+model.body(2))/3.,0.,1.);
                double center=a[9]==1 ? .5-2*b : a[9]==2 ? -.5 : a[9]==3 ? 2*b-1.5 : -2.5;
                double phase=(a[10]-center)/1.15;
                delta=std::max(delta,-std::floor(8.5-7*std::exp(-.5*phase*phase)));
            }
"""
    with TemporaryDirectory() as directory:
        cpp = Path(directory)/"cap.cpp"
        cpp.write_text(old.replace(key, ";").replace(marker, cap+marker))
        with patch.object(pair.run, "CPP", cpp), pair.runtime() as ops:
            yield ops


def verify(e, u, q, role):
    """Check every changed and unchanged rate directly against the public formula."""
    start = e["r"]["start"]
    if start is None:
        return
    origin = e["origin"]
    prev = v = np.zeros(3)
    for k, frame in enumerate(e["frames"]):
        j = start+k
        x = e["landing"][k]
        b = q[j, 3:6]
        choice = frame["choice"]
        cap = motor.upward_cap(role, choice["originalH"], choice["ratio"], b)
        raw = (x[2::11]+x[3::11]*np.clip((b-.45)/.32, -1.5, 1.5)
               +x[4::11]*prev/24.+x[5::11]*v/8.+.32*v-.10*prev)
        desired = np.maximum(-cap, np.floor(raw+.5))
        def room(d):
            return np.minimum(d, np.floor((d+4.)/2.))
        speed = 4 if x[1] > .120-1/30 else 8
        lo = np.maximum(np.maximum(-speed, v-x[0]), -room(34+prev+np.minimum(0, origin)))
        hi = np.minimum(np.minimum(speed, v+x[0]), room(34-prev-np.maximum(0, origin)))
        v = np.clip(desired, lo, hi)
        prev = prev+v
        assert np.array_equal(origin+prev, u[j, 1:4]), (role, j)


def reissue(e, play):
    x = controls(e)
    parts = []
    for mode, values in (("carry", x), ("fixed", x[:2])):
        state = np.repeat(e["state"][None], len(values), axis=0)
        parts.append(play(e["p"][0], e, values, state, learning=mode, detail=True))
        if mode == "fixed":
            assert (state == e["state"]).all()
    u, q = [np.vstack(part) for part in zip(*parts, strict=True)]
    for j, role in enumerate(motor.ALL):
        verify(e, u[j], q[j], role.removesuffix("_frozen"))
    return u, q


def trial(e, r, u, q, h, powers, high):
    start, stop = e["r"]["start"], e["stop"]
    active = slice(start-1, stop) if start is not None else slice(-1, None)
    a, b = h[1:3]
    encounters = None
    if 0 < a[3] < b[3] < e["deadline"]:
        encounters = 1000*np.array([a[0], a[1], b[0], b[1], b[4]-a[4], b[3]-a[3]])
    return dict(n=powers[6], high=high[6], floor=powers.min(), strong=high.min(),
                phases=powers, high_phases=high, rises=quality.motor.heights(h, e["deadline"]),
                pitch=u[active, 1:4].astype(int), signature=motor.signature(u[active]),
                contacts=h[:, :5], encounters=encounters,
                motion=quality.movement(u, q[:, :3], start, stop, r))


def evaluate(e, r, play, sim):
    u, q = reissue(e, play)
    action.record(e, u, q[:, :, :3], sim, r)
    n, high = pair.common.grade(sim, e, u)
    h = sim(e["p"][0], u, e["setup"])
    assert high[6, 0] == base.check.count(r, 50)
    for j, t in enumerate(e["frames"]):
        k = e["r"]["start"]+j
        np.testing.assert_allclose(q[0, k, 3:6], t["rateReadout"]["body"], rtol=0., atol=1.e-9)
        np.testing.assert_array_equal(q[0, k, 6:9], t["encoder"])
    return {role: trial(e, r, u[j], q[j], h[j], n[:, j], high[:, j]) for j, role in enumerate(motor.ALL)}


def main():
    files, rows, panels = inputs(), [], {}
    with runtime() as (play, sim):
        for name, (count, width) in films.SIZE.items():
            cases, _ = films.records(name, files)
            batch = []
            assert len(cases) == count*width
            for i, params in enumerate(cases):
                r = action.read(name, i, files)
                e = films.build(name, i, r, params)
                trials = evaluate(e, r, play, sim)
                batch.append(dict(group=f"{name}-{i//width}", slot=i % width, panel=name,
                                  index=i, seed=r["seed"], level=r["level"], trials=trials))
            rows.extend(batch)
            panels[name] = motor.summarize(batch)
            print(name, pair.cpu(), flush=True)
    combined = motor.summarize(rows)
    comparison = {k: motor.contrast(rows, "response", k) for k in ("ordinary", "fixed", "reverse", "late")}
    route = motor.decision(panels, combined, comparison["ordinary"]["exact"])
    for k, a in combined.items():
        print(k, a["n"], a["floor"], a["strong"], a["displaced"], a["measured"]["rapid"])
    print(route, comparison["ordinary"], flush=True)
    base.write(ROOT/"results.json.gz", dict(rows=rows, panels=panels, combined=combined,
               contrasts=comparison, decision=route, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()
