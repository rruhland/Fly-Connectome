"""CL1720. Local contact diagnostics only, with no control or sensor access."""
import gzip
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch

import numpy as np

from . import repeat_cause as prior


ROOT = Path("artifacts/cl1720_contact_closure")
FIELDS = ("incoming", "spin", "normal", "surface", "tangent", "outgoing", "exit_spin")
MODES = ("original", "normal", "surface")
BALL_RADIUS = .020


def transverse_spin(normal, departure, surface):
    """Angular velocity orthogonal to the normal when exit tangential slip is zero."""
    return np.cross(normal, departure - surface) / BALL_RADIUS


def velocity(incoming, spin, n, surface, lift, e, mu):
    """Independent local impulse calculation, in SI. Return outgoing and cap use."""
    normal = (1 + e) * (lift - n @ incoming)
    if normal <= 0:
        raise ValueError("Non-closing impact")
    relative = incoming + np.cross(spin, -BALL_RADIUS * n) - surface
    tangent = -.4 * (relative - n * (relative @ n))
    fraction = float(np.linalg.norm(tangent) / (mu * normal))
    return incoming + normal * n + tangent / max(1., fraction), fraction


def scalar(a, b, e):
    """First order around a level face. No explicit spin or friction input."""
    rise = a["outgoing"][2] - a["surface"][2]
    closing = b["lift"] - b["incoming"][2]
    delta_surface = b["surface"][1] - a["surface"][1]
    return (b["incoming"][1] + (.6 + e) * closing * b["normal"][1]
            - .4 * rise * a["normal"][1] + .4 * delta_surface)


def estimate(a, b, e, mu):
    n, incoming = b["normal"], b["incoming"]
    # The real pre-impact spins and the friction cap enter diagnostic checks only.
    cap = []
    for c in (a, b):
        actual, ratio = velocity(c["incoming"], c["spin"], c["normal"], c["surface"], c["lift"], e, mu)
        np.testing.assert_allclose(actual, c["outgoing"], rtol=0, atol=1e-12)
        cap.append(ratio)
    transverse = transverse_spin(a["normal"], a["outgoing"], a["surface"])
    def model(w):
        return velocity(incoming, w, n, b["surface"], b["lift"], e, mu)[0][1]
    predictions = dict(carry=incoming[1],
                       normal=incoming[1] + (1 + e) * (b["lift"] - n @ incoming) * n[1],
                       no_spin=model(np.zeros(3)), transverse=model(transverse),
                       scalar=scalar(a, b, e), generic=scalar(a, b, .79),
                       fixed_angle=scalar(a, dict(b, normal=a["normal"]), e),
                       no_sweep=scalar(a, dict(b, surface=a["surface"]), e),
                       level_first=scalar(dict(a, normal=np.array([0., 0., 1.])), b, e))
    vy = b["outgoing"][1]
    change = float(predictions["scalar"])
    # Positive rotation increases the y component of the normal.
    correction = -change / ((.6 + e) * (b["lift"] - incoming[2]))
    return dict(vy=vy, cap=cap, predictions=predictions, tilt_rad=correction,
                tangent_m_s=-change / .4, surface_change=b["surface"][1] - a["surface"][1],
                pitch_change=n[1] - a["normal"][1])


def instrument(source):
    """Reserve an extra input row for the instantaneous intervention.

    The 64-record buffer holds 16 collisions and two detailed contact receipts.
    The effective normal affects the collision impulse only, not interception.
    """
    react = """
    V face_normal=n;
    if(count==1){
        const double* extra=u+5*(len-1);
        const double cs=cos(extra[0]), sn=sin(extra[0]);
        auto rotate=[&](V a) -> V {
            return {a[0], cs*a[1]+sn*a[2], cs*a[2]-sn*a[1]};
        };
        n=rotate(n);
        surface=rotate(surface)+rotate(Y)*extra[1];
        approach=dot(v,n)-lift;
        if(approach>=0) return count;
    }
    v=v-n*((1+s.elastic)*approach);
    V arm=n*(-.020);"""
    record = """
    if(limit==64 && count<2){
        double *dest=hits+16*5+count*21;
        for(auto v3 : {vin,win,n,surface,impulse,v,spin})
            for(double d : v3) *dest++=d;
    }
    n=face_normal;
    auto hit=hits+5*count++;"""
    for old, new in (
        ("j<len;j++", "j<len-1;j++"),
        ("if(count>=limit)", "if(count>=16 || limit!=64)"),
        ("v=v-n*((1+s.elastic)*approach);", "V vin=v,win=spin;"),
        ("V arm=n*(-.020);", react),
        ("auto hit=hits+5*count++;", record),
    ):
        if source.count(old) != 1:
            raise ValueError(f"Simulator source mismatch at {old}")
        source = source.replace(old, new)
    return source


def simulate(replay, p, u, tilt=0., tangent=0.):
    packed = np.vstack((u, [tilt, tangent, 0., 0., 0.]))
    rec = replay(p, packed[None], limit=64)[0]
    h = rec[:16]
    fields = rec[16:].reshape(-1)[:42].reshape(2, 7, 3)
    states = [dict(zip(FIELDS, item, strict=True), lift=h[j, 0])
              for j, item in enumerate(fields) if h[j, 3] > 0]
    return h, states


def episode(replay, shift, r, film, actor, arm, cue):
    j = prior.PLAYERS.index(actor)
    p = np.array(film["params"])
    assert p[109] == r["level"] and r["seed"] == film["seed"]
    p[31:58] = r["response"]
    deadline = (p[107] + film["stop"]) / 30
    u = np.array(film["tape"])
    u[:, 1:4] = r["pitch"][j]
    h, states = simulate(replay, p, u)
    if arm < 0 and j == 0:
        ref = np.array(film["expected"]).reshape(-1, 5)
        np.testing.assert_allclose(h[h[:, 3] > 0], ref, atol=1e-7, rtol=0)
    native = estimate(*states, p[109], p[141]) if len(states) == 2 else None
    challenge = p.copy()
    challenge[141] = .02
    _, alt = simulate(replay, challenge, u)
    low = estimate(*alt, p[109], .02) if len(alt) == 2 else None
    if cue:
        np.testing.assert_allclose(cue["vy"], native["vy"], atol=1e-12, rtol=0)
    angles = [0., native["tilt_rad"] if native else 0., 0.]
    speeds = [0., 0., native["tangent_m_s"] if native else 0.]
    modes = {}
    for name, angle, speed in zip(MODES, angles, speeds, strict=True):
        nominal, contacts = simulate(replay, p, u, angle, speed)
        np.testing.assert_array_equal(nominal[0], h[0])
        np.testing.assert_array_equal(nominal[1, [0, 2, 3, 4]], h[1, [0, 2, 3, 4]])
        results = [int(prior.counts(nominal, deadline))]
        for tick in (-6, 6):
            stress, _ = simulate(replay, shift(p, tick), u, angle, speed)
            results.append(int(prior.counts(stress, deadline)))
        record = dict(hits=results[0], floor=min(results), high=int(prior.counts(nominal, deadline, 50)),
                      rise=float(nominal[1, 1]), vy=None)
        if native:
            record["vy"] = float(contacts[1]["outgoing"][1])
        if name == "original":
            assert all(r[k][j] == record[k] for k in ("hits", "floor", "high"))
        modes[name] = record
    return dict(actor=actor, seed=r["seed"], group=r["group"], arm=arm, level=r["level"],
                mu=p[141], recovered=bool(cue and cue["pair_gain"]), modes=modes,
                native=native, low=low, contacts=[{k: np.asarray(v).tolist() for k, v in a.items()} for a in states])


def summarize(rows):
    modes = {}
    for name in MODES:
        values = [r["modes"][name] for r in rows]
        n = np.array([d["hits"] for d in values])
        d = n - [r["modes"]["original"]["hits"] for r in rows]
        modes[name] = dict(total=int(n.sum()), gains=int(d.clip(min=0).sum()), losses=int(-d.clip(max=0).sum()),
                           by_group=[int(sum(v for r, v in zip(rows, d, strict=True) if r["group"] == g))
                                     for g in range(4)],
                           reached=[int((n >= k).sum()) for k in (1, 2, 3, 4, 8)],
                           high=sum(d["high"] for d in values), floor=sum(d["floor"] for d in values),
                           abs_y_mm_s=float(1000 * np.mean([abs(v["vy"]) for v in values if v["vy"] is not None])))
    errors = {}
    for regime in ("native", "low"):
        n = [r[regime] for r in rows if r[regime]]
        e = {k: np.array([abs(z["predictions"][k] - z["vy"]) for z in n]) * 1000 for k in n[0]["predictions"]}
        factors = np.array([z["cap"] for z in n])
        errors[regime] = dict(n=len(n), capped=(factors > 1).sum(axis=0).tolist(), peak=factors.max(axis=0).tolist(),
                              mae={k: float(y.mean()) for k, y in e.items()}, worst={k: float(y.max()) for k, y in e.items()})
    return dict(modes=modes, errors=errors)


def main():
    from . import drop_timing as timing, sliding_impact as fork
    cue_path = prior.ROOT / "cue.json"
    cues = json.loads(cue_path.read_bytes())
    assert prior.pins(map(Path, cues["pins"])) == cues["pins"]
    cues = {(z["seed"], z["actor"], z["arm"]): z for z in cues["rows"]}
    files = [Path(__file__), ROOT / "PROTOCOL.md", prior.FILMS, prior.TAPES, cue_path, Path(prior.__file__),
             Path(timing.__file__), Path(fork.__file__), fork.CONTACT, fork.sim.CPP]
    films = {z["seed"]: z for z in prior.read(prior.FILMS)["rows"]}
    tapes = prior.read(prior.TAPES)
    rows, summary = {}, {}
    source = instrument(fork.source())
    with patch.object(fork, "source", return_value=source), fork.runtime() as replay:
        for panel, batch in tapes["data"].items():
            rows[panel], summary[panel] = {}, {}
            for actor in ("prior", "signed"):
                data = []
                for i, t in enumerate(batch):
                    if t["level"] < .7:
                        continue
                    arm = (i // 6) % 4 if panel == "switch" else -1
                    cue = cues.get((t["seed"], actor, arm))
                    if panel == "switch":
                        assert bool(cue) == bool(t["hits"][prior.PLAYERS.index(actor)])
                    data.append(episode(replay, timing.desynchronize, t, films[t["seed"]], actor, arm, cue))
                rows[panel][actor] = data
                summary[panel][actor] = summarize(data)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = process_time() + child.ru_utime + child.ru_stime
    report = dict(rows=rows, summary=summary, cpu=cpu, pins=prior.pins(files))
    with (ROOT / "results.json.gz").open("xb") as out:
        out.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(cpu)


if __name__ == "__main__":
    main()
