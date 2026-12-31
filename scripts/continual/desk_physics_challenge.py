"""CL1978. Held responsive camera comparisons. Simulation and evaluation only."""
from dataclasses import replace
from functools import lru_cache
import math
import sys
from time import process_time

import numpy as np

from . import desk_physics_screen as screen, field_session_score as field, desk_landmarks
from .desk_physics_screen import study, audit, drops, ROOT
from .desk_physics import court

SEED, ROOMS, OFFERS = 197841, 8, 8
LAWS = ("constant", "speed", "disk", "both")


def law_at(law, coefficient):
    """CL1549 calibration at 2 m/s, center. One setting for an entire room."""
    if law not in LAWS or not 0. < coefficient < .90:
        raise ValueError("unknown law or coefficient")
    ratio = .027 if law in ("disk", "both") else 0.
    e = coefficient+(1.+coefficient)*ratio
    if law in ("constant", "disk"):
        return e, 0., ratio
    lo, hi = 0., 1./e
    for _ in range(48):
        mid = .5*(lo+hi)
        if math.log1p(-mid*e)+mid*e > math.log1p(mid)-mid:
            lo = mid
        else:
            hi = mid
    return e, .25*(lo+hi), ratio


@lru_cache(maxsize=1)
def panel():
    """Practice has no intermediate signed bodies, new flex pairs or these lenses."""
    rng = np.random.default_rng(SEED)
    source, responses = drops.models()
    all_params = []
    for room in range(ROOMS):
        # Fixed within each group of 8 drops. The impact law varies only between
        # matched counterfactuals. No held rows were used in optimization.
        inputs = drops.draw(rng, OFFERS, 60, "desk").params
        p = source[room % 4].copy()
        a = (.25, .42, .58, .75)[room % 4]
        mix = (1.-a)*responses[room % 4]+a*responses[(room+1) % 4]
        gain = p[31:58].reshape(3, 9)[:, 8]
        mix *= (gain/mix[0, :, 8])[None, :, None]
        if room >= 4:
            previous = np.concatenate((np.zeros_like(mix[..., :1]), mix[..., :-1]), axis=-1)
            mix[..., :-1] += .27*(previous[..., :-1]-mix[..., :-1])
        p = court.config(p, responses=mix)
        p[[128, 133]] *= rng.uniform(.88, 1.13, 2)
        p[[129, 134]] *= rng.uniform(.83, 1.18, 2)
        p[[130, 135]] *= rng.uniform(.8, 1.14, 2)
        p[106] = (-1., 1., 0., 0., 1., -1., 0., 0.)[room]
        p[108] = np.deg2rad((1., -1., 2., -2., -.7, .7, -1.8, 1.8)[room])
        p[109] = (.55, .58, .61, .64, .61, .64, .55, .58)[room]
        p[141] = rng.uniform(.14, .25)
        group = [court.stationary(p, row[115:118], row[118:121], row[138:141])
                 for row in inputs]
        all_params.extend(group)
    return np.array(all_params)


def params(index, variant, law):
    p = panel()[index].copy()
    e = p[109]
    if variant == "elastic":
        e += .12
    elif variant in ("base", "reach", "reach_loaded", "high"):
        p = study.modify(p[None], variant)[0]
    else:
        raise ValueError(variant)
    return court.config(p, law=law_at(law, e))


def cameras(index, variant, sensor):
    cam = field.cam
    room = index // OFFERS
    rng = np.random.default_rng(SEED+20+room)
    u = rng.uniform
    at = np.array([u(.475, .53), u(-.065, -.01), u(.142, .158)])
    if variant.startswith("reach"):
        at -= study.geometry()["reach"]["center"]
    rig = replace(cam.optics.Rig(), table_at=tuple(at),
                  table_aim=(-1., u(-.036, .036), u(-.104, -.068)),
                  table_f=u(542., 576.), wrist_aim=(u(-.028, .028), 1., u(.42, .52)),
                  wrist_f=u(232., 260.))
    slow = room >= 4
    side = replace(cam.SIDE, age_s=u(.046, .061) if slow else u(.035, .045),
                   period_s=u(.035, .041) if slow else u(.031, .034),
                   drop_probability=.025 if slow else .01, closing=cam.CLOSING if room%2 else 0.)
    wrist = replace(cam.WRIST, age_s=u(.034, .054), period_s=u(.032, .039),
                    drop_probability=.03)
    return cam.Cameras(100*SEED+index, rig=rig, mode=sensor, side=side, wrist=wrist)


def axes(trace):
    """Same windows, threshold and units as field_rates_score.motion, by joint."""
    rates = np.diff(trace, axis=0, prepend=np.zeros((1, 5)))*court.STEP*30.
    dv = np.diff(rates, n=2, axis=0)*900.
    v = np.sqrt((rates**2).mean(axis=0))
    j = np.sqrt((dv**2).mean(axis=0))
    flips = []
    for axis in rates.T:
        ix = np.flatnonzero(abs(axis)>.03)
        reversals = (axis[ix[1:]]*axis[ix[:-1]] < 0.) & (np.diff(ix)<=3)
        flips.append(reversals.sum()*30./len(rates))
    return np.stack([v, j, j/np.maximum(v, 1.e-12), flips]).round(7).tolist()


def measure(row, p, dense):
    """Reissue every receipt. Measure face and all axes through the 500 ms hold."""
    u = np.asarray(row["command"])
    world = court.Court(p)
    tape = np.concatenate([u, np.repeat(u[-1:], 15, axis=0)])[None]
    path = world.advance(tape)[0]
    q = path[:, court.Q]
    np.testing.assert_array_equal(q[:len(u)], dense[0, :, -1, court.Q])
    start = max(0, row["end"]-1)
    held = slice(start, start+16)
    row["coast_axis"] = abs(np.diff(q[held], axis=0)).sum(axis=0).round(7).tolist()
    row["coast_mm"] = float(np.linalg.norm(np.diff(path[held, court.FACE], axis=0), axis=1).sum()*1.e3)
    row["coast_deg"] = float(np.linalg.norm(q[held][-1]-q[held][0])*360./4096.)
    row["rest"] = float(np.linalg.norm(u[-1]))
    row["issued_axis"] = axes(u)
    row["measured_axis"] = axes(q[:len(u)])
    step = np.diff(u, axis=0, prepend=np.zeros((1, 5)))
    turn = np.diff(step, axis=0, prepend=np.zeros((1, 5)))
    assert np.max(abs(u)) <= 34 and np.max(abs(step)) <= 8
    assert np.all(abs(turn[row["start"]:row["end"]]) <= 4)
    positive = (step > 0.) & (np.cumsum(step < 0, axis=0) == 0)
    row["dip"] = positive.any(axis=0).tolist()
    row["late"] = bool(row["active"] and row["hits"] and row["start"]/30. >= row["hits"][0][3])
    # Exclude wall-clock noise from deterministic evidence.
    del row["decision_ms"]


def trial(index, variant, law, tag, sensor):
    p = params(index, variant, law)
    w, mode = screen.load(tag)
    player = field.session.Session(w[:screen.motor.rates.DIM], gate="strict")
    player.infer = screen.Feedback(w, mode).infer
    result, events, dense = field.run(p, player, cameras(index, variant, sensor), details=True)
    measure(result, p, dense)
    detections = [dict(gate=dict(read=obs.time, stamp=f.stamp, verified=proposal.enabled),
                       ball=f.ball, face=f.face)
                  for obs, proposal, receipt in events for f in obs.frames]
    result["landmarks"] = desk_landmarks.sim_landmarks(detections)
    result.update(index=index, room=index//OFFERS)
    return result


def report(rows):
    s = field.score(rows)
    s.update(landmarks=desk_landmarks.summary([r["landmarks"] for r in rows]),
             coast_max=max(r["coast"] for r in rows),
             late=sum(r["late"] for r in rows), dip=sum(any(r["dip"]) for r in rows),
             reached_three_rooms=sorted(set(r["room"] for r in rows if r["power"] >= 3)),
             first_drop=audit.summary([r for r in rows if r["index"]%OFFERS == 0]),
             rooms=[audit.summary([r for r in rows if r["room"] == k]) for k in range(ROOMS)])
    for k in ("coast_axis", "coast_mm", "rest", "measured_axis", "issued_axis"):
        s[k] = np.mean([r[k] for r in rows], axis=0).tolist()
    return s


def compare(left, right):
    assert [r["index"] for r in left] == [r["index"] for r in right]
    paired = study.pair(left, right)
    for metric in ("power", "strict"):
        shifts = []
        for room in range(ROOMS):
            group = [(a[metric], b[metric]) for a, b in zip(left, right) if a["room"] == room]
            shifts.append([sum(int(b>=j)-int(a>=j) for a, b in group) for j in (1, 2, 3, 4, 8)])
        values = np.array(shifts)
        paired[metric+"_room"] = shifts
        paired[metric+"_remove_best"] = (values.sum(axis=0)-values.max(axis=0)).tolist()
    return paired


def holds(sensor):
    """Stationary target through two seconds. Stop counting at the first false cue."""
    outcomes = []
    for room in range(ROOMS):
        index = room*OFFERS
        p = params(index, "base", "constant")
        camera = cameras(index, "base", sensor)
        player = field.session.Session(study.weights("desk"))
        initial = court.Court(p).start
        home = tuple(p[:5])
        data = initial
        for j in range(60):
            frames = camera.step(data)
            obs = field.stream.Observation(j/30., None, home, home, home, None,
                                           camera.blade, frames, False, False, True)
            req, _ = field.issue(player, obs)
            if req.enabled:
                break
            data = np.repeat(initial, 22, axis=0)
            data[:, court.TIME] = (j+np.arange(1, 23)/22)/30.
        outcomes.append(dict(room=room, reads=j+1, false=bool(req.enabled),
                             registered=camera.blade is not None))
    return outcomes


def run(law, sensor, tags, extra=False):
    t0 = process_time()
    if sensor == "mjpg":
        import cv2
        cv2.setNumThreads(1)
    if law not in LAWS or sensor not in ("mjpg", "proxy"):
        raise ValueError("invalid group")
    idx = range(0, OFFERS*ROOMS, OFFERS if sensor == "mjpg" else 1)
    rows, stats, matched = {}, {}, {}
    waits = holds(sensor) if extra else []
    conditions = ["base", "elastic"]
    if extra:
        conditions += ["reach", "reach_loaded", "high"]
    for variant in conditions:
        rows[variant], stats[variant], matched[variant] = {}, {}, {}
        for tag in (tags if variant in ("base", "elastic") else ["desk", "broad"]):
            results = [trial(i, variant, law, tag, sensor) for i in idx]
            rows[variant][tag] = results
            stats[variant][tag] = s = report(results)
            contrasts = {}
            for prior in rows[variant]:
                if prior != tag:
                    contrasts[prior] = compare(rows[variant][prior], results)
            if variant != "base":
                contrasts["same_base"] = compare(rows["base"][tag], results)
            matched[variant][tag] = contrasts
            print(sensor, law, variant, tag, s["armed"], s["runs"], s["strict"],
                  s["powers"], np.round(s["measured"], 2), round(process_time()-t0, 2), flush=True)
    study.store(f"{sensor}_{law}.json.gz", dict(law=law, sensor=sensor, rows=rows, paired=matched, waits=waits,
                                               summary=stats, cpu=process_time()-t0))


if __name__ == "__main__":
    for case in sys.argv[1:]:
        sensor, law = case.split("_")
        tags = ["desk", "broad", "mixed_normal", "elastic_normal"]
        if sensor == "proxy":
            tags = ["desk", "broad", "base_blind", "base_normal", "elastic_blind",
                    "elastic_mask", "elastic_reverse", "elastic_normal",
                    "mixed_blind", "mixed_mask", "mixed_reverse", "mixed_normal"]
            if law == "constant":
                tags.append("passive")
        run(law, sensor, tags, extra=(case == "proxy_constant"))
