"""CL2029 evaluator. Simulated drops over a still blade, no motor or device."""
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from math import log1p
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import field_cameras as lens, field_court as court, field_drops, rebound_pair as reader

ROOT = Path("artifacts/cl2029_rebound_pair")
DESK = Path("artifacts/cl2027_cycle_margin/desk.json.gz")
RIGS = (lens.optics.Rig(),
        lens.optics.Rig(table_at=(.543, .014, .201), table_aim=(-1., .06, -.162),
                        table_f=510., wrist_at=(.011, -.173, .047),
                        wrist_aim=(.05, 1., .41), wrist_f=264.))
LEVELS = (.54, .62, .70, .78)
G = 9.81
TARGET = G*8/60


def pack(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def ceilings():
    table = json.loads(gzip.decompress(DESK.read_bytes()))
    return {f"{r['tool']}-{r['body']}": r["results"][2]["point"]
            for r in table["rows"] if r["body"] in ("pool", "signed")}


def bisect(low, high, positive):
    for _ in range(50):
        value = (low + high)/2
        if positive(value):
            high = value
        else:
            low = value
    return value


def residual(b, e):
    return log1p(-b*e) + b*e - (log1p(b) - b)


def law(level, damped):
    # CL1549 centered calibration at closing speed 2 m/s.
    if not damped:
        return level, 0., 0.
    material = level+(1+level)*.027
    damping = bisect(0., 1/material, lambda b: residual(b, material) < 0.)/2
    return material, damping, .027


def demand(settings, offset=0., coupling=1.):
    material, damping, recoil = settings
    q = recoil*(1+4*(offset/.076)**2)

    def high(d):
        u = TARGET+coupling*d
        e = material
        if damping:
            b = u*damping
            e = bisect(0., min(1., 1/b), lambda e: residual(b, e) < 0.)
        return u*(1+e)/(1+q) > 2*TARGET

    return bisect(0., TARGET, high)


def scene(seed, group, stress):
    r = np.random.default_rng([seed, group])
    x = r.uniform
    base = field_drops.models()[0][group % 4].copy()
    base[106] = 0.  # no stopping disturbance for an unmoving arm
    pos = [*x(-.007, .007, 2), x(.197, .237)]
    vel = [*x(-.012, .012, 2), x(-.025, .025)]
    spin, tilt = x(-1., 1., 3), x(-.12, .12)
    side = replace(lens.SIDE, period_s=x(.031, .035), age_s=x(.035, .048))
    wrist = replace(lens.WRIST, period_s=x(.031, .035), age_s=x(.035, .048))
    if stress:
        pos[:2], vel[:2] = x(-.014, .014, 2), x(-.058, .058, 2)
        tilt, spin = x(-2.7, 2.7), x(-1., 1., 3)*[9., 3., 3.]
        side = replace(side, noise_px=1.4, jitter_s=.003, age_s=.056, drop_probability=.08)
        wrist = replace(wrist, noise_px=1.4, jitter_s=.003, age_s=.032, drop_probability=.08)
    return (court.stationary(base, pos, vel, spin, tilt=np.deg2rad(tilt)),
            dict(seed=int(r.integers(1, 1000000)), rig=RIGS[group % 2], side=side, wrist=wrist))


def release(params):
    world = court.Court(params)
    dense = world.advance(np.zeros((1, 34, 5)), dense=True)[0]
    hits = court.contacts(dense)
    return np.vstack([world.start[0], dense.reshape(-1, 26)]), hits


def recording(samples, cfg, mode):
    """Use CL1954 exposures and DeskFrames.take's latest processed wrist pairing."""
    rig = replace(cfg["rig"], blade_gain=1.)
    streams = []
    for k, view in enumerate(("side", "wrist")):
        camera = lens._Stream(cfg[view], bool(k), rig, mode, 6*cfg["seed"]+3*k)
        camera.next -= .4
        streams.append(list(camera.read_until(samples[-1, 0], samples, 0.)))
    side, wrist = streams
    blades = [f for _, end, f, _ in side if end <= 0 and f is not None]
    if len(blades) < 3:
        return
    blade = np.median(blades, axis=0).tolist()
    rows = []
    for t, end, face, ball in side:
        # Separate registration from the supported hold. Only the latter is saved.
        if t < -.20:
            continue
        now = int(np.ceil(30*end))/30
        pair = next((r for r in reversed(wrist) if r[0] <= min(t+.050, now)
                     and r[1] <= now), None)
        clock = mark = None
        if pair is not None and t-pair[0] < .065 and pair[3] is not None:
            clock, mark = pair[:2], pair[3]
        rows.append(dict(stamp=t, sampled=now, marks=[face[:2] if face else None, ball, mark],
                         wrist=clock))
    # Values here emulate the public numeric projection. No lock, capture selection or
    # authorization is inferred from simulated trajectories.
    return json.loads(pack(dict(profile="wait1", reason="synthetic", blade=blade,
                                locks=[], rows=rows)))


def oracle(hits):
    if len(hits) < 2:
        return {}
    u, e = hits[:2, 5:].T
    x, d = u*(1+e)/2, u*(1-e)/2
    out = dict(opening=TARGET*(1-e[0])/(1+e[0]), x=x.tolist(), d=d.tolist())
    if x[0] >= TARGET >= x[1]:
        out["pair"] = d[1]+(d[0]-d[1])*(TARGET-x[1])/(x[0]-x[1])
        # If w(u) is monotone, u2 <= u <= u1 and w2 <= w <= w1.
        out["bounds"] = [max(0., u[1]-TARGET, TARGET-u[0]*e[0]),
                         min(u[0]-TARGET, TARGET-u[1]*e[1])]
    return out


def visible_fall(record):
    # Pinned waiting.visible_fall diagnostic on no-lock rows, before other filters.
    previous = None
    for row in record["rows"]:
        blade, mark, _ = row["marks"]
        if blade is None or mark is None:
            continue
        t = row["stamp"]
        x, y, r = mark
        if previous is not None:
            when, u, v, a = previous
            if (0 < t-when < .16 and .55*a < r < 1.6*a and abs(x-u) < 2*a
                    and y-v > .75*a and abs(x-blade[0]) < 5*r and y < blade[1]+r):
                return True
        previous = t, x, y, r
    return False


def evaluate(record, cfg, hits):
    if record is None:
        return dict(status="missing registration")
    value = reader.assess(record)
    side = reader.assess(record, require_wrist=False)
    value["side_status"] = side["status"]
    value["visible_fall"] = visible_fall(record)
    if "turn_ms" in value:
        start = record["rows"][0]["stamp"]
        value["time_match"] = len(hits) >= 2 and all(
            abs(t/1000+start-cfg["side"].age_s-h[3]) < .035
            for h, t in zip(hits, value["turn_ms"]))
    return value


def distort(record, mode):
    copy = json.loads(pack(record))
    for i, row in enumerate(copy["rows"]):
        face, _, other = row["marks"]
        if mode == "static_wrist" and other:
            row["marks"][2] = [240., 315., 25.]
        if mode == "blade_drift" and face:
            face[1] += .20*copy["blade"][2]*min(1., i/10.)
    return copy


def simulate(seed, groups, images):
    from collections import Counter
    rows = []
    fixture = None
    control = {}
    for group in range(groups):
        for stress in (False, True):
            base, cfg = scene(seed, group, stress)
            for level in LEVELS:
                for damped in (False, True):
                    settings = law(level, damped)
                    samples, hits = release(court.config(base, law=settings))
                    data = dict(group=group, stress=stress, level=level, damped=damped,
                                hits=hits[:3].tolist(), exact=oracle(hits),
                                target=demand(settings), radial=demand(settings, offset=.035),
                                coupling=demand(settings, coupling=.85))
                    nominal = recording(samples, cfg, "proxy")
                    data["proxy"] = evaluate(nominal, cfg, hits)
                    if not stress:
                        for name in ("static_wrist", "blade_drift"):
                            if nominal is not None:
                                result = reader.assess(distort(nominal, name))
                                control.setdefault(name, Counter())[result["status"]] += 1
                        if group < images:
                            rendered = recording(samples, cfg, "mjpg")
                            data["mjpg"] = evaluate(rendered, cfg, hits)
                            if (fixture is None and level == .62 and damped
                                    and "required_mm_s" in data["mjpg"]):
                                fixture = rendered
                    rows.append(data)
            if not stress:
                static = np.tile(samples[0], (len(samples), 1))
                static[:, 0] = samples[:, 0]
                miss = base.copy()
                miss[116] = .11
                free, impacts = release(miss)
                assert not len(impacts)
                for name, series in (("held", static), ("miss", free)):
                    value = recording(series, cfg, "proxy")
                    status = reader.assess(value)["status"] if value else "missing registration"
                    control.setdefault(name, Counter())[status] += 1
        print("Simulated group", group, flush=True)
    return dict(rows=rows, controls=control, example=fixture)


def main():
    import argparse
    import cv2
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    t0 = process_time()
    seed, groups, images = (202901, 8, 0) if args.pilot else (202902, 24, 6)
    run = simulate(seed, groups, images)
    fixture = run.pop("example")
    run.update(seed=seed, ceilings=ceilings(), reader=sha256(Path(reader.__file__).read_bytes()).hexdigest())
    seconds = round(process_time()-t0, 3)
    print("CPU s", seconds)
    name = "pilot" if args.pilot else "results"
    files = {name+".json.gz": gzip.compress(pack(run), mtime=0)}
    if not args.pilot:
        assert fixture
        files["simulated-wait1.json"] = pack(fixture)+b"\n"
    for fname, payload in files.items():
        dest = ROOT / fname
        if args.record and not dest.exists():
            with dest.open("xb") as stream:
                stream.write(payload)
        if dest.read_bytes() != payload:
            raise ValueError("Output changed")
    print("Verified", name)


if __name__ == "__main__":
    main()
