"""CL1965. Reused CL1958 responsive courts and independent passive checks."""
import argparse
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from time import process_time

import numpy as np

from . import field_session_score as sim
from . import field_vision_score as old
from . import release_optics as optics, release_optics_images as render

ROOT = Path("artifacts/cl1965_release_optics")
GATES = ("strict", "paired", "opening", "cross")
IMAGES = 12
READS = 13
PLAN = "221d39819f5755b68f18c5c6e1cae81fecdef5f00d1bc0d0cb40835f4f3e9739"
PILOT = "5446c516482fac3aae9e87c4dfdbeb4b8ba2d2ee428696511866fce8d92a1c17"


def _history(sample):
    return dict(reason=sample.reason, strict=sample.strict.engage, paired=sample.paired,
                opening=sample.opening, cross=sample.cross, outward=sample.outward,
                side=sample.side_clear, wrist=sample.wrist_clear, equator=sample.equator_clear)


def _times(reads, origin=0.):
    obs = optics.Observer()
    found = {k: None for k in GATES}
    gaps = []
    for t, blade, frames in reads:
        sample = _history(obs.read(t, blade, frames))
        for k in GATES:
            if sample[k] and found[k] is None:
                found[k] = t-origin
        for f in frames:
            gap = None
            if f.ball and f.face and blade:
                gap = .076*(f.face[1]-f.ball[1])/blade[2]
            gaps.append((f.stamp-origin, gap))
    stamp = old.first(old.lows(gaps))
    return dict(cues={k: old.ms(v) for k, v in found.items()},
                lead={k: old.lead(stamp, v, .040) for k, v in found.items()})


def earlier():
    cases, panels, examples = [], [], []
    for data in json.loads((old.ROOT/"challenges.json").read_bytes()):
        label = data["case"]
        h, dt, phase = (data[k] for k in ("height", "period", "phase"))
        a = _times(old.challenge(label, h, dt, phase))
        assert data["engage_ms"] == a["cues"]["strict"]
        target = sqrt(2*(h-optics.fv.CONTACT)/optics.fv.G)
        lead = {k: round(old.ms(target)-v, 2) if v is not None and label in old.POSITIVE else None
                for k, v in a["cues"].items()}
        cases.append(dict(case=label, height=h, period=dt, phase=phase, cues=a["cues"], lead=lead))
    reference = json.loads((old.ROOT/"panels.json").read_bytes())
    for path in sorted(old.EARLIER.glob("active-*.json.gz")):
        for row in json.loads(gzip.decompress(path.read_bytes())):
            r = _times(old.archived_reads(row))
            expected = reference[len(panels)]
            assert (expected["source"], expected["offer"], expected["engage_ms"]) == (
                path.name, row["offer"], r["cues"]["strict"])
            panels.append(dict(source=path.name, offer=row["offer"], **r))
    for path in sorted(old.EXAMPLES.glob("*.json")):
        data = old.reader.load(path)
        events = (e for e in old.reader.iter_events(data) if isinstance(e, old.reader.Observation))
        origin = data["active"]-data["exchanges"][0]["sampled"]
        r = _times(((e.time, e.blade, e.frames) for e in events), origin)
        examples.append(dict(source=path.name, **r))
    assert (len(cases), len(panels), len(examples)) == (312, 24, 3)
    return dict(challenges=cases, archived=panels, examples=examples)


def _draws(group):
    seed = sim.SEED+sim.GROUPS.index(group)
    params = sim.d.draw(np.random.default_rng(seed), sim.N, sim.STEPS, group).params
    return seed, params


def _digest(images):
    digest = sha256()
    for im in (*images.side, *images.wrist):
        digest.update(str((im.stamp, im.processed)).encode())
        digest.update(im.bgr)
    return digest.hexdigest()


def _passive(params, seed, shift, case):
    world = sim.c.Court(params)
    data = world.start
    observer = optics.Observer()
    view = render.Render(sim.view(seed, shift, "mjpg"), seed, case)
    history, hashes = [], []
    for k in range(READS):
        frames = view.step(data)
        test = observer.read(float(data[-1, 0]), view.blade, frames, view.images)
        history.append(_history(test))
        hashes.append(_digest(view.images))
        data = world.step(np.zeros((1, 5)), dense=True)[0]
    first = {gate: next((i for i, row in enumerate(history) if row[gate]), None)
             for gate in GATES}
    return dict(seed=seed, shift=shift, case=case, first=first, history=history, hashes=hashes)


def passive():
    start, params = _draws("quick")
    rows = []
    for shift in (False, True):
        for i, p in enumerate(params[:IMAGES]):
            for case in ("drop", *render.NEGATIVES, "oblique"):
                r = _passive(p, 100*start+i, shift, case)
                if case == "drop":
                    clean = r
                if case == "line":
                    different = next(k for k in range(READS) if clean["hashes"][k] != r["hashes"][k])
                    assert different >= 4
                    assert clean["history"][:different] == r["history"][:different]
                    r["first_difference"] = different
                rows.append(r)
            print("passive", shift, i, flush=True)
    return rows


class _Vision:
    """The observation is the only changed input to a CL1958 session."""
    def observe(self, obs):
        return self.current


class _Comparison:
    """Share sensor work while each independent session requests the same action.

    If an alternative differs at any read, discard that alternative and replay
    it on its own court from the beginning. Never continue a diverged proposal
    using a command issued in a different branch.
    """
    def __init__(self, weights, gates):
        self.sessions = {k: sim.session.Session(weights) for k in gates}
        for player in self.sessions.values():
            player.vision = _Vision()
        self.observer = optics.Observer()
        self.images = None
        self.history = []

    def predict(self, obs):
        evidence = self.observer.read(obs.time, obs.blade, obs.frames, self.images)
        test = _history(evidence)
        self.history.append(test)
        first = None
        for name, session in list(self.sessions.items()):
            session.vision.current = replace(evidence.strict, engage=test[name])
            req = session.predict(obs)
            if first is None:
                first = req
            elif (req.enabled, req.ended, req.change) != (first.enabled, first.ended, first.change):
                del self.sessions[name]
        return first

    def accept(self, receipt):
        for player in self.sessions.values():
            player.accept(receipt)


class _Delivery:
    """Forward already-completed images to the observer with this frame batch."""
    def __init__(self, cameras, observer):
        self.cameras = cameras
        self.observer = observer

    def step(self, data):
        frames = self.cameras.step(data)
        self.observer.images = getattr(self.cameras, "images", None)
        self.blade = self.cameras.blade
        return frames


def _runs(params, weights, seed, shift, mode, gates):
    pending = list(gates)
    while pending:
        hand = mode == "hands"
        cameras = sim.view(seed, shift, "mjpg" if hand else mode)
        if hand:
            cameras = render.Render(cameras, seed, "drop")
        comparison = _Comparison(weights, pending)
        row = sim.run(params, comparison, _Delivery(cameras, comparison))
        del row["decision_ms"]
        for name in comparison.sessions:
            pending.remove(name)
            confirm = [i for i, sample in enumerate(comparison.history) if sample[name]]
            yield name, dict(row, confirm=confirm, history=comparison.history)


def responsive(mode):
    rows = {}
    if mode != "hands":
        reference = json.loads(gzip.decompress((sim.ROOT/f"{mode}.json.gz").read_bytes()))["rows"]
    gates = GATES if mode == "hands" else GATES[:2]
    count = sim.N if mode == "proxy" else IMAGES
    for shift in ([False] if mode == "mjpg" else [False, True]):
        for group in sim.GROUPS:
            start, params = _draws(group)
            weights = np.load(sim.audit.MOTORS[group])["weights"]
            key = ("shift_" if shift else "base_")+group
            result = {k: [] for k in gates}
            for i, p in enumerate(params[:count]):
                for gate, row in _runs(p, weights, 100*start+i, shift, mode, gates):
                    if gate == "strict" and mode != "hands":
                        target = reference[key+"_strict"][i].copy()
                        del target["decision_ms"]
                        assert target == {k: v for k, v in row.items() if k != "history"}
                    result[gate].append(row)
            rows[key] = result
            print(mode, key, {k: sim.score(v)["runs"] for k, v in result.items()}, flush=True)
    return rows


def pins():
    from . import desk_marks
    items = [ROOT/"PLAN.md", ROOT/"PILOT.md", Path(__file__),
             *[Path(m.__file__) for m in (sim, old, optics, render, desk_marks)],
             *sorted(old.EARLIER.glob("active-*.json.gz")), *sorted(old.EXAMPLES.glob("*.json")),
             *(old.ROOT/k for k in ("challenges.json", "panels.json")),
             sim.c.CPP.with_name("sliding_impact.inc"), sim.c.CPP.with_name("fast_impact.cpp")]
    for mode in ("proxy", "mjpg"):
        source = sim.ROOT/f"{mode}.json.gz"
        reference = json.loads(gzip.decompress(source.read_bytes()))
        items.append(source)
        for path, value in reference["pins"].items():
            assert sha256(Path(path).read_bytes()).hexdigest() == value, path
            items.append(Path(path))
    pinned = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
              for p in items}
    assert pinned[str(ROOT/"PLAN.md")] == PLAN and pinned[str(ROOT/"PILOT.md")] == PILOT
    return pinned


def main():
    import cv2
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("earlier", "passive", "hands", "proxy", "mjpg"))
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    mode = args.mode
    if not __debug__:
        raise RuntimeError("Assertions required")
    t0 = process_time()
    inputs = pins()
    if mode == "earlier":
        rows = earlier()
    elif mode == "passive":
        rows = passive()
    else:
        rows = responsive(mode)
    seconds = process_time()-t0
    assert pins() == inputs
    path = ROOT/f"{mode}.json.gz"
    payload = dict(rows=rows, pins=inputs)
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    if args.record:
        with path.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
    assert gzip.decompress(path.read_bytes()) == raw
    print(mode, round(seconds, 3), sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
