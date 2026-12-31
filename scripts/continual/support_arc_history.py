"""CL1982. Apply frozen support evidence to earlier synthetic release failures."""
import gzip
from hashlib import sha256
import json
from time import process_time
from unittest.mock import patch

import numpy as np

from . import release_optics_archive as archive
from .support_arc_challenge import observer, MODES, pilot

old = archive.score


def footage():
    reference = json.loads(gzip.decompress((old.ROOT/"archive.json.gz").read_bytes()))
    assert reference["pins"]==archive.pins()
    extra = []

    class Reader:
        def __init__(self, prior):
            self.prior = prior
            self.trial = observer.Follow()
            self.new = []
            extra.append(self.new)

        def read(self, *args):
            now = args[0]
            test = self.prior.read(*args)
            est, flags, _ = self.trial.read(*args)
            assert est==test.strict and flags["cross"]==test.cross
            self.new.append(dict(time=now, **flags))
            return test

    class Pair(archive._Capture):
        def __init__(self, *args):
            super().__init__(*args)
            self.observer = Reader(self.observer)

    # The observer in this local subprocess takes a second independent reading.
    with patch.object(archive, "_Capture", Pair):
        prior = archive.archive()
    assert json.loads(json.dumps(prior))==reference["support"]
    combined = []
    for row, history in zip(prior["rows"], extra, strict=True):
        first = {k: next((r["time"] for r in history if r[k]), None) for k in MODES}
        combined.append(dict(seed=row["seed"], case=row["case"], deadline=row["deadline"],
                             first=first, history=history))
        if row["case"]=="swap0":
            assert history==combined[-14]["history"]
    return combined


def fingertip():
    records = json.loads(gzip.decompress((old.ROOT/"passive.json.gz").read_bytes()))["rows"]
    seed, params = old._draws("quick")
    trial = 100*seed+3
    assert trial==19581003
    data = []
    for r in records:
        if r["seed"]!=trial or r["shift"]:
            continue
        view = old.render.Render(old.sim.view(trial, False, "mjpg"), trial, r["case"])
        # Replay the historical case using the original capture times.
        world = old.sim.c.Court(params[3])
        state = world.start
        watch = observer.Follow()
        history = []
        for k in range(old.READS):
            frames = view.step(state)
            assert old._digest(view.images)==r["hashes"][k]
            _, flags, _ = watch.read(float(state[-1,0]), view.blade, frames, view.images)
            for key in ("strict", "paired", "cross"):
                assert flags[key]==r["history"][k][key]
            history.append(flags)
            state = world.step(np.zeros((1, 5)),dense=True)[0]
        first = {mode: next((j for j,t in enumerate(history) if t[mode]), None) for mode in MODES}
        data.append(dict(seed=trial, case=r["case"], first=first, history=history))
    assert len(data)==8
    return data


def summarize(rows):
    result = {}
    positive = ("drop", "retreat", "occluded", "nudge")
    changed = archive.source.FRESH[4:-1]
    for key, group in (("genuine",positive), ("changed",changed), ("identical", ("swap0",))):
        selected = [r for r in rows if r["case"] in group]
        results = dict(n=len(selected))
        for mode in MODES:
            seen = [r for r in selected if r["first"][mode] is not None]
            results[mode] = dict(n=len(seen), timely=sum(
                r["deadline"] is not None and 0 <= r["first"][mode] < r["deadline"] for r in seen))
        result[key] = results
    return result


def main():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    cases = fingertip()
    print({r["case"]: r["first"]["arc"] for r in cases}, flush=True)
    rows = footage()
    pins = {k: sha256((old.ROOT/k).read_bytes()).hexdigest() for k in ("passive.json.gz","archive.json.gz")}
    stats = summarize(rows)
    pilot.store("history", dict(rows=rows, cases=cases, summary=stats, pins=pins, cpu=process_time()-t0))
    print(stats)


if __name__ == "__main__":
    main()
