"""Responsive simulated body and cameras. No callbacks from the evaluator to the player."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import sys

import numpy as np

from . import clock_power132_panel as earlier, stop_margin137_screen as screen
from .stop_margin137_screen import ROLES, ROOT, motor, train, delivery
from .clock_power132_panel import source, clock

PLAN = ROOT/"TRANSFER.md"
PANELS = {"ordinary":8, "higher":8, "delayed":8, "change":16, "novel":16, "blink":16}
STRESS = ("carry", "step", "old")
SEED = 2137800


class Control(source.app.earlier.parent.Controller):
    def infer(self, ref, rate, q, dq, cue):
        initial = super().infer(ref,rate,q,dq,cue)
        raw = motor.raw(self.extra, initial, rate, ref, q, dq)
        return source.fast.projection(raw, ref, rate, train.PROFILE)


class Skill(source.app.Skill):
    def __init__(self, key, models):
        w, mode = screen.recipe(key,models)
        super().__init__(w[:48], "fixed")
        self.filter = source.app.earlier.parent.motor.Skill(w[:48],mode)
        self.profile = train.PROFILE
        self.extra = w[48:].tolist()

    def session(self, params):
        with patch.object(source.app.earlier.parent,"Controller",Control):
            actor = super().session(params)
        actor.extra = self.extra
        return actor


def outage(stream, start, duration):
    """Drop outputs after processing so that later sensor noise remains paired."""
    read = stream.read_until
    def limited(*args):
        for r in read(*args):
            if not start<=r[0]<start+duration:
                yield r
    stream.read_until = limited


def room(name, i):
    if i not in range(PANELS[name]):
        raise ValueError("unknown setup")
    if name not in ("novel", "blink"):
        return earlier.room(name, i)
    builder = earlier.fresh
    rng = np.random.default_rng([SEED, i])
    u = rng.uniform
    p = builder.fit.bank.generate(SEED+i,1,8,1.,True).params[0].copy()
    higher = (i//4)%2
    p[:,116] += u(-.009, .009)
    p[:,117] += .160*higher+u(-.013, .034)
    p[:,119] += u(-.05,.05)
    tilt = np.deg2rad(u(-4., 7.))
    p = earlier.intervention.slope(p[None],np.full((1,8),tilt))[0]
    scene = builder.base.source.play.sample.dev.cameras
    side = replace(scene.SIDE, age_s=u(.031,.061), shutter_s=u(.018,.030), process_s=.00481,
        jitter_s=u(.0003,.0016), skip_probability=u(.015,.160), noise_px=u(.25,.8))
    wrist = replace(scene.WRIST, age_s=u(.03,.055), shutter_s=u(.017,.029),
                    jitter_s=u(.0004,.0014))
    setup = replace(scene.optics.Rig(), table_f=u(542.,584.), wrist_f=u(234.,270.),
                    table_at=(u(.477,.515),u(-.067,-.024),u(.137,.165)))
    starts = u(.478,.710,8)+.085*higher
    outages = u(.085,.116,8)
    def camera(j):
        pair = scene.Cameras(SEED*10+i*8+j, mode="proxy", side=side, wrist=wrist, rig=setup)
        if name=="blink":
            for stream in pair._streams:
                outage(stream, starts[j], outages[j])
        return pair
    law = clock.physics.rig.body.bodies()[f"omit_{46+(2*i+1)%5}"].copy()
    law[[1,9,17]] *= u(.86,1.15,3)
    law[7] = u(-.19,.77)
    return p,camera,[dict(law=law, extra_write=.009 if j in (4,5) else 0.) for j in range(8)]


@lru_cache(maxsize=1)
def materials():
    files = set()
    models,_ = train.read(files)
    files.update({PLAN, Path(__file__), Path(screen.__file__), screen.SCREEN})
    settings = json.loads(screen.SCREEN.read_bytes())
    expected = set(map(Path, settings["pins"]))
    assert settings["pins"] == delivery.pins(expected)
    files.update(expected)
    (base,_),_,params,inputs = earlier.materials()
    np.testing.assert_array_equal(base,models[-1][:48])
    return models,params,dict(files=delivery.pins(files), earlier=inputs)


def path(name, i):
    return ROOT/f"{name}-{i}.json.gz"


def earlier_row(name, i):
    if name in ("novel","blink"):
        return None
    data = json.load(gzip.open(earlier.path(name, i)))
    assert data["pins"] == materials()[-1]["earlier"]
    return data["trials"]


def run(name, i):
    t = process_time()
    models,params,pins = materials()
    players = {k:Skill(k,models) for k in ROLES}
    p,cam,cfg = room(name,i)
    prior = earlier_row(name,i)
    trials = []
    for j, initial in enumerate(p):
        paths,roles = [],{}
        for k,player in players.items():
            row,lesson = earlier.one(initial,cam(j),j,cfg[j],player,params)
            assert row["record"] is not None
            if k=="old" and prior:
                ref = dict(prior[j]["roles"]["trained_middle"])
                assert prior[j]["paths"][ref.pop("index")] == row
                assert lesson == ref
            if row not in paths:
                paths.append(row)
            roles[k] = dict(index=paths.index(row),**lesson)
            assert lesson["cue"] == roles["carry"]["cue"]
        if not j:
            assert roles["carry"]["index"] == roles["reset"]["index"]
        trials.append(dict(paths=paths,roles=roles))
    doc = dict(name=name, i=i, trials=trials, pins=pins, cpu=process_time()-t)
    payload = json.dumps(doc, sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    file = path(name, i)
    if file.exists():
        old = json.load(gzip.open(file))
        old["cpu"] = doc["cpu"]
        assert old == json.loads(payload)
    else:
        file.write_bytes(gzip.compress(payload,compresslevel=4,mtime=0))
    print(name, i, round(doc["cpu"],2), [sum(d["paths"][d["roles"][k]["index"]]["power"]
         for d in trials) for k in ROLES],flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for key in sys.argv[1:] or PANELS:
        for index in range(PANELS[key]):
            run(key,index)
