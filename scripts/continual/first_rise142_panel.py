"""Offline permission and public onset benchmark with simulated 8/4 motion."""
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import sys

import numpy as np

from . import first_rise142_screen as screen, first_rise142_relay as relay
from . import edge_return_session, stop_margin137_panel as previous
from .first_rise142_relay import ROOT, source, earlier, clock, delivery, stage
from .first_rise142_train import drive, PROFILE

SEED = 2142560
HISTORY = ("ordinary","higher")
LATE = {"slow":"ordinary","slowhigh":"higher"}
PANELS = dict(ordinary=8,higher=8,slow=8,slowhigh=8,delayed=8,latehigh=8,novel=16)
TIMING = {"at":0.,"after50":.05,"after100":.10,"after150":.15,"after200":.20,
          "direct150":.15,"direct200":.20}
FULL = (*screen.ROLES, "descent", *TIMING)
STRESS = ("carry","reset","old","turn","old_turn","direct","descent")
PARENT = source.app.earlier.parent


def roles(name):
    return FULL if name in HISTORY else STRESS


def prescription(k,models):
    label = "direct" if k.startswith("direct") and k in TIMING else k
    if k=="descent" or k in TIMING and label!="direct":
        label = "carry"
    w,mode = screen.recipe(label,models)
    cue = "descent" if k=="descent" else "upturn" if k.endswith("turn") else "linked"
    return w,mode,cue,TIMING.get(k,stage.PRIOR),k.startswith("direct")


class Accepted(relay.Screen,edge_return_session.Screen):
    """Keep horizontal velocity from the side stream when supplying vertical evidence."""


class Direct(PARENT.Controller):
    def infer(self,ref,rate,q,dq,cue):
        blade,frames = self.images
        fresh = False
        if cue.stamp!=self.stamp:
            item = next((f for f in reversed(frames) if f.stamp==cue.stamp and f.face is not None
                         and f.processed<=self.when),None)
            if item is not None and blade is not None:
                self.y = (blade[1]-item.face[1])*.076/blade[2]
                self.stamp = cue.stamp
                fresh = True
        change = self.drive.read(cue.height,cue.speed,self.y,cue.stamp,fresh,ref,rate,q,dq)
        return source.fast.projection(change,ref,rate,PROFILE)


class Skill(source.app.Skill):
    def __init__(self,k,models,prior):
        w,mode,self.cue,self.delay,self.direct = prescription(k,models)
        super().__init__(w[:48],"fixed")
        self.filter = drive.Skill(w,mode)
        self.profile = PROFILE
        self.entry = prior

    def session(self,params):
        with patch.object(PARENT,"Controller",Direct if self.direct else PARENT.Controller):
            actor = super().session(params)
        actor.screen = Accepted()
        actor.vision = relay.Bench(self.cue,stage.interlock(self.delay),self.entry,actor.screen)
        return actor


def room(name,i):
    if i not in range(PANELS[name]):
        raise ValueError("unknown room")
    if name=="novel":
        with patch.object(previous,"SEED",SEED):
            p,cam,cfg = previous.room(name,i)
        def repeat(j):
            with patch.object(previous,"SEED",SEED):
                return cam(j)
        return p,repeat,cfg
    if name not in LATE:
        return earlier.room(name,i)
    p,cam,cfg = earlier.room(LATE[name],i)
    def aged(j):
        wrapper = cam(j)
        body = getattr(wrapper,"camera",wrapper)
        for channel in getattr(body,"pair",body)._streams:
            assert channel.full is None
            channel.offsets = channel.offsets-1./30.
        return wrapper
    return p,aged,cfg


@lru_cache(maxsize=1)
def materials():
    files = {Path(__file__),Path(previous.__file__),Path(edge_return_session.__file__),screen.SCREEN}
    models = screen.models(files)
    data = json.loads(screen.SCREEN.read_bytes())
    assert data["pins"]==delivery.pins(map(Path,data["pins"]))
    files.update(map(Path,data["pins"]))
    (_,base),_,params,inputs = earlier.materials()
    np.testing.assert_array_equal(base,models[1][:48])
    prior = json.loads(relay.PRIOR.read_bytes())["prior"]
    return models,params,prior,dict(files=delivery.pins(files),earlier=inputs)


def path(name,i):
    return ROOT/f"{name}-{i}.json.gz"


def run(name,i):
    t = process_time()
    models,params,prior,pins = materials()
    players = {k:Skill(k,models,prior) for k in roles(name)}
    p,cam,cfg = room(name,i)
    reference = None
    if name in earlier.PANELS:
        ref = json.load(gzip.open(earlier.path(name,i)))
        assert ref["pins"]==pins["earlier"]
        reference = ref["trials"]
    trials = []
    for j,x in enumerate(p):
        paths,entries = [],{}
        for k,player in players.items():
            row,lesson = earlier.one(x,cam(j),j,cfg[j],player,params)
            assert row["record"] is not None
            if k=="old_turn" and reference:
                item = reference[j]
                assert item["paths"][item["roles"]["original"]["index"]]==row
            if row not in paths:
                paths.append(row)
            entries[k] = dict(index=paths.index(row),**lesson)
            if player.cue=="linked" and player.delay==stage.PRIOR:
                assert lesson["cue"]==entries["carry"]["cue"]
        if not j:
            assert entries["carry"]["index"]==entries["reset"]["index"]
        trials.append(dict(paths=paths,roles=entries))
    doc = dict(name=name,i=i,trials=trials,pins=pins,cpu=process_time()-t)
    file = path(name,i)
    payload = json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    if file.exists():
        old = json.load(gzip.open(file))
        old["cpu"] = doc["cpu"]
        assert old==json.loads(payload)
    else:
        file.write_bytes(gzip.compress(payload,compresslevel=4,mtime=0))
    print(name,i,round(doc["cpu"],2), [sum(d["paths"][d["roles"][k]["index"]]["power"]
            for d in trials) for k in roles(name)],flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for name in sys.argv[1:] or PANELS:
        for index in range(PANELS[name]):
            run(name,index)
