"""Both successful screen starts use the same CL2065 sensory history."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from . import whole_drive69_screen as current, return_cycle65_live as player
from .whole_drive69_screen import ROOT,bank

PLAN=ROOT/"PAIRED.md"
ROLES=("carry","frozen","reset","previous","previous_frozen","start","older")
PREPARE=player.prepare


def role(name):
    if name in ("carry","frozen","reset"):
        return "zero",name
    if name=="previous_frozen":
        return "previous","frozen"
    if name in ("previous","start"):
        return name,"carry"
    raise ValueError(name)


def prepare(scope,i):
    if scope!="shift":
        return PREPARE(scope,i)
    rng=np.random.default_rng(2070340+i)
    draw=bank.generate(2070400+i,1,6,1.,True)
    optics=player.sample.dev.cameras
    common=dict(age_s=rng.uniform(.028,.064),process_s=.00481,
                jitter_s=rng.uniform(.0002,.002),noise_px=rng.uniform(.3,.96),
                skip_probability=rng.uniform(.03,.18),drop_probability=rng.uniform(.0,.04))
    lens=player.sample.replace(optics.SIDE,shutter_s=rng.uniform(.014,.032),**common)
    def camera(j):
        return optics.Cameras(2070500+i*6+j,mode="proxy",side=lens)
    return draw.params[0],camera,draw.kernels[0]


def run(scope):
    previous=player.delivery.pins
    roots=set(current.screen.FIT.values())
    def pins(files):
        return previous({*files,Path(__file__),Path(current.__file__),PLAN,current.OUT,
                        *current.MODELS.values(),*roots})
    assert scope in ("shift","proxy-same")
    test=json.loads(current.OUT.read_bytes())["comparisons"]
    assert {k for k,r in test.items() if r["advance"]}=={"previous","zero"}
    with (patch.multiple(player,ROOT=ROOT,TRANSFER=PLAN,prepare=prepare,ROLES=ROLES),
          patch.multiple(player.practice,FIT=current.MODELS,role=role,read=load),
          patch.object(player,"delivery",SimpleNamespace(pins=pins,store=player.delivery.store))):
        player.run(scope)


def load():
    weights={k:np.load(p)["params"] for k,p in current.MODELS.items() if k!="demo"}
    weights["start"]=np.load(bank.ROOT/"carry.npz")["params"]
    return weights


if __name__=="__main__":
    run(sys.argv[1])
