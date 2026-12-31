"""CL1970. Stock court and one extra rendered view on request."""
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from time import process_time

import numpy as np

from . import fresh_effort as earlier, rival_reach_transfer as motion, rival_games as controller
from .rival_reach_transfer import cameras,history,wide,native
from .fresh_effort import pins,read,digest,cpu,audit

ROOT = Path("artifacts/cl1970_rival_games")
PLAN = ROOT/"PROTOCOL.md"


def models(files):
    files.update({Path(__file__),PLAN,native.TRAIN,wide.BANK,cameras.ROOT/"camera-909.json.gz",
                  motion.TRANSFER,*[Path(m.__file__) for m in (controller,earlier,motion,native,wide,
                  cameras,cameras.capture,cameras.capture.rival_rgb,cameras.approach,native.motor,
                  native.motor.legacy,native.policy)]})
    return controller.Models(motion.forecast(cameras.read(909)),history.model(files),wide.model())


class View:
    def __init__(self,agent,capture):
        self.agent,self.capture = agent,capture
        self.overhead = []

    def point(self):
        self.agent.point()

    def step(self,receipt,x,q,ref):
        view = None
        if self.agent.wants_view():
            t0 = process_time()
            rgb = self.capture()
            t1 = process_time()
            view = cameras.capture.rival_rgb.inclination(rgb)
            self.overhead.append([t1-t0,process_time()-t1])
        return self.agent.step(receipt,x,q,ref,view)


def issue(agent,game):
    """Reissue a full streak from the archived public transcript only."""
    tape = {k:v for k,v in game["samples"]}
    assert len(tape)==len(game["samples"])
    for p in game["points"]:
        agent.point()
        for obs,act in zip(p["obs"],p["actions"],strict=True):
            receipt,x,q,ref = obs
            t = agent.ordinary.phase
            answer = agent.step(receipt,x,np.array(q),np.array(ref),tape.pop(t,None))
            np.testing.assert_array_equal(answer,act[:5])
    assert not tape
    assert agent.samples==game["samples"] and agent.trials==game["trials"]
    assert agent.ordinary.requests==game["requests"]


def launch(c,deck,i,ready,template,models,capture,factory=controller.Controller):
    arena,res,env,roi,feed,judge,point = c
    learner = factory(template,models)
    learner.begin((-1,1)[i%2])
    actor = View(learner,capture)
    points,count = [],0
    while True:
        card,shot = feed.serve(deck,i,len(points))
        p = point(arena,res,env,roi,actor,shot,card,ready,count,len(points),judge)
        points.append(p)
        count = p["closing_count"]
        if p["reason"]=="arm_fault":
            break
    game = dict(points=points,returns=count,complete=True,requests=template.requests,
                history=template.player.memory.n,trials=learner.trials,samples=learner.samples,
                overhead=actor.overhead)
    audit.judge(game)
    return game


def write(path,data):
    b = json.dumps(data,allow_nan=False,separators=(",",":")).encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(b,compresslevel=4,mtime=0))
    assert not path.exists()
    tmp.replace(path)


def run():
    import cv2
    cv2.setNumThreads(1)
    sys.setrecursionlimit(6500)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study
    deck,old,refs = earlier.roster()
    ready = _read(env.S.C.NEAR.source.PLAN)["ready"]
    np.testing.assert_array_equal(ready[:5],motion.pose())
    files = set(map(Path,refs))
    m = models(files)
    locked = pins(files)
    core, = os.sched_getaffinity(0)
    stock = study.game.game.cap.opening
    with study.context(),stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena,res = env.S.M.WORLD[0]
        stock.geometry(arena.model,"stock")
        arena.max_steps = 1000000
        a = earlier.player("original",old)
        c = (arena,res,env,roi,feed,w.W,study.game.game.point)
        with (patch.object(w.N,"S",far),w.N.course(arena),env.S.C.NEAR.local.partner.enabled([]),
              cameras.capture.lens(arena) as capture):
            for i in range(24):
                file = ROOT/f"early-{i}.json.gz"
                before = earlier.state(a,"original")
                if file.exists():
                    d = read(file)
                    assert d["i"]==i and d["pins"]==locked and d["before"]==before
                    check = controller.Controller(a,m)
                    check.begin((-1,1)[i%2])
                    issue(check,d["game"])
                    assert earlier.state(a,"original")==d["after"]
                    continue
                g = launch(c,deck,i,ready,a,m,capture)
                after = earlier.state(a,"original")
                write(file,dict(i=i,role="early",deck=str(earlier.DECK),ready=ready,
                                game=g,before=before,after=after,pins=locked,cpu=cpu()))
                print(i,g["returns"],after["n"],[x.get("branch") for x in g["trials"] if x["side"]],
                      len(g["samples"]),round(cpu(),2),flush=True)


if __name__=="__main__":
    run()
