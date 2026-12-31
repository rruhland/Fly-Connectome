"""CL1979. Native games, resumption and an independent replay with the same camera."""
from contextlib import contextmanager
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np

from . import rival_combined as policy, rival_games_native as game, rival_games_recover as guard
from . import rival_endpoint_native as endpoint, rival_games_witness as witness
from .rival_games_native import earlier, cameras, read, cpu, pins

ROOT=Path("artifacts/cl1979_rival_combined")
PLAN=ROOT/"PROTOCOL.md"
VARIANTS=("high","joint")


def library(files,variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    files.update({PLAN,game.ROOT/"PROJECTION.md",game.ROOT/"summary.json",Path(__file__),
                  *[Path(m.__file__) for m in (policy,policy.rival_damping,guard,endpoint,
                          guard.credit_cue,guard.packet_revision,guard.cam)]})
    return policy.Library(policy.high.load(files),game.models(files),endpoint.model(files),variant)


@contextmanager
def court(ready):
    import cv2
    cv2.setNumThreads(1)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed
    from scripts.experimental.tt4_transfer_trial import _read
    from . import intercept_games as study
    stock=study.game.game.cap.opening
    core,=os.sched_getaffinity(0)
    np.testing.assert_array_equal(ready,_read(env.S.C.NEAR.source.PLAN)["ready"])
    with study.context(),stock.live.base.stand.arena_context():
        env.S.C.worker([core])
        arena,res=env.S.M.WORLD[0]
        stock.geometry(arena.model,"stock")
        arena.max_steps=1000000
        context=(arena,res,env,roi,feed,w.W,study.game.game.point)
        with (patch.object(w.N,"S",far),w.N.course(arena),env.S.C.NEAR.local.partner.enabled([]),
              cameras.capture.lens(arena) as capture):
            yield context,capture


def path(variant,i):
    return ROOT/f"{variant}-{i}.json.gz"


def run(variant):
    sys.setrecursionlimit(7400)
    deck,practice,refs=earlier.roster()
    files=set(map(Path,refs))
    ready=read(earlier.path("original",0))["ready"]
    model=library(files,variant)
    locked=pins(files)
    with court(ready) as (env,capture),guard.supported() as missing:
        actor=earlier.player("original",practice)
        for i in range(len(deck["assessment"])):
            p=path(variant,i)
            before=earlier.state(actor,"original")
            m=len(missing)
            t=cpu()
            if p.exists():
                d=read(p)
                assert (d["i"],d["before"],d["role"],d["pins"])==(i,before,variant,locked)
                replay=policy.Controller(actor,model)
                replay.begin((-1,1)[i%2])
                game.issue(replay,d["game"])
                assert d["after"]==earlier.state(actor,"original") and d["absent"]==missing[m:]
                continue
            g=game.launch(env,deck,i,ready,actor,model,capture,policy.Controller)
            game.write(p,dict(i=i,role=variant,deck=str(earlier.DECK),ready=ready,game=g,before=before,
                              after=earlier.state(actor,"original"),absent=missing[m:],pins=locked,
                              cpu=cpu()-t))
            print(i,g["returns"],g["history"],[r.get("branch") for r in g["trials"] if r["side"]],
                  len(missing)-m,round(cpu(),2),flush=True)


if __name__=="__main__":
    role=sys.argv[1]
    if len(sys.argv)==2:
        run(role)
    elif sys.argv[2]=="replay":
        witness.verify([path(role,i) for i in range(24)],earlier.DECK,ROOT/f"{role}.json")
    else:
        raise ValueError(sys.argv)
