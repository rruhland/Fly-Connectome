"""CL2095. Whole-game paired development test of the acquired wide readout."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rival_field77 as parent, rival_balance76 as high, rally_action91_live as wide
from .rival_field77 import job,proof,witness,pressure,speed,DECK,source,update

ROOT=Path("artifacts/cl2095_rally_continuation")
PLAN=ROOT/"PROTOCOL.md"
ROLES=("carry","frozen")


class Controller(wide.extend(high.extend(source.Controller))):
    def step(self,receipt,x,q,ref,view):
        result=super().step(receipt,x,q,ref,view)
        h=self.active_wide
        if h is not None:
            assert self.branch=="wide" and len(h.stroke.frames)>0
            if h.use is not None and "wide_prior" not in self.current:
                assert len(h.stroke.frames)==wide.motor.K+1
                assert np.isfinite(h.cost)
                self.current.update(wide_prior=bool(h.use),wide_error=h.cost)
        return result


def learner(a,models):
    (((arms,opening),balance),skill)=models
    return Controller(a,*arms,opening=opening,balance=balance,response="hold",wide_skill=skill)


@contextmanager
def court(role):
    if role not in ROLES:
        raise ValueError(role)
    with parent.court(role) as (deck,practice,models,locked):
        files={*map(Path,locked),PLAN,Path(__file__),Path(parent.__file__),parent.PLAN}
        skill=wide.load(files)
        inputs=(deck,practice,(models,skill),job.pins(files))
        with (patch.multiple(job,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,controller=lambda _:learner,
                             roster=lambda:inputs),patch.multiple(proof,ROOT=ROOT,ROLES=ROLES)):
            yield inputs


def play():
    ready=job.read(job.earlier.path("original",0))["ready"]
    with (court("carry") as (deck,practice,models,locked),pressure.clearance.fast.enabled(),
          job.field.court(ready) as (env,capture),job.guard.supported() as absent,
          speed.enabled(env,capture) as (camera,measures)):
        players={k:job.player(k,practice) for k in ROLES}
        for i in range(24):
            for k,a in players.items():
                dst=job.path(k,i)
                n=len(absent)
                if dst.exists():
                    item=job.read(dst)
                    assert (item["i"],item["role"],item["pins"])==(i,k,locked)
                    job.reissue(a,models,item)
                    assert item["absent"]==absent[n:]
                    continue
                t=job.cpu()
                before=job.state(a)
                counts=measures.copy()
                g=job.game.launch(env,deck,i,ready,a,models,camera,learner)
                after=job.state(a)
                if k=="frozen":
                    assert before==after
                elapsed=job.cpu()-t
                job.game.write(dst,dict(i=i,role=k,deck=str(DECK),ready=ready,game=g,
                                before=before,after=after,absent=absent[n:],pins=locked,
                                cache=dict(measures-counts),cpu=elapsed))
                print(k,i,g["returns"],after["n"],round(elapsed,2),flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    if sys.argv[1]=="play":
        play()
    elif sys.argv[1]=="verify":
        from . import rally_continuation95 as app
        witness.verify(sys.argv[2],app)
    else:
        raise ValueError(sys.argv[1])
