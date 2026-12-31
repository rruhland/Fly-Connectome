"""Paired closed-loop play and public camera/receipt evidence for CL2075."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import sustain75 as control, sustain75_fit as fit, return_cycle65_live as panel
from .sustain75_fit import ROOT,bank
from .return_cycle65_live import sample,delivery,live

PLAN=ROOT/"PAIRED.md"
ROLES=("carry","reset","frozen","reverse","no_angle","independent","older","older_frozen")
PANELS={"proxy-same":8,"varied":24}
FILES={"older":bank.prior.previous.MOTOR,"carry":ROOT/"carry.npz","frozen":ROOT/"frozen.npz"}


def sources():
    return {*bank.sources(),*bank.prior.sources(),*FILES.values(),PLAN,ROOT/"CLOCK.md",fit.PLAN,fit.CPP,
            fit.CPP.with_suffix(".hpp"),Path(__file__),
            *(Path(m.__file__) for m in (control,fit,fit.old,panel,panel.older,live.active,
                 live.active.base,live.replay,live.s,sample,sample.trial,live.guard,delivery))}


class Session(live.active.base.Session):
    def __init__(self,brain):
        super().__init__(np.zeros(36))
        self.screen=live.active.Screen()
        self.vision=live.replay.Optics("paired")
        self.brain=brain
        self.traces=[]

    def infer(self,ref,rate,q,dq,cue):
        output=self.brain.read(ref,rate,q,dq,self.when,cue.height,cue.speed,cue.lateral,
                               self.screen.speed,cue.stamp,cue.dt,self.screen.fresh)
        self.traces.append([self.when,self.brain.phase,self.brain.min_time,
                            *self.brain.memory.save(),self.screen.fresh])
        return np.asarray(output)


def weights():
    w={k:np.load(file)["params"] for k,file in FILES.items()}
    w["no_angle"]=w["carry"].copy()
    w["no_angle"][4:].reshape(3,control.TERMS)[:,[1,2,7,8]]=0.
    return w


def memory(key):
    return live.prior.player("curve") if key.startswith("older") else control.Memory()


def issue(key,learned,w):
    if key.startswith("older"):
        return sample.agent(learned,w["older"])
    params=w["no_angle" if key=="no_angle" else "frozen" if key=="independent" else "carry"]
    mode="carry" if key=="no_angle" else "frozen" if key=="independent" else key
    return Session(control.Phase(params,learned,mode))


def finish(key,learned,evidence):
    if key=="older":
        learned.update(evidence)


def prepare(scope,i):
    if scope=="proxy-same":
        return panel.prepare(scope,i)
    if scope!="varied" or not 0<=i<24:
        raise ValueError("Unknown panel")
    difficulty=1. if i<16 else .18
    draw=bank.generate(2075800+i,1,6,difficulty,True)
    p=draw.params[0]
    rng=np.random.default_rng(2075900+i)
    optics=sample.dev.cameras
    side=sample.replace(optics.SIDE,age_s=rng.uniform(.028,.064),process_s=.00481,
                         shutter_s=rng.uniform(.014,.032),jitter_s=rng.uniform(.0002,.002),
                         noise_px=rng.uniform(.3,.96),skip_probability=rng.uniform(.03,.18),
                         drop_probability=rng.uniform(.0,.04))
    if 8<=i<16:
        p[:,142:144]=[rng.uniform(.23,.39),rng.uniform(.002,.029)]
    if i>=16:
        p[:,109]=rng.uniform(.775,.825)
        p[:,142:144]=0.
    def cameras(j):
        return optics.Cameras(2076100+6*i+j,mode="proxy",side=side)
    return p,cameras,draw.kernels[0]


def run(scope):
    start=process_time()
    path=ROOT/(scope+".json.gz")
    if path.exists():
        raise FileExistsError(path)
    w=weights()
    groups={key:[] for key in ROLES}
    total=0
    for i in range(PANELS[scope]):
        states={key:memory(key) for key in ROLES}
        p,camera,kernel=prepare(scope,i)
        for j,draw in enumerate(p):
            for key,state in states.items():
                before=state.save()
                policy=issue(key,state,w)
                row,evidence=sample.play(draw,kernel,camera(j),policy)
                finish(key,state,evidence)
                row.update(i=i,j=j,before=before,after=state.save(),applied=None,
                           traces=getattr(policy,"traces",[]))
                groups[key].append(row)
                total+=len(row["log"])
            assert len({rows[-1]["start"] for rows in groups.values()})==1
            if not j:
                for a,b in (("carry","reset"),("older","older_frozen")):
                    assert groups[a][-1]["command"]==groups[b][-1]["command"]
        print(scope,i,{k:[sum(x["combined"]>=t for x in rows) for t in (1,2,3,4)]
                       for k,rows in groups.items()},round(process_time()-start,2),flush=True)
    delivery.store(path,dict(groups=groups,ticks=total,scope=scope,rooms=PANELS[scope],
                             pins=delivery.pins(sources()),cpu=process_time()-start))


if __name__=="__main__":
    for label in sys.argv[1:]:
        run(label)
