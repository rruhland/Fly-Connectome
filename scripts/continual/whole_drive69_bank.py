"""Practice only. Regenerate the public trajectories of complete early movements."""
from pathlib import Path
from time import process_time

import numpy as np

from . import return_cycle65_screen as screen, desk_lessons60_learn as source
from .return_cycle65_screen import control,bank,prior
from . import whole_drive69 as fit
from .desk_lessons60_learn import sample,delivery,live

ROOT=Path("artifacts/cl2069_whole_drive")
PLAN=ROOT/"PROTOCOL.md"
LOGS=ROOT/"examples.npz"


class Replay(source.Instruction):
    def reset(self):
        # A zero readout makes no change. Hidden-drive features are fitted offline.
        self.drive=control.Skill([0.]*72).start()
        self.public=[]

    def infer(self,ref,rate,q,dq,cue):
        # Preserve the acquisition loop's exact issuing and saturation code.
        step=super().infer(ref,rate,q,dq,cue)
        v=cue.speed
        h=cue.height
        fresh=self.screen.fresh
        z=control.clamp((h-.073)/.085)
        speed=control.clamp(v/1.30)
        change=control.clamp(speed-self.drive.last) if self.drive.last is not None and fresh else 0.
        self.drive.read(ref,rate,q,dq,h,v,cue.lateral,self.screen.speed,fresh)
        final=self.drive.reply([1.,z,speed,abs(speed),control.clamp(z*speed),change,
                control.clamp(ref.mean()/14.),control.clamp(rate.mean()/5.),
                control.clamp((ref-q).mean()/11.),control.clamp(dq.mean()/4.),
                control.clamp((rate[0]-rate[2])/9.)])
        low=source.policy.field_rates.bound(np.full(3,-100.),ref,rate)
        high=source.policy.field_rates.bound(np.full(3,100.),ref,rate)
        self.public.append((np.stack([np.clip(np.r_[1.,z,speed,abs(speed),change,
                            rate.mean()/5.,ref.mean()/14.,(ref-q).mean()/11.,dq.mean()/4.,
                            (ref[j]-ref.mean())/15.,(rate[j]-rate.mean())/6.,0.,0.,final,
                            cue.lateral/.046,self.drive.drift/.16,z*speed],-2.,2.) for j in range(3)]),
                            step,low,high))
        return step


def data():
    start=process_time()
    rows=delivery.read(source.DATA)["rows"]
    teachers=delivery.read(source.TEACHER)
    params=np.load(prior.previous.MOTOR)["params"]
    selection=np.flatnonzero(np.min(np.array(teachers["final"])[:,:,1],axis=1)>=2)
    x=np.zeros((len(selection),60,3,18))
    y,lo,hi=[np.zeros(x.shape[:3]) for _ in range(3)]
    wt=np.zeros(x.shape[:2])
    grade=[]
    for n,i in enumerate(selection):
        r=rows[teachers["active"][i]]
        k,j=r["i"],r["j"]
        tape=np.asarray(teachers["commands"][i])
        holder=live.prior.player("curve")
        holder.restore(r["before"])
        learner=source.control.agent(holder,params,factory=Replay)
        learner.reset()
        learner.labels(r["start"],r["end"],tape)
        p,c=prior.families(k,"training")
        actual,_=sample.play(p[j],prior.kernels()[0],prior.camera(k,j,"training",c[j]),learner)
        assert actual["start"]==r["start"]
        m=min(len(learner.public),r["end"]-r["start"])
        np.testing.assert_array_equal(np.array(actual["command"])[:r["start"]+m],tape[:r["start"]+m])
        for buf,col in zip((x,y,lo,hi),zip(*learner.public[:m]),strict=True):
            buf[n,:m]=col
        gain=actual["combined"]
        grade.append([r["i"],r["j"],m,gain])
        wt[n,:m]=0. if gain<2 else 1. if gain==2 else 3.
    print(len(grade),sum(v[3]>=2 for v in grade),int((wt>0).sum()),flush=True)
    with LOGS.open("xb") as f:
        np.savez_compressed(f,x=x,y=y,low=lo,high=hi,confidence=wt,meta=np.asarray(grade),
                            cpu=process_time()-start)


if __name__=="__main__":
    data()
