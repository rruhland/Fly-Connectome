"""CL1908. Interleaved practice and paired movement costs for the learned rate field."""
from pathlib import Path
import sys
import numpy as np
from . import phase_motor_score as study
from .phase_motor_score import train, pair, films, sessions, transfer, grade, actor

ROOT = Path("artifacts/cl1908_motor_rehearsal")
ROLES = ("recent","rehearsal")
RESULT = ROOT/"results.json.gz"


def fitpath(name):
    return ROOT/(name+".json.gz")


def panels(paths):
    for panel,i,film,e,_ in transfer.earlier.source_inputs(paths):
        if panel!="development":
            break
        if e is not None:
            if e["frames"]:
                e["horizon"] = e["frames"][0]["choice"]["originalH"]
            yield panel,i,film,e


def cost(h,e,q,u,film,base):
    reward,n,_ = train.reward(h,e["deadline"])
    measured,issued,speed,jerk = train.metrics(e,q,u,film)
    old,high,a,b,s,j = base
    miss = (n<old)
    fail = (n==0)&(old>=1)
    high_n = train.menu.counts(h,e["deadline"],50)[0]
    ds = abs(speed/s-1)
    dj = jerk/j-1
    bad = np.maximum(measured-a,0)+np.maximum(issued-b,0)
    gain = (n>old)&(high_n>=high)&(bad==0)&(ds<=.05)&(dj<=0)
    tail = np.linalg.norm(np.diff(q[:,e["stop"]:e["stop"]+16],axis=1),axis=2).sum(1)
    value = (reward+.24*high_n+.75*gain-1.*miss-4.*fail-.18*bad-.07*(measured+issued)
             -3.*np.maximum(ds-.035,0.)-3.*np.maximum(dj+.015,0.)-.65*dj-.28*tail)
    return np.array([value,n,miss,fail,gain,measured,issued,speed,jerk,tail])


def prepare(batch,sim):
    for _,_,film,e in batch:
        q = np.array([[t["measured"][1:4] for t in film["trace"][16:]]])
        motion = train.metrics(e,q,e["tape"][None],film)[:,0]
        low,high = pair.common.grade(sim,e,e["tape"][None])
        e["ref"] = np.column_stack([low,high,np.tile(motion,(13,1))])


def trial(batch,play,sim,w,offset):
    total = []
    for _,_,film,e in batch:
        p, = e["p"]
        x = actor.rates(e["x"],e["horizon"],w)
        u,q = play(p,e,x,np.repeat(e["state"][None],len(w),axis=0))
        pair.common.validate(e,u)
        h = sim(pair.fit.timing.desynchronize(p,offset),u,e["setup"])
        total.append(cost(h,e,q,u,film,e["ref"][offset+6]))
    return np.mean(total,axis=0)


def learn(name):
    assert name in ROLES
    paths = [*train.inputs(),train.MODEL,ROOT/"PROTOCOL.md",Path(__file__),
             Path(transfer.earlier.__file__),Path(study.__file__)]
    warm = pair.read(train.MODEL)
    start = np.array(warm["results"][warm["selected"]]["w"])
    batch = list(train.examples(paths,True))
    if name=="rehearsal":
        batch.extend(t for t in panels(paths) if t[-1]["frames"])
        assert len(batch)==54
    rng = np.random.default_rng(190801)
    traces = []
    with pair.runtime() as (play,sim):
        prepare(batch,sim)
        for trial_id in range(2):
            mean = start.copy()
            scale = np.r_[np.full(10,2.8),np.full(10,2.25),.85]
            std = scale*(1.+.45*trial_id)
            if trial_id:
                mean[9] = 0.
            for j in range(29):
                pop = np.vstack((mean, mean+rng.normal(size=(47,len(mean)))*std)).clip(-20.,20.)
                offset = (0,3,0,-3)[j%4]
                score = trial(batch,play,sim,pop,offset)
                best = np.argsort(-score[0])[:10]
                elite = pop[best]
                mean = .25*mean+.75*elite.mean(0)
                std = np.maximum(.055*scale,.6*elite.std(0)+.4*std)
                traces.append(dict(w=elite[0],offset=offset,score=score[:,best[0]]))
                if j%7==0:
                    print(name,trial_id,j,score[:,best[0]].round(2),pair.cpu(),flush=True)
        pop = np.array([t["w"] for t in traces])
        values = np.mean([trial(batch,play,sim,pop,k) for k in (0,2,-2,-6,6)],axis=0)
        k = int(values[0].argmax())
        print("best",k,values[:,k].round(3))
        sessions.base.write(fitpath(name),dict(selected=k,w=pop[k],stats=values,trace=traces,
                            cpu=pair.cpu(),pins=films.src.pins(paths)))


if __name__=="__main__":
    learn(sys.argv[1])
