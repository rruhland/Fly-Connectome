"""CL1841. Counterbalanced practice, earlier commanded motion as the lesson."""
from pathlib import Path
import json
import numpy as np

from . import kernel_recall_film as test, kernel_drive as motor
from .kernel_recall_film import pair, score, recall, action
from .arm_kernel_action import rates
from .time_sense_fit import data,fitness,common,cpu,pins

ROOT = Path('artifacts/cl1841_kernel_drive')
FIT = ROOT/'fit.json'


def inputs():
    return set(test.inputs())|rates.inputs()|{ROOT/'PROTOCOL.md',Path(__file__),
                Path(motor.__file__),Path(test.__file__),test.ROOT/'results.json.gz'}


def practice(files,play,sim):
    for panel in data.FIRST:
        samples = list(data.examples(panel,files))
        for i,(f,r,_) in enumerate(samples):
            if panel==1771:
                donor = samples[i^1][1]
            else:
                tag = 'cell' if panel==1765 else 'active'
                p = data.records.SOURCES[panel]/f'{tag}-{i}.json.gz'
                files.add(p)
                donor, = pair.read(p)
            assert r['prefix']==donor['prefix'] and r['local_body']==donor['local_body']
            e = data.prepare(panel,f,r)
            data.verify(e,r,play,sim)
            if not e['frames']:
                continue
            a = e['state']
            earlier = recall.record(a,score.move(donor))
            b,mass = recall.recall(a,[earlier])
            if not mass.sum():
                continue
            rates.features(e)
            e.update(basis=motor.basis(e['frames']),context=motor.difference(a,b),
                     mass=mass.sum(),tag=[panel,i,r['seed'],donor['seed']])
            yield e


def evaluate(batch,w,play,sim,constant):
    raw,counts = [],[]
    for e in batch:
        z = np.zeros_like(e['context']) if constant else e['context']
        if constant:
            z[:,0] = e['mass']
        x = motor.values(e['landing'],e['basis'],z,w)
        u,q = play(e['p'][0],e,x,np.repeat(e['state'][None],len(w),axis=0))
        common.validate(e,u)
        h = np.stack([sim(p,u,e['setup']) for p in e['times']])
        value,n = fitness.reward(h,e['deadline'])
        cost,turn,issued,_ = common.base.motion.motion(e,q,u)
        total = .47*cost+.024*turn+.012*issued
        raw.append(value-(total-total[0]))
        counts.append(n)
    return np.mean(raw,axis=0)-.0003*np.mean(w*w,axis=(1,2,3)),np.sum(counts,axis=0)


def train(batch,play,sim,constant):
    rng = np.random.default_rng(184101)
    best = mean = np.zeros(motor.SHAPE)
    scale = np.full(motor.SHAPE,1.7)
    log = []
    for j in range(24):
        perturb = scale*(rng.normal(size=(16,*motor.SHAPE))+.45*rng.normal(size=(16,5,1,4)))
        w = np.concatenate(([np.zeros_like(best),best,mean],mean+perturb,mean-perturb)).clip(-9.,9.)
        if constant:
            w[:,:,:,1:] = 0.
        score,n = evaluate(batch,w,play,sim,constant)
        rank = np.argsort(-score,kind='stable')
        elite = w[rank[:6]]
        best = w[rank[0]]
        mean = .3*mean+.7*elite.mean(0)
        scale = np.maximum(.08,.42*scale+.58*elite.std(0))
        log.append(dict(index=j,ordinary=int(n[0]),n=int(n[rank[0]]),score=float(score[rank[0]])))
        if j%4==0 or j==23:
            print(constant,log[-1],cpu(),flush=True)
    return dict(weights=best,log=log)


def main():
    files = inputs()
    with pair.runtime() as (play,sim):
        batch = list(practice(files,play,sim))
        print(len(batch),'training contacts',cpu(),flush=True)
        outputs = {k:train(batch,play,sim,k=='constant') for k in ('full','constant')}
    with FIT.open('x') as f:
        json.dump(dict(**outputs,cases=[e['tag'] for e in batch],cpu=cpu(),pins=pins(files)),
                  f,allow_nan=False,default=lambda v:v.tolist())
        f.write('\n')


if __name__=='__main__':
    main()
