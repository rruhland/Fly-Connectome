"""CL1376. Train a direct joint function with a scalar response memory."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import speed_loss as study
from .speed_loss import practice

ROOT = Path('artifacts/cl1376_rebound_context')
MODEL = ROOT/'fit.json'
LAWS = dict(lower=-.1,low=-.045,same=0.,middle=.075,higher=.15)
MODES = ('context','shared')
DEFAULT = .62


def readout(model,lesson):
    x = np.clip((lesson-DEFAULT)/.11,-1.,1.)
    return model[...,:44]+x*model[...,44:]


def initial():
    s = json.loads(practice.MODEL.read_text())['models']
    a,b = (np.array(s[k]['w']) for k in ('weak','lively'))
    return np.concatenate([(a+b)*.5,(b-a)*.5])


def example(r,rng):
    row,level,initial,time,update = practice.parent.example(r,rng)
    # New draws do not depend on which training objective sees the lesson.
    target = rng.uniform(.55,.68)
    k = rng.choice(list(LAWS))
    shoulder = rng.choice([0.,0.,.5,1.])
    cue = target+LAWS[k]+rng.normal(0.,.042)
    if rng.random()<.17:
        cue = DEFAULT
    p = row['params'].copy()
    p[109] = target
    if update:
        j,t,ratio = update
        observed = np.clip(ratio+target-level,.46,.80)
        update = j,t+60*r['incoming']*(observed-ratio)/practice.parent.prior.G,observed
    return k,cue,(row,p,initial,time,update,shoulder)


def evaluate(tests,models,examples,context):
    values = np.zeros(len(models))
    counts = np.zeros((len(models),3),int)
    for k,lesson,case in examples:
        w = readout(models,lesson if context else DEFAULT)
        score,n = practice.evaluate(tests[k],w,[case])
        values += score
        counts += n
    return values/len(examples),counts


def train(mode):
    start = process_time()
    rng = np.random.default_rng(1376000)
    rows = practice.parent.prior.practice()
    learn = mode=='context'
    center = initial()
    if not learn:
        center[44:] = 0.
    bank = [center]
    best = center
    scale = np.tile(np.r_[np.full(10,1.7),np.full(30,1.05),1.2,1.,1.,1.1],2)
    with ExitStack() as stack:
        tests = study.plants(stack,LAWS)
        for i in range(44):
            cases = [example(rows[j],rng) for j in rng.choice(len(rows),32,replace=False)]
            w = center+scale*rng.normal(size=(88,len(center)))
            w[0],w[1] = best,center
            if not learn:
                w[:,44:] = 0.
            y,_ = evaluate(tests,w,cases,learn)
            elite = w[np.argsort(-y,kind='stable')[:11]]
            best = elite[0]
            center = .25*center+.75*elite.mean(axis=0)
            scale = np.maximum(.12,.45*scale+.55*elite.std(axis=0))
            bank.extend([center,best])
        rng = np.random.default_rng(1376001)
        y,n = evaluate(tests,np.array(bank),[example(r,rng) for _ in range(6) for r in rows],learn)
        j = int(y.argmax())
    return dict(w=bank[j].tolist(),initial=n[0].tolist(),wins=n[j].tolist(),score=float(y[j]),index=j,
                cpu=process_time()-start)


def main():
    start = process_time()
    src = study.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    with ProcessPoolExecutor(2) as pool:
        models = dict(zip(MODES,pool.map(train,MODES),strict=True))
    models['initial'] = dict(w=initial().tolist())
    d = dict(models=models,training=json.loads(practice.MODEL.read_text())['training'],
             cpu=process_time()-start+sum(models[k]['cpu'] for k in MODES),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    MODEL.write_text(json.dumps(d,allow_nan=False)+'\n')
    print({k:(models[k]['initial'],models[k]['wins'],models[k]['index']) for k in MODES},d['cpu'])


if __name__=='__main__':
    main()
