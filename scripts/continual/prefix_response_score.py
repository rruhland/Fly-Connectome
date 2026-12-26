"""CL1247. Can a short prefix identify the arm on recorded movements?"""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import subprocess
import numpy as np

from . import prefix_response as learner,opening_replay as opening,setup_match as match,cross_axis
from .opening_replay import arm,LEVER
from .cross_axis import STEP

ROOT = Path('artifacts/cl1247_first_motion')
PLANT = Path(__file__).with_name('recall_plant.cjs')


def quantize(x):
    return STEP*np.floor(x/STEP+.5)


def simulated(samples,alternate):
    commands = [np.pad(quantize(u),((0,0),(1,1))).tolist() for _,u,q in samples]
    text = '\n'.join(map(json.dumps,commands))+'\n'
    out = subprocess.check_output(['node',str(PLANT),'alternate' if alternate else 'original'],input=text,text=True)
    for (key,u,_),line in zip(samples,out.splitlines(),strict=True):
        yield key,quantize(u),{k:quantize(np.array(q)[:,1:4]) for k,q in json.loads(line).items()}


def grade(u,q,bank,covariance,n):
    weights,decision = learner.learn(u[:n+1],q[:n+1],bank,covariance)
    def errors(w):
        forecast = np.vstack((np.zeros(3),opening.trajectory(u[:-1],w)))
        e = (forecast-q)[n:]
        delta = e[3:]-e[:-3]
        assert len(delta)>0
        return dict(mae=float(np.abs(delta).mean()),lift=float(np.abs(delta@LEVER).mean()))
    return dict(decision=decision,loss={k:errors(v) for k,v in weights.items()})


def assess(rows,expected):
    choices = [r['decision']['expanded'] for r in rows.values()]
    joint = {}
    for k in next(iter(rows.values()))['loss']:
        joint[k] = {field:float(np.mean([r['loss'][k][field] for r in rows.values()])) for field in ('mae','lift')}
        for baseline in ('personal','table'):
            gain = [r['loss'][baseline]['mae']-r['loss'][k]['mae'] for r in rows.values()]
            joint[k][baseline] = dict(outside=(sum(gain)-max(gain))/(len(gain)-1),wins=sum(v>0 for v in gain))
    return dict(choices=choices,correct=choices.count(expected),stats=joint)


def main():
    start = process_time()
    raw = arm.logs.recorded()
    records = list(arm.logs.read(StringIO(raw)))
    table = json.loads(arm.PRIOR.read_text())['broad']
    fit = arm.Profile()
    for key,tape in records[:10]:
        fit.follow(tape)
    bank = match.choices(table['mean'],fit.model.w)
    samples = [(k,np.array([u for _,u,q in tape]),np.array([q for _,u,q in tape])) for k,tape in records[10:]]
    assert [int(k) for k,_,_ in samples]==list(range(51,59))
    sources = {'desk':samples}
    for alt in (False,True):
        for key,u,variants in simulated(samples,alt):
            for sign,q in variants.items():
                tag = ('exchanged_' if alt else 'native_')+sign
                sources.setdefault(tag,[]).append((key,u,q))
    result = {}
    for n in (5,10):
        result[n] = {}
        for name,s in sources.items():
            expected = '102' if name.startswith('exchanged') else 'mean'
            rows = {k:grade(u,q,bank,table['P'],n) for k,u,q in s}
            v = assess(rows,expected)
            result[n][name] = dict(rows=rows,all=v,omit56=assess({k:r for k,r in rows.items() if k!='56'},expected))
            print(n,name,v['correct'],*[round(s['mae'],4) for s in v['stats'].values()])
    parent = Path('artifacts/cl1207_response_spread/results.json')
    files = {ROOT/'PROTOCOL.md',PLANT,arm.PRIOR,Path(__file__),parent,*map(Path,json.loads(parent.read_text())['pins']),
             *[Path(t.__file__) for t in (learner,match,arm,arm.logs,opening,cross_axis)]}
    output = dict(result=result,cpu=process_time()-start,source=arm.logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(output,allow_nan=False)+'\n')
    print(output['cpu'])


if __name__=='__main__':
    main()
