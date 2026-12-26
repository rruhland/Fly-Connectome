"""CL1158. Check held real excursions against current simulated plant orders."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import resource
import subprocess
from time import process_time
import numpy as np

from . import hold_forecast as forecast

ROOT = Path('artifacts/cl1158_hold_reality')
SCRIPT = Path(__file__).with_name('recall_plant.cjs')
STEP = 360/4096


def generate(trials,order):
    commands = [[[0.,*u,0.] for _,u,_ in t] for _,t in trials]
    tape = ''.join(json.dumps(u)+'\n' for u in commands)
    answers = subprocess.check_output(['node',SCRIPT,order],input=tape,text=True)
    return {k:{order+'_'+name:np.asarray(v)[:,1:4] for name,v in json.loads(s).items()}
            for (k,_),s in zip(trials,answers.splitlines(),strict=True)}


def excursion(q,i):
    readings = np.rint(np.array(q[i:i+4])/STEP).astype(int)
    difference = readings[1:]-readings[0]
    return difference[np.abs(difference).argmax(axis=0),np.arange(3)].tolist()


def summarize(rows):
    def score(axis):
        def value(v):
            return max(map(abs,v)) if axis is None else v[axis]
        cases = []
        for r in rows:
            y = value(r['real'])
            sims = list(map(value,r['sim'].values()))
            lo,hi = min(sims),max(sims)
            cases.append(dict(id=r['id'],at=r['at'],obs=y,low=lo,high=hi,gap=max(lo-y,y-hi,0)))
        missed = [c for c in cases if abs(c['obs'])>=3 and
                  (c['obs']>0 and c['high']<3 or c['obs']<0 and c['low']>-3)]
        return dict(total=len(cases),outside=sum(c['gap']>0 for c in cases),
                    over_one=[c for c in cases if c['gap']>1],
                    material=sum(abs(c['obs'])>=3 for c in cases),missed=missed,
                    false=sum(c['low']>=3 or c['high']<=-3 for c in cases if abs(c['obs'])<3))
    return dict(peak=score(None),**{k:score(i) for i,k in enumerate(forecast.AXES)})


def main():
    start = process_time()
    source = ROOT.parent/'cl1156_hold_forecast/results.json'
    study = json.loads(source.read_text())
    data = forecast.recorded()
    assert sha256(data.encode()).hexdigest()==study['digest']
    trials = list(forecast.read(StringIO(data)))[10:]
    sim = [generate(trials,k) for k in ('original','alternate')]
    rows = []
    for k,trace in trials:
        ref = [q for _,_,q in trace]
        for i in range(1,len(trace)-3):
            if len({t[1] for t in trace[i-1:i+3]})!=1:
                continue
            assert any(r['id']==k and r['at']==trace[i][0] for r in study['rows'])
            rows.append(dict(id=k,at=trace[i][0],duration=trace[i+3][0]-trace[i][0],real=excursion(ref,i),
                             sim={name:excursion(q,i) for batch in sim for name,q in batch[k].items()}))
    assert len(rows)==len(study['rows'])
    summary = {k:summarize([r for r in rows if (r['id']=='56')==flag])
               for k,flag in [('other',False),('source',True)]}
    deps = json.loads(subprocess.check_output(['node','-e',
        'require(process.argv[1]);console.log(JSON.stringify(Object.keys(require.cache)))',SCRIPT],text=True))
    files = {source,ROOT/'PROTOCOL.md',Path(__file__),*map(Path,study['pins']),*map(Path,deps)}
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = dict(rows=rows,summary=summary,pins={str(p.resolve().relative_to(Path.cwd())):
                  sha256(p.read_bytes()).hexdigest() for p in files},
                  cpu=process_time()-start+usage.ru_utime+usage.ru_stime)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for name,v in summary.items():
        for k,z in v.items():
            print(name,k,z['total'],z['outside'],len(z['over_one']),z['material'],len(z['missed']),z['false'])
    print(result['cpu'])


if __name__=='__main__':
    main()
