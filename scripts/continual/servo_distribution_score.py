"""CL1406. Prequential scoring of movement and abrupt turns."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import servo_distribution as method, strike_forecast_error as source
from .servo_distribution import STEP

ROOT = Path('artifacts/cl1406_servo_distribution')
MODES = ('point','pooled','local','similar')


def replay(model,key,tape):
    model.reset()
    prior = None
    for i,(_,u,q) in enumerate(tape):
        if i and 'local' in prior:
            actual = np.subtract(q,last)/STEP
            for j,prev in enumerate(prior['velocity']):
                value = actual[j]
                y = prior['point'][j]
                event = bool(value*prev<0 and abs(round(value))>=2)
                called = float(y*prev<0 and abs(y)>=2)
                yield dict(id=key,t=i,axis=j,held=bool(held),eligible=abs(round(prev))>=2,actual=event,
                           previous=float(prev),change=float(value),point=[float(y),None,None,called],
                           **{k:prior[k][:,j].tolist() for k in MODES[1:]})
        held = not np.any(np.subtract(u,old if i else np.zeros(3)))
        prior = model.tick(u,q)
        old,last = u,q


def summarize(rows):
    out = dict(n=len(rows))
    y = np.array([r['change'] for r in rows])
    e = np.array([r['eligible'] for r in rows],bool)
    a = np.array([r['actual'] for r in rows],bool)
    out.update(eligible=int(e.sum()),events=int((e&a).sum()))
    for k in MODES:
        p,lo,hi,risk = np.array([r[k] for r in rows],float).T
        called = risk>=.5
        s = out[k] = dict(mae=float(abs(y-p).mean()*STEP),correct=int((e&a&called).sum()),
                          false=int((e&~a&called).sum()),
                          brier=float(((a[e]-risk[e])**2).mean()) if e.any() else None)
        if k!='point':
            miss = np.maximum(0.,np.maximum(y-hi,lo-y))
            s.update(coverage=float((miss==0).mean()),width=float((hi-lo).mean()*STEP),
                     score=float((hi-lo+20*miss).mean()*STEP))
    return out


def summary(rows):
    return {name:summarize(group) for name,group in [('all',rows),('early',[r for r in rows if r['t']<=5]),
            ('held',[r for r in rows if r['held']]),('changed',[r for r in rows if not r['held']])] if group}


def main():
    t = process_time()
    logs = source.arm.logs
    src = ROOT.parent/'cl1405_travel_room/results.json'
    archive = ROOT.parent/'cl1314_servo_profile/results.json'
    files = {Path(method.__file__),Path(__file__),ROOT/'PROTOCOL.md',src,archive,
             *[Path(k) for p in (src,archive) for k in json.loads(p.read_text())['pins']]}
    raw = logs.recorded()
    history = list(logs.read(StringIO(raw)))
    sets = {}
    for name,earlier in [('resumed',history[:10]),('table',[])]:
        model = method.Distribution()
        for key,tape in earlier:
            list(replay(model,key,tape))
        rows = [r for key,tape in history[10:] for r in replay(model,key,tape)]
        sets[name] = dict(stats=summary(rows),rows=rows)
    for name in source.run.GROUPS:
        rows = []
        for g in range(4):
            model = method.Distribution()
            with gzip.open(source.run.ROOT/name/'local'/f'part-{g}.json.gz') as f:
                for r in json.load(f)[:8]:
                    tape,_ = source.report.native(source.export.convert(r))
                    if tape:
                        rows.extend(replay(model,r['seed'],tape))
        sets[name] = dict(stats=summary(rows))
    for name,g in sets.items():
        print(name,g['stats']['all'])
    result = dict(sets=sets,cpu=process_time()-t,source=logs.SOURCE,digest=sha256(raw.encode()).hexdigest(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
