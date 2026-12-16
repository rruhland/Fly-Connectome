"""CL304. Project public targets from actual separation. No labels enter the fit."""
from pathlib import Path
from time import process_time
import numpy as np
from . import flight_goals as model,exit_audit_score as grader, moving_contact as source
from .moving_contact import base,drop,_read,_write,digest

ROOT = Path('artifacts/cl304_flight_goals')


def learn(exclude,files):
    samples = []
    for _,_,_,p,j,_,_ in drop.optical.windows(files):
        if p['card']['id'] in exclude:
            continue
        credit = p['credit'][j]
        track = [(t,x) for t,x in p['windows'][j].get('outgoing',[])
                 if not credit['legal'] or t<credit['t']]
        pair = model.segment(track)
        if pair is not None:
            samples.append((*pair,credit['legal']))
    coefs = dict(constant='constant',straight=None,gravity='gravity')
    for key in ('learned','shuffle'):
        order = np.arange(len(samples))
        if key=='shuffle':
            np.random.default_rng(304).shuffle(order)
        fit = model.Memory()
        for (x,_,_),i in zip(samples,order,strict=True):
            fit.observe(x,samples[i][1])
            if key=='learned' and fit.n in (1,16):
                coefs[str(fit.n)] = fit.read()
        coefs[key] = fit.read()
    return coefs,dict(count=len(samples),legal=sum(int(s[2]) for s in samples),
                      segments=sum(len(s[0]) for s in samples))


def initial(player,h):
    f = player.observer.predict(*base.motor.cam.features(h['x']))
    path = base.motor.path
    j,_,_ = path.retrieve(player.params,f,np.r_[h['q'][:5],h['ref'][:5]],'metric')
    return path.project(f,player.params['x'][[j],1])[0][0]


def summarize(landings,sign):
    stats = {}
    original = landings['constant']==sign
    for key,side in landings.items():
        hit = side==sign
        stats[key] = dict(target=int(hit.sum()),legal=int(np.count_nonzero(side)),
                          gain=int((hit&~original).sum()),loss=int((~hit&original).sum()))
    return stats


def report():
    start = process_time()
    player = base.motor.Motor(False)
    files = {ROOT/'PROTOCOL.md',Path(__file__),base.motor.BANK}
    files.update(Path(m.__file__) for m in (model,grader,source,drop.optical,base.motor,
                 base.motor.path,base.motor.cam))
    inputs,rows = {},[]
    for slot in range(4):
        t = source.ROOT/f'case-{slot}.json.gz'
        p = grader.ROOT/f'case-{slot}.json.gz'
        files.update((p,t))
        for r in _read(t)['rows']:
            inputs[r['launch']] = initial(player,r['h'])
        rows.extend(r for r in _read(p)['rows'] if r['role']=='all' and r['hit'])
    assert len(inputs)==12 and len(rows)==84
    coefs,practice = learn(set(inputs),files)
    queries = []
    for i,x in inputs.items():
        for s in (-1,1):
            queries.append(dict(launch=i,sign=s,position=x.tolist(),
                       goals={k:model.goal(x,s,c).tolist() for k,c in coefs.items()}))
    def targets(group):
        signs = np.array([r['sign'] for r in group])
        p = np.array([r['exit'][5:8] for r in group])
        choices = {k:np.stack([model.goal(inputs[r['launch']],r['sign'],c) for r in group])
                   for k,c in coefs.items()}
        choices['informed'] = np.stack([model.goal(x,s,coefs['learned']) for x,s in zip(p,signs,strict=True)])
        return summarize({k:grader.flight(p,v) for k,v in choices.items()},signs)
    total = targets(rows)
    panels = [targets([r for r in rows if r['panel']==p]) for p in range(3)]
    passed = total['learned']['target']>=total['constant']['target']+12 and all(
        p['learned']['target']>p['constant']['target'] for p in panels) and (
        total['learned']['target']>total['shuffle']['target'])
    return dict(stats=total,panels=panels,queries=queries,practice=practice,passed=passed,
        better=total['learned']['target']>total['gravity']['target'],
        coef=coefs['learned'].tolist(),cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    result = report()
    _write(ROOT/'results.json',result)
    print(result['cpu'],result['practice'],result['passed'],result['better'])
    for k,v in result['stats'].items():
        print(k,v,[p[k]['target'] for p in result['panels']])
