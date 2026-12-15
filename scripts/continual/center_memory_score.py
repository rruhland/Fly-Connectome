"""CL202. Evaluate learning on fixed public histories, no decision access to grading."""
from pathlib import Path
from time import process_time
import numpy as np
from . import center_memory as skill,center_capture as capture,cue_memory
from .center_capture import ROOT,DATA,load,impact,digest,_read,_write

MODES = ('reward','binary','distance','frozen','online','reset','cold','wins','faults')


def matched(a,b):
    return dict(count=int(a.sum()),gain=int((a&~b).sum()),loss=int((~a&b).sum()))


def play(f,offset,y,launch,practice,ix,mode):
    train = practice if mode!='cold' else practice[:0]
    model = skill.Player(f[train],offset[train],y[train,:,0],mode)
    picks,probes = [],[]
    for j,i in enumerate(ix):
        if mode=='reset' and j and launch[i]!=launch[ix[j-1]]:
            model.reset()
        action = model.predict(f[i:i+1])[0][0]
        picks.append(action)
        won = y[i,action,0]
        probe = j+1<len(ix) and mode=='online'
        if probe:
            h = ix[j+1]
            before = model.predict(f[h:h+1])[0][0]
        model.update(f[i],action,won,offset[i,action])
        if probe:
            after = model.predict(f[h:h+1])[0][0]
            probes.append([bool(won),bool(launch[h]!=launch[i]),bool(after!=before),
                           int(y[h,after,0])-int(y[h,before,0])])
    revisit = model.predict(f[practice])[0]
    return y[ix,picks],y[practice,revisit,0],np.array(picks).tolist(),probes


def score(f,offset,y,launch,practice,ix,truth):
    m = skill.Player(f[practice],offset[practice],y[practice,:,0],'frozen')
    _,distance,close,binary = m.predict(f[ix])
    inside = truth['hit'][ix]&(truth['radius'][ix]<.070)
    def mse(p):
        return float(((p-inside)**2).mean())
    actual = truth['distance'][ix]
    def error(r):
        return np.percentile(1000*abs(actual-r),[50,90]).tolist()
    sensor = dict(n=inside.size,inside=int(inside.sum()),binary=mse(binary),vector=mse(close),
                  measured_mm=error(np.linalg.norm(offset[ix],axis=2)),predicted_mm=error(distance))
    rows = {role:play(f,offset,y,launch,practice,ix,role) for role in MODES}
    frozen,retained,_,_ = rows['frozen']
    result = {}
    for role,(paid,old,picks,probes) in rows.items():
        result[role] = dict(nominal=matched(paid[:,0],frozen[:,0]),
                            stable=matched(paid.all(1),frozen.all(1)),
                            retention=matched(old,retained),choices=picks,probes=probes,
                            first_five=int(paid[:5,0].sum()))
    v = result['online']
    passed = all(v['nominal']['count']>result[role]['nominal']['count'] for role in ('reward','frozen'))
    passed &= v['nominal']['loss']<=1 and v['retention']['loss']<=1 and v['stable']['count']>=frozen.all(1).sum()
    return dict(n=len(ix),sensor=sensor,results=result,passed=bool(passed),
                keep=sensor['vector']<=.9*sensor['binary'])


def report():
    start = process_time()
    d,b,m,files = load()
    meta = ROOT/'checks.json'
    checks = _read(meta)
    assert all(digest(k)==v for k,v in checks['pins'].items())
    with np.load(DATA) as z:
        offset = np.stack(list(map(skill.observed,z['pose'],z['forecast'],z['tick'])))
    assert np.isfinite(offset).all()
    truth = impact.measurements(m)
    truth['distance'] = impact.norm(m['pre'][...,:3]-m['approach'][...,4:7])
    practice = np.flatnonzero(d['panel']==0)
    panels = []
    for g in range(2):
        ix = np.flatnonzero((d['panel']==1)&(b['group']==g))
        assert not set(b['launch'][ix])&set(b['launch'][practice])
        panels.append(score(b['estimate'],offset,m['outcome'],b['launch'],practice,ix,truth))
    files.update([Path(__file__),meta,DATA])
    files.update(Path(o.__file__) for o in (skill,skill.reward,skill.gap,cue_memory,capture))
    return dict(panels=panels,advance=all(p['passed'] for p in panels),keep=all(p['keep'] for p in panels),
                cpu=checks['cpu']+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['keep'],r['cpu'])
    for p in r['panels']:
        print(p['sensor'])
        for k,v in p['results'].items():
            print(k,v['nominal'],v['stable'],v['retention'],v['first_five'],[w for w in v['probes'] if w[2]])
