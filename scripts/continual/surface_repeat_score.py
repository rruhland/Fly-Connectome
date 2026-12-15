"""CL263. Check score and update order across a surface switch."""
from pathlib import Path
import numpy as np
from . import surface_score as old,surface_replay as replay
from .surface_replay import ROOT,MODES,_read,_write,digest,motor


def report():
    from scripts.experimental import tt1065_rotary_transfer as bodymap
    pair = ROOT/'paired.json'
    data = _read(pair)
    files = {Path(__file__),Path(old.__file__),Path(replay.__file__),pair}
    assert all(digest(f)==h for f,h in data['pins'].items())
    assert tuple(data['roles'])==old.ROLES and tuple(data['regular_extra'])==replay.EXTRA
    groups = data['groups']
    assert len(set(r['launch'] for r in groups['muted']))==12
    assert [r['launch'] for r in groups['regular']]==[r['launch'] for r in groups['muted']]
    counters = {name:0 for name in MODES}
    for name,key,p,r,record,u in replay.decisions(motor.Motor(False),bodymap.Arm(),files):
        stored = groups[name][counters[name]]
        assert record=={k:stored[k] for k in record}
        assert r['won']==stored['award'][0][0] and r['hit']==stored['hit'][0]
        if name=='regular':
            assert p['credit'][1]['legal']==stored['award'][1][0]
        counters[name] += 1
    assert list(counters.values())==[12,12]
    muted = old.panel(groups['muted'])
    z = muted['scores']
    advance = (z['online']['legal']>=2+max(z[k]['legal'] for k in ('reset','always'))
               and z['online']['stable']>=z['reset']['stable']
               and z['online']['legal']>=max(z[k]['legal'] for k in ('last','average')))
    rows = groups['regular']
    y = np.array([r['award'] for r in rows])
    scores = {}
    for i,k in enumerate(old.ROLES+replay.EXTRA):
        a = y[:,i,0]
        diff = a.astype(int)-y[:,1,0]
        scores[k] = dict(legal=int(a.sum()),stable=int(y[:,i].all(1).sum()),
            active=sum(r['active'][i] for r in rows),first=int(a[0]),five=int(a[:5].sum()),
            saved=int((diff>0).sum()),lost=int((diff<0).sum()),history=a.astype(int).tolist())
    retained = all(scores['online'][k]>=scores['reset'][k] for k in ('legal','stable'))
    return dict(muted=muted,regular=scores,advance=advance,retained=retained,
              branches=sum(r['branches'] for v in groups.values() for r in v),
              cpu=data['cpu']+sum(_read(ROOT/f'{name}.json')['cpu'] for name in MODES),
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['advance'],d['retained'],d['cpu'],d['branches'])
    for k,v in d['muted']['scores'].items():
        print(k,*v.values())
    for k in ('online','reset','restart','freeze'):
        print(k,d['regular'][k])
