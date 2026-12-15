"""CL166. Only this evaluation has contact and separation labels."""
from pathlib import Path
import numpy as np
from . import impact_readout as job
from .impact_readout import ROOT,DATA,ARCHIVES,_read,_write,digest


def load():
    meta = ROOT/'checks.json'
    record = _read(meta)
    assert all(digest(k)==v for k,v in record['pins'].items())
    with np.load(DATA) as f:
        d = dict(f)
    for a in range(5):
        assert set(d['launch'][d['a']==a]).isdisjoint(d['launch'][d['a']>a])
    assert (d['first']&(d['a']==0)).sum()==80
    return d,record['cpu'],[Path(__file__),Path(job.__file__),meta,DATA]


def truth(d):
    paid,hit,vel = [],[],[]
    for i,(a,b,s,p,k,first,r) in enumerate(job.windows(set())):
        assert d['launch'][i]==p['card']['id'] and d['leg'][i]==k
        assert d['a'][i]==a and d['won'][i]==p['credit'][k]['legal']
        contact = p['placements']['delivered'][k].get('near_contact')
        e = None
        if contact:
            e = next((e for e in p['events'] if e.get('collider')=='learner_racket'
                      and e['kind']=='separation' and e['time']>=contact['time']),None)
        paid.append(bool(p['credit'][k]['legal']))
        hit.append(bool(contact))
        vel.append(e['velocity'] if e else [np.nan]*3)
    return np.array(hit),np.array(vel)


def percentile(x):
    return np.percentile(x,[50,90]).tolist() if len(x) else None


def measure(d,hit,vel,ix):
    seen = np.isfinite(d['target']).all(2)
    known = np.isfinite(vel).all(1)
    common = ix&known&seen.all(1)
    cols = (ix&d['won'],ix&~d['won']&hit,ix&~hit)
    def coverage(mask):
        return [int(mask.sum()),int((mask&known).sum()),*seen[mask,:2].sum(0).tolist(),
                int((mask&d['entered']).sum())]
    error = np.linalg.norm(d['target']-vel[:,None],axis=-1)
    return dict(n=int(ix.sum()),first=int(d['first'][ix].sum()),earned=int((d['leg'][ix]>0).sum()),
                legal=coverage(cols[0]),fault=coverage(cols[1]),miss=coverage(cols[2]),
                backward=int((ix&known&(vel[:,1]<=.85)).sum()),
                stale=int((ix&((d['delay'][:,1]>.40)|(d['delay'][:,1]<=0))).sum()),
                visible=int((ix&known&seen[:,1]).sum()),common=int(common.sum()),
                errors=[percentile(v) for v in error[common].T],
                fifth=percentile(error[ix&known&seen[:,1],1]))


def report():
    d,cpu,files = load()
    hit,vel = truth(d)
    orig,_,_ = job.grid.load()
    stock = d['a']==0
    np.testing.assert_array_equal(orig['approach'][:,0,18]==1,hit[stock])
    n = orig['approach'][:,0,7:10]
    n *= np.sign(n[:,1:2])
    v = orig['pre'][:,0]
    surface = (d['n'][stock]*d['velocity'][stock]).sum(1)-(n*v[:,6:9]).sum(1)
    inc = np.linalg.norm(d['incoming'][stock]-v[:,3:6],axis=1)
    base = hit[stock]&np.isfinite(surface)&np.isfinite(inc)
    calibration = dict(n=int(base.sum()),incoming=percentile(inc[base]),normal=percentile(abs(surface[base])))
    masks = dict(practice=stock&d['first'],earned=stock&(d['leg']>0))
    masks.update({name:d['a']==a for a,name in enumerate(ARCHIVES) if a})
    groups = {k:measure(d,hit,vel,m) for k,m in masks.items()}
    groups['all'] = measure(d,hit,vel,d['a']>=0)
    details = {f'{name}_{b}':measure(d,hit,vel,masks[name]&(d['b']==b))
               for name in ('later','sweep') for b in (0,1)}
    details['continuation'] = measure(d,hit,vel,(d['leg']==0)&~d['first'])
    for j in range(3):
        details[f'stroke_{j}'] = measure(d,hit,vel,(d['a']==2)&(d['action']==j))
    err = [k[0] for k in groups['all']['errors']]
    passed = all(g['visible']>=12 and g['fifth'][0]<.35 for g in groups.values()) and err[1]<min(err[0],err[2])
    return dict(cpu=cpu,groups=groups,details=details,calibration=calibration,passed=passed,
              pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['calibration'],r['cpu'])
    for k,v in r['groups'].items():
        print(k,v['n'],v['legal'],v['fault'],v['miss'],v['backward'],v['visible'],np.round(v['errors'],3))
