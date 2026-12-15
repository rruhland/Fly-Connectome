"""CL150. Recount each changed movement on original TT2260 earned replies."""
from pathlib import Path
import numpy as np
from . import upright as job
from .upright import ROOT,ROLES,_read,_write,digest,grid,active


def load():
    p,_,files = grid.load()
    files.update([Path(__file__),Path(job.__file__)])
    rows = []
    cpu = np.zeros(2)
    for slot in range(4):
        for j,stem in enumerate(('cuts','trial')):
            path = ROOT/f'{stem}-{slot}.npz'
            meta = path.with_suffix('.json')
            files.update([path,meta])
            stamp = _read(meta)
            assert all(digest(k)==v for k,v in stamp['pins'].items())
            cpu[j] += stamp['cpu']
        with np.load(path) as f:
            rows.append(dict(f))
    data = {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}
    order = np.argsort(data['index'])
    d = {k:v[order] for k,v in data.items()}
    ids = d['index']
    np.testing.assert_array_equal(ids,np.flatnonzero(p['index'][:,-1]>0))
    np.testing.assert_array_equal(d['start_pad'],ids==11)
    np.testing.assert_array_equal(d['outcome'][:,0,0],p['outcome'][ids,0,0])
    np.testing.assert_array_equal(d['forecast'],p['forecast'][ids])
    return d,p['index'][ids,0],cpu.tolist(),files


def group(d,take):
    a = d['approach'][take]
    hit = a[:,:,18]==1
    legal = d['outcome'][take,:,0]
    stable = d['outcome'][take].all(2)
    active_now = np.array(list(map(active,d['forecast'][take])))
    early = np.array(list(map(active,d['early'][take])))
    changed = (abs(d['u'][take]-d['u'][take,:1])>1.e-9).any((2,3))
    assert not changed[~(early|active_now)].any()
    assert not changed[~active_now,1:5].any()
    assert not changed[~early&~active_now,5:9].any()
    def delta(y,j):
        s,z = y[:,0],y[:,j]
        return [int(v.sum()) for v in (z,z&~s,s&~z)]
    roles = {}
    for j,role in enumerate(ROLES):
        gap = d['pre'][take,j,:3]-a[:,j,4:7]
        normal = a[:,j,7:10]*np.sign(a[:,j,8:9])
        speed = np.sum(normal*d['pre'][take,j,6:9],axis=1)
        def med(x):
            return float(np.median(x[active_now]))
        roles[role] = dict(hit=delta(hit,j),legal=delta(legal,j),stable=delta(stable,j),
                    changed=int(changed[:,j].sum()),outside=int(changed[~active_now,j].sum()),
                    distance=med(np.linalg.norm(gap,axis=1)*1000),z=med(gap[:,2]*1000),drive=med(speed),
                    saved=d['index'][take][stable[:,j]&~stable[:,0]].tolist())
    return dict(n=int(take.sum()),active=d['index'][take][active_now].tolist(),
                early=d['index'][take][early].tolist(),roles=roles)


def report():
    d,panels,cpu,files = load()
    stats = [group(d,panels==j) for j in (0,1)]
    def passed(role):
        return all(p['roles'][role][k][1]>p['roles'][role][k][2] for k in ('legal','stable') for p in stats)
    return dict(cpu=cpu,calls=int(d['calls'].sum()),panels=stats,
                advance=[r for r in ROLES[1:] if not r.startswith('future') and passed(r)],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['calls'],out['advance'])
    for p in out['panels']:
        print(p['active'],p['early'])
        for k,r in p['roles'].items():
            print(k,*[r[j] for j in ('hit','legal','stable','outside')],*[round(r[j],2) for j in ('distance','z','drive')])
