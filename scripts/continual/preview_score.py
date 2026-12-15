"""CL126. Recount the timed preview and each policy's displaced wins."""
from pathlib import Path
import numpy as np
from . import preview as job, switched_access_score as base
from .preview import ROOT,ROLES,_read,_write,digest


def load():
    files = {Path(__file__),Path(base.__file__)}
    cpu = dict(cuts=0.,trial=0.)
    rows = []
    for slot in range(4):
        for key in cpu:
            f = ROOT/f'{key}-{slot}.json'
            files.add(f)
            meta = _read(f)
            assert all(digest(k)==h for k,h in meta['pins'].items())
            cpu[key] += meta['cpu']
        with np.load(f.with_suffix('.npz')) as f:
            rows.append(dict(f))
    order = np.argsort(np.concatenate([r['index'] for r in rows]))
    return {k:np.concatenate([r[k] for r in rows])[order] for k in rows[0]},cpu,files


def report():
    d,cpu,files = load()
    np.testing.assert_array_equal(d['index'],np.arange(41))
    count = np.r_[np.arange(21),np.arange(20)]
    np.testing.assert_array_equal(d['count'],count)
    for i,n in enumerate(count):
        if n==0:
            memory = job.Correction()
        raw = job.project(d['packet'][i])
        np.testing.assert_array_equal(raw,d['raw'][i])
        np.testing.assert_array_equal(memory.predict(d['packet'][i],raw),d['adjusted'][i])
        memory.observe(d['packet'][i],raw,d['actual'][i])
    high = d['active'][:,-1]
    assert high.sum()==18
    measures = base.measures({k:d[k].reshape(-1,d[k].shape[-1]) for k in ('approach','exit','tested','survived')})
    wins = {k:v.reshape(len(count),len(ROLES)) for k,v in measures.items()}
    error = np.linalg.norm(d['state'][:,:,:5]-d['targets'][:,None,-1,:],axis=2)
    def summary(mask):
        result = dict(n=int(mask.sum()))
        if (mask&high).any():
            result.update(posture=error[mask&high].mean(0).tolist(),
                  intent=np.linalg.norm(d['targets']-d['targets'][:,[-1]],axis=2)[mask&high].mean(0).tolist())
        result.update(wrong=(d['active'][mask]!=high[mask,None]).sum(0).tolist())
        for k,v in wins.items():
            result[k] = dict(total=v[mask].sum(0).tolist(),
                 gain=[np.flatnonzero(mask&~v[:,0]&r).tolist() for r in v.T],
                 loss=[np.flatnonzero(mask&v[:,0]&~r).tolist() for r in v.T])
        return result
    groups = dict(all=count>=0,first=d['index']<21,second=d['index']>=21,
                  high=high,low=~high,rescues=np.isin(d['index'],[6,23]))
    stats = {k:summary(m) for k,m in groups.items()}
    def advance(j):
        for panel in ('first','second'):
            reliable = stats[panel]['all_nine']['total']
            if reliable[j]<=reliable[0]:
                return False
        legal = stats['all']['legal']['total']
        return legal[j]>=legal[0] and not any(stats['low'][k]['loss'][j] for k in ('legal','all_nine'))
    allowed = [role for j,role in enumerate(ROLES[1:4],1) if advance(j)]
    def better(panel):
        total = stats[panel]['all_nine']['total']
        return total[3]>max(total[1:3])
    return dict(stats=stats,cpu=cpu,calls=int(d['tested'].sum()+2*len(count)*len(ROLES)),
           lead=[int(d['lead'].min()),int(d['lead'].max())],future=advance(4),allowed=allowed,
           online='online' in allowed and better('first') and better('second'),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print({k:v for k,v in out.items() if k not in ('stats','pins')})
    for name,r in out['stats'].items():
        print(name,r['n'],r['wrong'],r['legal']['total'],r['all_nine']['total'],r.get('posture'))
    for k in ('legal','all_nine'):
        print(k,out['stats']['all'][k])
