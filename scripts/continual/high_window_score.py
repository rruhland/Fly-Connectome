"""CL125. Keep unavailable arrivals in the timing and reach audit."""
from pathlib import Path
import numpy as np
from . import high_window as w, switched_access_score as prior
from .high_window import ROOT,_read,_write,digest

MISSED = (0,6,18,23,28,30)
BOUND = float(np.hypot(.076,.006)+.020)


def load():
    files = {Path(__file__),Path(prior.__file__)}
    cpu = dict(cuts=0.,trial=0.)
    rows,records = [],[]
    for slot in range(4):
        for stem in cpu:
            f = ROOT/f'{stem}-{slot}.json'
            files.add(f)
            spec = _read(f)
            assert all(digest(k)==v for k,v in spec['pins'].items())
            cpu[stem] += spec['cpu']
            records.extend(spec.get('proofs',[]))
        with np.load(f.with_suffix('.npz')) as t:
            rows.append(dict(t))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},records,cpu,files


def group(d,records,mask):
    role,index = d['role'],d['index']
    use = mask&(role==0)
    ids = index[use].tolist()
    count = d['counts'][use]
    proofs = [r for r in records if r['index'][0] in ids and r['proof']]
    row = dict(n=len(ids),stages=(count[:,:5]>0).sum(0).tolist(),
               sampled=int((count[:,5:].sum(1)>0).sum()),trials=int((mask&(role==2)).sum()),
               proof=len(proofs),within={key:sorted(r['index'][0] for r in proofs if r[key]<=BOUND)
                   for key in ('stock_point','stand_point','stock_nearest','stand_nearest')})
    for name,win in prior.measures(d).items():
        options = [set(index[mask&(role==k)&win].tolist()) for k in range(5)]
        combined = [set.union(*options[:k]) for k in (3,4,5)]
        same = [win[mask&(role==k)] for k in (2,3,4)]
        row[name] = dict(individual=list(map(len,options)),union=list(map(len,combined)),
             usual=sorted(combined[0]),new12=sorted(combined[1]-combined[0]),
             new20=sorted(combined[2]-combined[1]),missing=sorted(set(ids)-combined[2]),
             matched=[[int(s.sum()),int((s&~same[0]).sum()),int((~s&same[0]).sum())] for s in same])
    return row


def score(d,records):
    role,index = d['role'],d['index']
    assert np.isin(role,range(5)).all()
    assert len(records)==len(set(index))==len(index[role==0])==18
    np.testing.assert_array_equal(index[role==0],[r['index'][0] for r in records])
    np.testing.assert_array_equal(index[role==0],index[role==1])
    for key in ('index','target','rate'):
        for k in (3,4):
            np.testing.assert_array_equal(d[key][role==2],d[key][role==k])
    assert (d['counts'][:,5:]<=16).all()
    assert set(MISSED)<=set(index)
    groups = dict(all=role>=0,first=index<21,second=index>=21,missed=np.isin(index,MISSED))
    stats = {k:group(d,records,v) for k,v in groups.items()}
    hard = stats['missed']
    def adds(key):
        n = hard[key]['union']
        return n[-1]-n[0]
    advance = adds('legal')>=2 and adds('all_nine')>=1
    return dict(stats=stats,advance=advance,pursue20=advance and bool(hard['legal']['new20']),
                bound=BOUND,calls=int(d['tested'].sum()),commands=len(role))


def report():
    d,records,cpu,files = load()
    return dict(**score(d,records),cpu=cpu,
           pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['calls'],out['commands'],out['advance'],out['pursue20'])
    for k,v in out['stats'].items():
        print(k,v['n'],v['stages'],v['sampled'],v['trials'])
        print(v['within'])
        for name in ('contact','legal','all_nine'):
            print(name,v[name])
