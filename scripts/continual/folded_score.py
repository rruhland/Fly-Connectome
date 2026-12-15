"""CL188. Check geometric bounds, teacher recall and known native contacts."""
from pathlib import Path
import numpy as np
from . import folded_reach as study,drive_budget_score as earlier
from .folded_reach import ROOT,base,trial,CONTACT,_read,_write,digest


def load(files):
    rows,paths = {},{}
    cpu = 0.
    for slot in range(4):
        dest = ROOT/f'flight-{slot}.npz'
        meta = dest.with_suffix('.json')
        files.update((dest,meta))
        log = _read(meta)
        assert all(digest(k)==v for k,v in log['pins'].items())
        with np.load(dest) as f:
            if not slot:
                coef,limits = f['coef'],f['limits']
                box = study.Bound(coef,limits)
            np.testing.assert_array_equal(coef,f['coef'])
            np.testing.assert_array_equal(limits,f['limits'])
            for row in log['rows']:
                i = row['index']
                paths[i] = path = f[str(i)]
                sel = (path[:,0]*60>=3)&(path[:,0]*60<=32)&(path[:,2]>=-1.82)
                assert abs(row['bound']-box.distance(path[sel,1:4]))<1e-12
                assert abs(row['wide']-box.distance(path[:,1:4]))<1e-12
                for k in ('stock','focused'):
                    assert row['bound']<=row[k]['center']+1e-10
                assert i not in rows
                rows[i] = row
        cpu += log['cpu']
    return rows,paths,limits,coef,cpu


def summary(rows,ids):
    stats = {}
    for k in ('stock','focused'):
        tests = [rows[i][k] for i in ids]
        stats[k] = dict(center=sum(v['center']<=CONTACT for v in tests),
                     closest_mm=[round(float(v['center']*1000),2) for v in tests],
                     **{name:[v[name] for v in tests] for name in ('face','drive','travel')})
    return dict(ids=ids,bound_mm=[round(rows[i]['bound']*1000,2) for i in ids],
                wide_mm=[round(rows[i]['wide']*1000,2) for i in ids],**stats)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(study.__file__),Path(body.__file__),body.MODEL}
    rows,paths,limits,coef,cpu = load(files)
    d,b,*_ = trial.archives()
    ids = study.roster(b)
    assert sorted(rows)==sorted(ids)
    hard = list(base.learned.early.INDEX[:-1])
    other = [i for i in ids[:14] if i not in hard and i!=17]
    arm = body.Arm()
    arm.coef[:3,0] += study.stand.DELTA
    np.testing.assert_array_equal(coef,arm.coef)
    wins = ids[14:]
    contact = b['approach'][wins,0]
    assert np.all(contact[:,18]==1)
    pose = arm.pose(contact[:,10:15])
    error = np.linalg.norm(pose[:,:3]-contact[:,4:7],axis=1)
    folded = study.folded(contact[:,10:15],contact[:,4:7],coef[:3,0])
    target,old,_,from_old = earlier.load()
    files.update(from_old)
    index = b['index'][17]
    assert old['launch'][index]==rows[17]['launch']
    witness = target['target'][(target['index']==index)&(target['role']==1)&target['outcome'].all(1)]
    assert len(witness)==1
    positive = dict(motion=witness[0,7:12].tolist(),folded=bool(study.folded(witness[:,7:12],
                    witness[:,12:15],coef[:3,0])[0]),gap=float(np.linalg.norm(witness[0,1:4]-witness[0,12:15])))
    result = {k:summary(rows,v) for k,v in (('hard',hard),('other',other),('check',[17]),('wins',wins))}
    return dict(**result,cpu=cpu,control=positive,observed_folded=int(folded.sum()),
                center_error_mm=np.percentile(error*1000,[50,90,100]).tolist(),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['observed_folded'],r['center_error_mm'],r['control'])
    print(r['hard'])
    for k in ('wins','other','check'):
        print(k,[[r[k][m]['center']]+[sum(v>0 for v in r[k][m][n]) for n in ('face','drive','travel')]
                 for m in ('stock','focused')])
