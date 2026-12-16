"""CL350. Public estimate reconstruction and matched conditional controls."""
from pathlib import Path
import numpy as np
from . import archive_trials as job
from .archive_trials import memory,NAMES,ROOT,digest,_read,_write


def verify():
    d = memory.report()
    saved = _read(ROOT/'results.json')
    for v in (d,saved):
        v.pop('cpu')
        for rows in v['sessions']:
            for r in rows:
                r.pop('ns')
    assert saved==d
    return d


def summary(rows):
    result = {}
    for j,k in enumerate(NAMES):
        def count(f):
            return sum(bool(r['sides'][j]) for r in rows if f(r))
        y = np.array([bool(r['sides'][j]) for r in rows])
        primary = np.array([bool(r['sides'][0]) for r in rows])
        result[k] = dict(legal=int(y.sum()),target=sum(r['sides'][j]==r['sign'] for r in rows),
               stable=sum(r['stable'][j] for r in rows),hit=sum(r['hit'][j] for r in rows),
               entries=count(lambda r:r['age']==0),second=count(lambda r:r['age']==1),
               later=count(lambda r:r['age']>1),repeat=count(lambda r:r['block']>=3 and r['age']>0),
               saved=int(np.sum(primary&~y)),lost=int(np.sum(y&~primary)))
    return result


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    path = ROOT/'physical.json.gz'
    files = {path,Path(__file__),Path(job.__file__),ROOT/'results.json'}
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    histories = verify()['sessions']
    examples = memory.inputs(files)
    arm,player,shift = body.Arm(),memory.motor.Motor(False),job.motor.job.load_shift()
    groups = [[],[],[]]
    for row in d['rows']:
        j,i = row['order'],row['i']
        assert i==len(groups[j])
        r = histories[j][i]
        launch,h,labels = examples[i]
        assert row['launch']==r['launch']==launch and r['tick']==labels[r['level']][0]
        u = job.commands(player,arm,shift,h,r['sign'],r['theta'])
        np.testing.assert_array_equal(u,np.array(row['unique'])[row['ix']])
        if i==0:
            np.testing.assert_array_equal(u,np.repeat(u[:1],len(u),axis=0))
        assert row['margin'] is None or row['margin']>0
        groups[j].append(dict(row,age=r['age'],block=r['block'],sign=r['sign']))
    assert all(len(g)==28 for g in groups)
    scores = [summary(g) for g in groups]
    joint = summary(groups[0]+groups[1])
    regular = scores[-1]
    tests = dict(replication=all(s['archive']['legal']>max(s['all']['legal'],s['frozen']['legal']) for s in scores[:2]),
            recent=joint['archive']['legal']>max(joint[k]['legal'] for k in ('last','three','limited')),
            recall=joint['archive']['repeat']>joint['limited']['repeat'],
            retention=regular['archive']['legal']>=regular['frozen']['legal']-1)
    ns = [v['ns'] for g in _read(ROOT/'results.json')['sessions'] for v in g]
    return dict(groups=scores,joint=joint,tests=tests,passed=all(tests.values()),
        write_us=(np.percentile(ns,[50,99,100])/1.e3).tolist(),
        min_margin=min(r['margin'] for r in d['rows'] if r['margin'] is not None),
        branches=sum(r['branches'] for r in d['rows']),cpu=d['cpu'],
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'scores.json',d)
    print(d['tests'],d['branches'],d['cpu'],d['min_margin'],d['write_us'])
    for k,v in d['joint'].items():
        print(k,[s[k]['legal'] for s in d['groups']],v)
