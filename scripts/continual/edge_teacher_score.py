"""CL565. Reconstruct each proposed search step and selected movement."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import edge_teacher as job
from .edge_teacher import digest,worker,cuts,ROOT,ROLES


def trace(row,role,u):
    data = row[role]
    rounds = iter(data['rounds'])
    def branch(batch,dz):
        nonlocal current
        if dz==0:
            if len(batch)>1:
                current = next(rounds)
                expected = job.movements(u,row['clock'],np.array(row['stride']),np.array(current['x']))
                np.testing.assert_array_equal(batch,expected)
            else:
                current = None
        if current is None:
            return dict(legal=[data['confirm'][job.CHECKS.index(dz)]]),None
        return current,job.DEPTHS.index(dz)
    def read(r,j,plane):
        assert plane==(role=='plane')
        return tuple(np.array(r[k])[:,j] for k in ('error','hit','legal','cost'))
    current = None
    from unittest.mock import patch
    with patch.object(job,'observe',read):
        proof = job.search(branch,u,row['clock'],np.array(row['stride']),role)
    assert proof==data and next(rounds,None) is None
    legal = np.vstack([r['legal'] for r in data['rounds']])
    hit = np.vstack([r['hit'] for r in data['rounds']])
    assert not (legal&~hit).any()
    assert not legal[0,0]
    return dict(stable=data['stable'],legal=legal.sum(0).tolist(),hit=hit.sum(0).tolist(),
                confirm=data.get('confirm',[]),verified=bool(data['stable'] and all(data['confirm'])))


def report():
    start = process_time()
    sys.setrecursionlimit(6000)
    old = job.lab.ROOT/'results.json'
    files = {Path(__file__),Path(job.__file__),old}
    train = worker.training(files)
    previous = {r['id']:r for r in worker._read(old)['rows']}
    cpu = 0.
    rows = []
    for i in range(4):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        row, = d['rows']
        (_,p,t,leg,r,_), = [c for c in cuts.cases(i,files) if c[1]['card']['id']==row['id'] and c[3]==row['leg']]
        assert leg==p['offers']-1 and r['clock']==row['clock']
        assert all(row[role]["rounds"][0]["hit"][0][0] for role in ROLES)
        u = cuts.command(train,p,t,r)
        item = dict(id=row['id'],old=previous[row['id']]['common'])
        item.update({role:trace(row,role,u) for role in ROLES})
        print(row['id'],[(role,item[role]['stable'],item[role]['verified']) for role in ROLES])
        rows.append(item)
    assert tuple(r['id'] for r in rows)==job.TARGETS
    stable = {k:sum(r[k]['stable']>0 for r in rows) for k in ROLES}
    repeat = {k:sum(r[k]['verified'] for r in rows) for k in ROLES}
    passed = repeat['disk']>=3 and stable['disk']>max(stable['plane'],stable['nominal'])
    cpu += process_time()-start
    print(stable,repeat,passed,cpu)
    worker._write(ROOT/'results.json',dict(rows=rows,stable=stable,repeat=repeat,passed=passed,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
