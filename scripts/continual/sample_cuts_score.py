"""CL1063. Check actuator inference, physical movement and paired returns."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from time import process_time
import numpy as np
from . import sample_cuts as run
from .sample_cuts import ROOT,ROLES,K,PITCH,worker,digest,source


def summary(rows):
    scores = {k:dict(legal=sum(r[k]['legal'] for r in rows),
                     gain=mean(r[k]['gain'] for r in rows),motion=mean(r[k]['motion'] for r in rows))
              for k in ROLES}
    contrasts = {}
    for a,b in [('bounce','bank'),('sample','current'),('bounce','sample'),('bounce','wrong')]:
        wins,losses,change = [],[],Counter()
        for r in rows:
            delta = int(r[a]['legal'])-int(r[b]['legal'])
            change[r['game']] += delta
            if delta:
                (wins if delta>0 else losses).append([r['game'],r['id'],r['leg']])
        omit = sum(change.values())-max(0,max(change.values()))
        passed = omit>0 and all(scores[a][f]<scores[b][f] for f in ('gain','motion'))
        contrasts[a+'-'+b] = dict(wins=wins,losses=losses,omit=omit,passed=passed)
    return dict(scores=scores,contrasts=contrasts)


def main():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md'}
    limits = source.engine.motor.Motor(False).limits
    rows,cpu = [],0.
    for slot in range(4):
        new = run.build(slot,files)
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        cpu += d['cpu']
        assert all(digest(f)==v for f,v in d['pins'].items())
        files.update(map(Path,d['pins']))
        seen = set()
        cases = ((i,c) for train,i,c in source.panel.cases(slot,files) if not train)
        for (i,c),r in zip(cases,d['rows'],strict=True):
            s,p,t,j,*_ = c
            idx = int(s['index'][0])
            assert (i,idx,p['card']['id'],j)==(r['index'],r['game'],r['id'],r['leg'])
            target = np.array([v[2] for v in p['obs'][t:t+K+9]])
            assert len(target)==K+9
            data = dict(game=idx,id=r['id'],leg=j,opening=idx not in seen)
            seen.add(idx)
            for n,k in enumerate(ROLES):
                control = new(idx,k,limits,p['obs'][t+K][3],source.tape(c))
                issue = source.harness(control,source.strength(slot))
                q = np.array(r['q'][n][:r['steps'][n]])
                np.testing.assert_allclose(target[:K+1],q[:K+1],atol=1.e-10,rtol=0.)
                u = [issue(b,z,None) for b,z in enumerate(q)]
                np.testing.assert_array_equal(u,r['u'][n][:len(u)])
                assert control.log==r['logs'][n]
                data[k] = dict(legal=bool(r['side'][n]),
                    gain=float(abs(control.log[3][1]-source.strength(slot)[PITCH]).mean()),
                    motion=float(np.rad2deg(abs(target[K+1:,PITCH]-q[K+1:K+9,PITCH])).mean()))
            rows.append(data)
    assert len(rows)==105 and sum(r['opening'] for r in rows)==24
    result = {k:summary(v) for k,v in [('all',rows),('opening',[r for r in rows if r['opening']]),
                                       ('later',[r for r in rows if not r['opening']])]}
    result.update(rows=rows,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    print(result['all'],result['cpu'])


if __name__=='__main__':
    main()
