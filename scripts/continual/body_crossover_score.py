"""CL1057. Isolate the benefit of the body match and of online updates."""
from collections import Counter
from pathlib import Path
from statistics import mean
from time import process_time
import sys
import numpy as np

from . import body_crossover as run
from .body_crossover import ROOT,ROLES,PITCH,K,panel,engine,worker,digest


def verify(slot,source,d,limits,files):
    info = d['evidence']
    demo,seed = run.lessons(source,slot,limits,files)
    assert seed==info['seed']
    np.testing.assert_array_equal(info['ref'],source[0]['ref'][:5])
    n = info['n']
    bank = {}
    for k,q,u in zip(ROLES[:4],info['q'],info['commands'],strict=True):
        np.testing.assert_array_equal(u,demo[k.removeprefix('other_')][:n])
        assert len(q)==n
        bank[k] = run.learn(limits,info['ref'],np.asarray(q),np.asarray(u))
        np.testing.assert_array_equal(bank[k],info['profiles'][k])
    return bank


def describe(rows,roles=ROLES):
    out = {}
    for k in roles:
        wins,losses,launches = [],[],Counter()
        for r in rows:
            change = int(r['legal']['bounce'])-int(r['legal'][k])
            launches[r['game']] += change
            if change:
                (wins if change>0 else losses).append([r['game'],r['id'],r['leg']])
        out[k] = dict(legal=sum(r['legal'][k] for r in rows),mae=mean(r['error'][k] for r in rows),
                      wins=wins,losses=losses,without=sum(launches.values())-max(0,max(launches.values())))
    return out


def grade(rows):
    views = dict(all=rows,opening=[r for r in rows if r['opening']],later=[r for r in rows if not r['opening']])
    for i in range(4):
        views[f'stream{i}'] = [r for r in rows if r['game']%4==i]
    metrics = {k:describe(v) for k,v in views.items()}
    s = metrics['all']
    passed = all(s['bounce']['mae']<s[k]['mae'] and s['bounce']['legal']>s[k]['legal']
                 for k in ('other_table','current')) and s['bounce']['legal']>s['frozen']['legal'] and s['current']['without']>0
    return dict(metrics=metrics,passed=passed)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (run.cuts.revise,run.cuts.live,engine.access.stand,engine.native.advance,
                                             engine.native.advance.a,engine.motor,engine.half_table))
    limits = engine.motor.Motor(False).limits
    rows,history,cpu = [],[],0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(f)==v for f,v in d['pins'].items())
        files.update(map(Path,d['pins']))
        cpu += d['cpu']
        source = next(c for c in run.cuts.cases(slot,files) if c[3]==0)
        bank = verify(slot,source,d,limits,files)
        gain = run.strength(slot)
        history.append(dict(profile=gain.tolist(),seed=d['evidence']['seed'],n=d['evidence']['n'],
                            estimates={k:run.GRID[x.argmax(0)][PITCH].tolist() for k,x in bank.items()}))
        cases = ((i,c) for train,i,c in panel.cases(slot,files) if not train)
        seen = set()
        for (i,c),r in zip(cases,d['rows'],strict=True):
            s,p,t,j,_,_ = c
            launch = int(s['index'][0])
            assert (i,j,p['card']['id'])==(r['index'],r['leg'],r['id'])
            assert r['ref']==p['obs'][t+K][3] and launch%4==slot
            assert source[1]['card']['id']!=r['id']
            cmd = run.tape(c)
            error = {}
            for a,k in enumerate(ROLES):
                control = run.Control(k,limits,r['ref'],cmd,bank)
                issue = run.harness(control,gain)
                q = np.array(r['q'][a][:r['steps'][a]])
                np.testing.assert_allclose(q[:K+1],[o[2] for o in p['obs'][t:t+K+1]],rtol=0.,atol=1.e-10)
                u = np.array([issue(b,z,None) for b,z in enumerate(q)])
                np.testing.assert_array_equal(u,r['u'][a][:len(q)])
                np.testing.assert_array_equal(u[:,[0,4]],cmd[:len(q),[0,4]])
                assert r['logs'][a]==control.log
                error[k] = float(abs(control.log[3][1]-gain[PITCH]).mean())
            rows.append(dict(game=launch,opening=launch not in seen,id=r['id'],leg=j,error=error,
                             legal=dict(zip(ROLES,map(bool,r['side']),strict=True))))
            seen.add(launch)
    assert len(rows)==105 and sum(r['opening'] for r in rows)==24
    result = grade(rows)
    result.update(rows=rows,history=history,cpu=cpu+process_time()-begin,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    for k,v in result['metrics'].items():
        print(k,[(a,x['legal'],round(x['mae'],3)) for a,x in v.items()])
    print(result['passed'],result['cpu'])


if __name__=='__main__':
    report()
