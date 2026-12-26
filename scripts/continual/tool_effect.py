"""CL1485. Native isolated control test on a reattached blade."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import approach_width as wide, blade_rotation
from .approach_width import prior, decoder

ROOT = Path('artifacts/cl1485_tool_effect')
TWIST = .105
ROLES = ('zero','minus','plus')
ANGLES = (0.,-TWIST,TWIST)


def stroke(code,clock,ref,limits,trim):
    request = code.copy()
    request[4] += trim
    return wide.widened(request,clock,ref,limits)[1]


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as n, tt19_so101 as robot
    from . import intercept_memory_trials as study, feedback_forks as forks
    core = sorted(os.sched_getaffinity(0))[0]
    os.sched_setaffinity(0,{core})
    files,_ = wide.sources()
    src = wide.ROOT/'results.json'
    previous = json.loads(src.read_text())
    files.update((src,ROOT/'PROTOCOL.md',Path(__file__),Path(wide.__file__),
                  Path(blade_rotation.__file__),Path(robot.__file__)))
    orig = {(r['id'],r['leg']):r['arms']['six'] for r in previous['rows']['2']}
    engine = study.engine
    advance = engine.native.advance
    bank,excluded,_ = study.training(files)
    cases = [x for i in range(4) for x in study.cuts.cases(i,files) if x[3]<=1]
    cases.sort(key=lambda c:(int(c[0]['index'][0]),c[3]))
    angle = ANGLES[slot]
    with patch.object(robot,'_BLADE_TWIST',robot._BLADE_TWIST+angle):
        arena,hand,sim,stock,guard = engine.access.setup(n,core,np.zeros(3))
    rows = []
    try:
        check = blade_rotation.check_model(arena.model,angle)
        assert check==blade_rotation.check_model(sim.model,angle)
        limits = hand.limits[:,:5]
        with n.L.P.S.C.NEAR.local.partner.enabled([]),n.L.P.T.course(arena):
            for state,point,_,leg,request,h in cases:
                uid = point['card']['id']
                assert uid not in excluded and not state['received'] and not state['latch']
                engine.access.relocate(arena,state,hand,long,np.zeros(3))
                assert not guard.violations(arena.data,update=False)
                args = (np.zeros_like(hand.actor.gain),state['q'],state['prev'],state['ref'],hand.limits[0])
                cut = long.P.cache._Cut(state['state'],False,args)
                ref = np.asarray(h['ref'][:5])
                f = np.asarray(request['choice']['f'])
                idx,w = decoder.address(bank[0],f)
                code = w@bank[1][idx]
                clock = 60*f[2]
                rates = [stroke(code,clock-2,ref,limits,z) for z in ANGLES]
                policies = [prior.Policy('clock',2,None,limits,clock,ref,x) for x in rates]
                applied = np.pad(np.stack(rates)[:,:-2],((0,0),(2,0),(0,0)))
                with engine.native.source.surface(arena,sim,engine.LEVELS['regular']):
                    result,u,q,steps = forks.evaluate(long,sim,arena,cut,policies)
                    wins = [result['legal']]
                    with patch.object(advance,'LEAD',forks.H-32):
                        for height in wide.HEIGHTS[1:]:
                            shift = n.A.shifted(arena,cut,height)
                            alt,_ = advance.extended(arena,sim,shift,False,applied)
                            wins.append(alt['legal'])
                assert abs(q[:,0]-h['q']).max()<1.e-10
                arms = {}
                for i,name in enumerate(ROLES):
                    np.testing.assert_array_equal(u[i,:steps[i]],applied[i,:steps[i]])
                    row = arms[name] = prior.observed(policies[i],result,u[i],q[i],i,steps[i],min(steps))
                    row['wins'] = [bool(v[i]) for v in wins]
                    row['stable'] = all(row['wins'])
                if slot==0:
                    assert all(arms['zero'][k]==orig[uid,leg][k] for k in ('sent','wins','contact','steps'))
                rows.append(dict(game=int(state['index'][0]),id=uid,leg=leg,arms=arms))
    finally:
        arena.close()
        stock.close()
    summary = prior.report(rows,ROLES)
    for name,item in summary.items():
        item['stable'] = sum(r['arms'][name]['stable'] for r in rows)
    doc = dict(rows=rows,angle=angle,check=check,summary=summary,cpu=prior.cpu(),
               pins={str(p.resolve().relative_to(Path.cwd())):prior.digest(p) for p in sorted(files)})
    with (ROOT/f'run-{slot}.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')
    print(slot,len(rows),doc['cpu'],[(k,d['legal'],d['stable']) for k,d in summary.items()])


def score():
    groups = []
    files = {Path(__file__)}
    for i,angle in enumerate(ANGLES):
        path = ROOT/f'run-{i}.json'
        d = json.loads(path.read_text())
        assert d['angle']==angle and all(prior.digest(k)==h for k,h in d['pins'].items())
        files.add(path)
        ids = [(r['id'],r['leg']) for r in d['rows']]
        if i:
            assert ids==previous
        else:
            previous = ids
            assert sum(not j for _,j in ids)==24
        groups.append(d)
    def passes(slot):
        s = groups[slot]['summary']
        correct = s[ROLES[3-slot]]
        return (correct['legal']>=s['zero']['legal']+3 and correct['stable']>=s['zero']['stable']+2
                and correct['against']['zero']['trimmed']>0)
    result = dict(passed=all(passes(i) for i in (1,2)),n=len(ids),groups=[r['summary'] for r in groups],
                  pins={str(p):prior.digest(p) for p in sorted(files)},cpu=sum(r['cpu'] for r in groups))
    with (ROOT/'results.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
        f.write('\n')
    print(result['passed'],result['cpu'])


if __name__=='__main__':
    run(int(sys.argv[1])) if len(sys.argv)>1 else score()
