"""CL1505. Compare three practice banks at the same native opportunities."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import measured_practice as practice, impact_speed_trials as paired
from .measured_practice import old,expanded,prior,ROOT
from .impact_speed_trials import baseline,wide,DELAY

ARMS = ('alternative','expanded','measured')


def run():
    sys.setrecursionlimit(6000)
    from . import intercept_memory_trials as study, feedback_forks as forks, racket_drive as rig
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as native
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    files = {Path(m.__file__) for m in (practice,old,expanded,prior,paired,baseline,wide,forks,rig)}
    files.update([Path(__file__),practice.LOG,paired.OUTPUT,practice.PLAN])
    data,log = [json.loads(p.read_text()) for p in (paired.OUTPUT,practice.LOG)]
    for doc in (data,log):
        assert all(prior.digest(p)==h for p,h in doc['pins'].items())
        files.update(map(Path,doc['pins']))
    engine = study.engine
    advance = engine.native.advance
    bank,excluded,_ = study.training(files)
    banks = []
    for m in (old,expanded,practice):
        files.add(m.COORDS)
        with np.load(m.COORDS) as v:
            banks.append(v['coordinates'])
    cases = [r for slot in range(4) for r in study.cuts.cases(slot,files)]
    cases.sort(key=lambda r:(int(r[0]['index'][0]),r[3]))
    assert len(cases)==len(data['rows'])==93 and forks.H==46
    rows = []
    arena,hand,sim,stock,guard = engine.access.setup(native,core,np.zeros(3))
    try:
        limits = hand.limits[:,:5]
        with native.L.P.S.C.NEAR.local.partner.enabled([]),native.L.P.T.course(arena):
            for case,saved in zip(cases,data['rows'],strict=True):
                state,point,_,leg,request,public = case
                uid,game = point['card']['id'],int(state['index'][0])
                assert (game,uid,leg)==(saved['game'],saved['id'],saved['leg'])
                assert uid not in excluded and uid not in log['motor_ids']
                assert not state['received'] and not state['latch']
                engine.access.relocate(arena,state,hand,long,np.zeros(3))
                assert not guard.violations(arena.data,update=False)
                args = (np.zeros_like(hand.actor.gain),state['q'],state['prev'],state['ref'],hand.limits[0])
                cut = long.P.cache._Cut(state['state'],False,args)
                ref,key = np.asarray(public['ref'][:5]),np.asarray(request['choice']['f'])
                variants = baseline.movements(key,ref,limits,bank[0],banks)
                rates = np.stack([v[0] for v in variants])
                applied = np.pad(rates[:,:-DELAY],((0,0),(DELAY,0),(0,0)))
                row = dict(game=game,id=uid,leg=leg,fallback=[v[1] for v in variants])
                for material,level in rig.LEVELS.items():
                    rules = [prior.Policy('clock',DELAY,None,limits,60*key[2],ref,x) for x in rates]
                    with (engine.native.source.surface(arena,sim,engine.LEVELS['regular']),
                          rig.response(arena,sim,level)):
                        out,u,q,steps = forks.evaluate(long,sim,arena,cut,rules)
                        wins = [out['legal']]
                        with patch.object(advance,'LEAD',forks.H-32):
                            for dz in wide.HEIGHTS[1:]:
                                shifted = native.A.shifted(arena,cut,dz)
                                alt,_ = advance.extended(arena,sim,shifted,False,applied)
                                wins.append(alt['legal'])
                    n,arms = min(steps),{}
                    assert abs(q[:,0]-public['q']).max()<1.e-10
                    for i,label in enumerate(ARMS):
                        np.testing.assert_array_equal(u[i,:steps[i]],applied[i,:steps[i]])
                        a = paired.verify(rules[i],out,u,q,i,steps,n,wins)
                        if label in paired.ARMS:
                            target = saved[material]['arms'][label]
                            assert all(a[k]==target[k] for k in ('legal','sent','contact','steps','exit','wins'))
                        a['issued'] = paired.movement(rates[i,:n-1]*limits[0])
                        a['measured'] = paired.movement(np.diff(q[i,:n],axis=0))
                        arms[label] = a
                    row[material] = dict(common=n,arms=arms)
                rows.append(row)
                if len(rows)%20==1:
                    print(len(rows),round(prior.cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    doc = dict(rows=rows,pins=old.pins(files),cpu=prior.cpu())
    with (ROOT/'branches.json').open('x') as f:
        json.dump(doc,f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    print(len(rows),doc['cpu'],flush=True)


if __name__=='__main__':
    run()
