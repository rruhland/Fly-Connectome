"""Reissue CL1493 opening cases with and without the CL1501 readout."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import velocity_window as fit, interactive_credit_trials as old
from .velocity_window import ROOT, ROLES, trial


def run():
    from . import intercept_memory_trials as study, feedback_forks as forks, racket_drive as rig
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as native
    core = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    files = {Path(__file__),Path(fit.__file__),ROOT/'PROTOCOL.md',trial.SOURCE,
             old.OUTPUT,old.practice.COORDS,Path(old.__file__),Path(trial.__file__)}
    notes = json.loads(old.OUTPUT.read_text())
    assert all(trial.digest(k)==h for k,h in notes['pins'].items())
    files.update(map(Path,notes['pins']))
    saved = [r for r in notes['rows'] if r['leg']==0]
    w,n = fit.learn({r['id'] for r in saved})
    bank,excluded,_ = study.training(files)
    with np.load(old.practice.COORDS) as data:
        codes = [bank[1],data['coordinates']]
    cases = [r for slot in range(4) for r in study.cuts.cases(slot,files) if r[3]==0]
    cases.sort(key=lambda r:int(r[0]['index'][0]))
    engine,delay = study.engine,old.DELAY
    advance = engine.native.advance
    rows = []
    assert len(cases)==len(saved)==24
    arena,hand,sim,stock,guard = engine.access.setup(native,core,np.zeros(3))
    try:
        limits = hand.limits[:,:5]
        with native.L.P.S.C.NEAR.local.partner.enabled([]),native.L.P.T.course(arena):
            for case,record in zip(cases,saved,strict=True):
                state,point,_,leg,request,public = case
                uid = point['card']['id']
                assert uid==record['id'] and uid not in excluded and not state['received'] and not state['latch']
                engine.access.relocate(arena,state,hand,long,np.zeros(3))
                assert not guard.violations(arena.data,update=False)
                args = (np.zeros_like(hand.actor.gain),state['q'],state['prev'],state['ref'],hand.limits[0])
                cut = long.P.cache._Cut(state['state'],False,args)
                ref = np.asarray(public['ref'][:5])
                key = np.asarray(request['choice']['f'])
                np.testing.assert_array_equal(ref,record['ref'])
                np.testing.assert_array_equal(key,record['key'])
                addr,weights = old.wide.decoder.address(bank[0],key)
                captured = dict(game=record['game'],leg=0,id=uid)
                for m,(material,damping) in enumerate(rig.LEVELS.items()):
                    code = weights@codes[m][addr]
                    at = 60*key[2]-delay
                    _,base,fallback = old.wide.widened(code,at,ref,limits)
                    rates = fit.movements(base,code[5:10],at+code[10],limits,w)
                    applied = np.pad(rates[:,:-delay],((0,0),(delay,0),(0,0)))
                    policies = [trial.Policy('clock',delay,None,limits,60*key[2],ref,r) for r in rates]
                    with (engine.native.source.surface(arena,sim,engine.LEVELS['regular']),
                          rig.response(arena,sim,damping)):
                        out,u,q,steps = forks.evaluate(long,sim,arena,cut,policies)
                        wins = [out['legal']]
                        with patch.object(advance,'LEAD',forks.H-32):
                            for dz in old.wide.HEIGHTS[1:]:
                                shifted = native.A.shifted(arena,cut,dz)
                                alt,_ = advance.extended(arena,sim,shifted,False,applied)
                                wins.append(alt['legal'])
                    common = min(steps)
                    assert abs(q[:,0]-public['q']).max()<1.e-10
                    arms = {}
                    for i,name in enumerate(ROLES):
                        np.testing.assert_array_equal(u[i,:steps[i]],applied[i,:steps[i]])
                        z = trial.observed(policies[i],out,u[i],q[i],i,steps[i],common)
                        z['wins'] = [bool(v[i]) for v in wins]
                        e = out['exit'][i]
                        z['exit'] = e[2:5].tolist() if z['contact'] and e[1]==1 else None
                        z['speed'] = fit.rates(q[i,:common],code[5:10],at+code[10]+delay)
                        arms[name] = z
                    previous = record[material]['arms'][old.ARMS[m]]
                    assert all(arms['prior'][k]==previous[k] for k in ('sent','wins','contact','steps','exit'))
                    captured[material] = dict(arms=arms,common=common,at=at+code[10]+delay,fallback=fallback)
                rows.append(captured)
                print('opening',len(rows),round(trial.cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    doc = dict(rows=rows,w=w.tolist(),n=n,pins=old.practice.pins(files),cpu=trial.cpu())
    with (ROOT/'branches.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run()
