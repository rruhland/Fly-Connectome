"""CL258. Reissue paid movements with a single retiming after the bounce."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import timing_capture as capture
from .timing_capture import ROOT,digest,_read,_write,old,cap
from .midflight_trials import motor,trial

ROLES = ('stock','time','reverse_time','direct','online','reset','time_online','time_reset','time_wins','time_faults')


def retime(prior,updated,sign=1):
    clock = prior.copy()
    clock[2] = updated[2] if sign==1 else 2*prior[2]-updated[2]
    return clock


def proposals(player,history,p,k):
    t,h = cap.index(p,k)
    w = p['windows'][k]
    lead = w['t']-t
    n = lead+32
    seq = w['pre'][-lead:]+w['ticks']
    track = [r['x'] for r in seq]
    u,j,prior = player.choose(h['x'],h['q'],h['ref'])
    active = min(n,len(track))
    np.testing.assert_array_equal(u[:active],np.array(p['actions'][t:t+active])[:,:5])
    tapes = np.tile(u[:n],(len(ROLES),1,1))
    step,target = motor.cam.measurement(track)
    i = motor.cue(track)
    row = dict(source=j,lead=lead,decision=i,label=step,prior=[m.n for m in history.lanes.values()])
    if i is None:
        return row,tapes
    assert i<step and i<active
    f,key = motor.project(track[i],i)
    predictions = {name:m.predict(f,key) for name,m in history.lanes.items()}
    preds = dict(stock=prior,time=retime(prior,f),reverse_time=retime(prior,f,-1),direct=f,
                 online=predictions['online'],reset=predictions['reset'])
    preds.update({'time_'+name:retime(prior,x) for name,x in predictions.items()})
    assert tuple(preds)==ROLES
    for r,v in enumerate(preds.values()):
        suffix = motor.revise(player.params,j,v,seq[i]['ref'],i,n)
        if not r:
            np.testing.assert_allclose(suffix,u[i:n],rtol=0.,atol=1.e-10)
        else:
            tapes[r,i:] = suffix
    assert abs(tapes).max()<=.8 and np.all(tapes[:,:i]==u[:i])
    row['errors'] = (np.array(list(preds.values()))-target).tolist()
    row['changed'] = np.any(np.abs(tapes-tapes[0])>1.e-10,axis=(1,2)).tolist()
    history.write(f,key,target,p['credit'][k]['legal'])
    return row,tapes


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (motor,motor.motor,motor.motor.prior,motor.cam,motor.path,capture,
        cap,trial,trial.stand,t,t.A,long,trial.advance,trial.advance.a))
    cases = {}
    for i in range(4):
        json = ROOT/f'cuts-{i}.json'
        files.update([json,json.with_suffix('.npz')])
        assert all(digest(f)==h for f,h in _read(json)['pins'].items())
        with np.load(json.with_suffix('.npz')) as f:
            data = dict(f)
        for j,key in enumerate(data['index']):
            cases[tuple(key)] = {name:x[j] for name,x in data.items()}
    assert len(cases)==29
    core = min(os.sched_getaffinity(0))
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,body,sim,stock = trial.stand.setup(t)
    player = motor.motor.Motor(False)
    history = motor.History()
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
        for idx,(_,_,g) in enumerate(capture.entries(files)):
            history.start()
            for j,p in enumerate(g['points']):
                for k in range(1,len(p['windows'])):
                    s = cases.pop((idx,j,k))
                    r,u = proposals(player,history,p,k)
                    y,approach,_ = trial.grade(t,long,arena,sim,body,s,r['lead'],u)
                    assert y[0,0]==p['credit'][k]['legal']
                    contact = approach[:,18]==1
                    if r['decision'] is not None:
                        assert np.all(60*approach[contact,0]>r['decision'])
                    r.update(launch=p['card']['id'],leg=k,award=y.tolist(),hit=contact.tolist(),
                        contact_ticks=60*float(approach[0,0]) if contact[0] else None)
                    rows.append(r)
    arena.close()
    stock.close()
    assert not cases and len(rows)==29
    _write(ROOT/'panel.json',dict(rows=rows,roles=ROLES,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
