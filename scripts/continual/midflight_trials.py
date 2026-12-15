"""CL257. Paired native branches. Only original-player feedback enters history."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import midflight as motor,midflight_capture as capture,position_trials as trial
from .midflight_capture import ROOT,digest,_read,_write,cap

ROLES = ('stock','direct','reversed','time','online','reset','wins','faults','future')


def cuts(files):
    states = {}
    for i in range(4):
        source = ROOT/f'cuts-{i}.json'
        meta = _read(source)
        assert all(digest(f)==h for f,h in meta['pins'].items())
        files.update([source,source.with_suffix('.npz')])
        with np.load(source.with_suffix('.npz')) as f:
            data = dict(f)
        for j,key in enumerate(data['index']):
            states[tuple(key)] = {name:x[j] for name,x in data.items()}
    assert len(states)==85
    return states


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
    clock = prior.copy()
    clock[2] = f[2]
    preds = dict(stock=prior,direct=f,reversed=2*prior-f,time=clock)
    preds.update({name:m.predict(f,key) for name,m in history.lanes.items()})
    preds['future'] = target
    assert tuple(preds)==ROLES
    for r,v in enumerate(preds.values()):
        suffix = motor.revise(player.params,j,v,seq[i]['ref'],i,n)
        if not r:
            np.testing.assert_allclose(suffix,u[i:n],rtol=0.,atol=1.e-10)
        else:
            tapes[r,i:] = suffix
    assert abs(tapes).max()<=.8 and np.all(tapes[:,:i]==u[:i])
    row['errors'] = (np.array(list(preds.values()))-target).tolist()
    history.write(f,key,target,p['credit'][k]['legal'])
    return row,tapes


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (motor,motor.motor,motor.motor.prior,motor.cam,motor.path,capture,
        cap,trial,trial.stand,t,t.A,long,trial.advance,trial.advance.a))
    cases = cuts(files)
    core = sorted(os.sched_getaffinity(0))[panel]
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,body,sim,stock = trial.stand.setup(t)
    player = motor.motor.Motor(False)
    history = motor.History()
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
        for idx,(group,path,g) in enumerate(capture.games(files)):
            if group!=panel:
                continue
            history.start()
            for j,p in enumerate(g['points']):
                for k in range(1,len(p['windows'])):
                    s = cases[idx,j,k]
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
    assert len(rows)==[55,30][panel]
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,roles=ROLES,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
