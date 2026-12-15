"""CL227. Intervene on the current choice only, preserving the online exposure stream."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import position_trials as trial,successor_cuts as cut,path_trials as source
from .successor_cuts import ROOT,motor,capture
from .far_cue import _read,_write,digest


def bank(files,learner):
    # Group demonstrations of the same practice input when taking distinct neighbors.
    meta = source.ROOT/'trial-0.json'
    files.add(meta)
    j = _read(meta)
    assert all(digest(k)==v for k,v in j['pins'].items())
    paths = []
    for i,(idx,_) in enumerate(j['bank']):
        r = {k:v[i] for k,v in learner.params.items()}
        r.update(index=idx,r=r['r'][:r['length']])
        paths.append(r)
    assert len(paths)==len(learner.params['key'])
    return paths


def predict(learner,paths,h):
    u,j,forecast = learner.choose(h['x'],h['q'],h['ref'])
    x,z,t,vx,vy,vz = forecast
    obs = np.array([x,motor.cam.PLANE,z]),np.array([vx,vy,vz]),t
    initial = np.r_[h['q'][:5],h['ref'][:5]]
    group,meta = motor.path.predict(paths,obs,initial,learner.limits,'learned')
    assert int(meta[0,0])==j
    np.testing.assert_array_equal(u,group[0])
    return group,meta,forecast


def programs(slot,files,cases):
    actors = [motor.Motor(i==0) for i in range(3)]
    live,frozen,drag = actors
    drag.observer = motor.cam.Memory()
    paths = bank(files,live)
    for game,(panel,path,g) in enumerate(cut.games(files)):
        if game%16==0:
            live = motor.Motor()
            info = _read(motor.ROOT/f'panel-{panel}/results.json')['checks']['online']
            count = 0
        for j,p in enumerate(g['points']):
            for k,w in enumerate(p['windows'][1:],1):
                ref = info['records'][count]
                tick,h = capture.index(p,k)
                assert ref['launch']==p['card']['id'] and ref['leg']==k and ref['cue']==tick
                lead = w['t']-tick
                assert live.observer.n==ref['prior']
                if game%4==slot:
                    s = cases.pop((game,j,k))
                    moves,meta,f = predict(live,paths,h)
                    np.testing.assert_array_equal(f,ref['forecast'])
                    assert int(meta[0,0])==ref['source']
                    n = lead+32
                    u = np.concatenate((moves,[a.choose(h['x'],h['q'],h['ref'])[0] for a in (frozen,drag)]))[:,:n]
                    steps = min(n,lead+len(w['ticks']))
                    np.testing.assert_array_equal(u[0,:steps],np.array(p['actions'][tick:tick+steps])[:,:5])
                    yield (game,j,k),s,lead,u,meta,p['credit'][k]['legal'],p['card']['id']
                else:
                    live.choose(h['x'],h['q'],h['ref'])
                observations = w['pre'][-lead:]+w['ticks']
                labels = [tick+t for t,r in enumerate(observations[1:],1) if live.observe(r['x'])]
                assert labels==([] if ref['label'] is None else [ref['label']])
                count += 1
        if game%16==15:
            assert count==len(info['records']) and live.observer.n==103+info['labels']
    assert not cases


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(k.__file__) for k in (trial,trial.advance,trial.advance.a,t,t.A,trial.stand,long,
                                            motor,motor.path,motor.cam,capture,capture.cap,cut))
    data = ROOT/f'cuts-{slot}.npz'
    log = data.with_suffix('.json')
    files.update([log,data])
    assert all(digest(k)==v for k,v in _read(log)['pins'].items())
    with np.load(data) as f:
        values = dict(f)
    cases = {tuple(ix):{k:v[i] for k,v in values.items()} for i,ix in enumerate(values['index'])}
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,body,sim,stock = trial.stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
        for ix,s,lead,u,meta,won,launch in programs(slot,files,cases):
            y,a,_ = trial.grade(t,long,arena,sim,body,s,lead,u)
            assert y[0,0]==won,(ix,launch,won,y[0,0])
            rows.append(dict(index=ix,lead=lead,launch=launch,meta=meta,approach=a,outcome=y,
                             commands=np.pad(u,((0,0),(0,14-lead),(0,0)))))
    arena.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(capture.cap,'ROOT',ROOT):
        capture.cap.batch(run,'trial')
