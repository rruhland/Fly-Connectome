"""CL224. Historical paid cues, fixed native cuts, one prequential pass per panel."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import arrival_trials as source,position_stream as stream,low_recall_trials as native
from .arrival_trials import p,old,job,vision,stand,advance,cap,digest,_write

ROOT = Path('artifacts/cl224_position_stream')


def learn(files,motor,arm):
    _,b,m,pins = old.load()
    files.update(pins)
    rows = source.records(b,m,files)
    prior = vision.Memory()
    for f,x,_,y in rows[:103]:
        if y is not None:
            prior.observe(f,x,y)
    assert prior.n==103
    return prior,job.practice(b,m,arm,motor.limits),set(b['launch'])


def programs(s,n,proposals,bank,limits,position):
    initial = np.r_[s['q'][:5],s['ref'][:5]]
    result = []
    for k,(x,z,t,vx,vy,vz) in proposals.items():
        obs = np.array([x,vision.PLANE,z]),np.array([vx,vy,vz]),t
        paths,_ = p.predict(bank,obs,initial,limits,'learned')
        u = paths[0,:n].copy()
        if position or k=='delay':
            u[:2] = 0.
        result.append(u)
    return result


def grade(t,long,a,sim,motor,s,lead,u):
    args = (np.zeros_like(motor.actor.gain),s['q'],s['prev'],s['ref'],motor.limits[0])
    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
    y = np.zeros((len(u),3),bool)
    with patch.object(advance,'LEAD',lead):
        out,pre = advance.extended(a,sim,c,bool(s['latch']),u)
        y[:,0] = out['legal']
        ids = np.r_[0,1+np.flatnonzero(y[1:,0])]
        for k,dz in enumerate((-.001,.001),1):
            cut = t.A.shifted(a,c,dz)
            z,_ = advance.extended(a,sim,cut,bool(s['latch']),u[ids])
            y[ids,k] = z['legal']
    return y,out['approach'],pre


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(j.__file__) for j in (body,t,t.A,long,advance,advance.a,native,native.capture,stream,vision,
                                           p,source,old,job,stand,cap.cap,source.trial))
    cases,_ = native.cuts(files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,motor,sim,stock = stand.setup(t)
    prior,bank,seen = learn(files,motor,body.Arm())
    position = slot>=2
    player = stream.Player(prior,position)
    rows = []
    previous = None
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for game,(panel,path,g) in enumerate(native.capture.games(files)):
            if panel!=slot%2:
                continue
            for j,pt in enumerate(g['points']):
                launch = pt['card']['id']
                for k,w in enumerate(pt['windows'][1:],1):
                    assert launch not in seen
                    s = cases.pop((game,j,k))
                    tick,h = native.capture.index(pt,k)
                    lead = w['t']-tick
                    valid = [i for i,v in enumerate(w['pre']) if v['x'] is not None and v['x'][1]<=.15
                             and pt['credit'][k-1]['t']<w['t']-14+i]
                    assert valid[0]==14-lead
                    track = [v['x'] for v in w['pre'][-lead:]+w['ticks']]
                    if position:
                        track = list(stream.difference([None if v is None else v[:3] for v in track]))
                    forecasts = player.read(track[2 if position else 0],launch!=previous)
                    n = lead+32
                    original = np.array(pt['actions'][tick:tick+n])[:,:5]
                    controls = [np.pad(original,((0,n-len(original)),(0,0)))]
                    u = np.stack(controls+programs(s,n,forecasts,bank,motor.limits,position))
                    y,approach,pre = grade(t,long,a,sim,motor,s,lead,u)
                    assert y[0,0]==pt['credit'][k]['legal']
                    measured = vision.measurement(track)
                    time,target = (-1,None) if measured is None else measured
                    assert np.all((approach[:,18]!=1)|(time<=60*approach[:,0]-.125+1.e-8)),(launch,k,time,approach[:,0]*60)
                    player.write(target,dict(zip(forecasts,y[1:,0],strict=True)))
                    previous = launch
                    rows.append(dict(index=[game,j,k],launch=launch,lead=lead,forecast=np.stack(list(forecasts.values())),
                                  u=np.pad(u,((0,0),(0,46-n),(0,0))),outcome=y,approach=approach,pre=pre,
                                  tick=time,target=np.full(6,np.nan) if target is None else target))
    a.close()
    stock.close()
    assert len(rows)==28+slot%2
    data = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(data,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(data)
    _write(data.with_suffix('.json'),dict(cpu=process_time()-start,roles=['stock',*forecasts],
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
