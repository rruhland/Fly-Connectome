"""CL221. Recover the stored motion at the cue and run matched native branches."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import low_recall as player,low_capture as capture,low_aim as teacher,preview
from .low_capture import ROOT,_read,_write,digest
from .low_aim import stand,advance,drive,impact,LEAD


def acquire(arm,limits,files):
    meta = teacher.ROOT/'results.json'
    files.add(meta)
    log = _read(meta)
    assert log['passed'] and all(digest(f)==h for f,h in log['pins'].items())
    _,b,_,pins = impact.load()
    files.update(pins)
    skills = []
    for slot in range(4):
        path = teacher.ROOT/f'trial-{slot}.npz'
        files.add(path)
        with np.load(path) as z:
            for i in np.unique(z['index']):
                ids = np.flatnonzero(z['index']==i)[12::2]
                ids = ids[z['outcome'][ids].all(1)]
                if not len(ids):
                    continue
                p = ids[0]
                target = z['target'][p]
                skill = dict(index=int(i),feature=b['estimate'][i],cue=b['cue'][i],
                             clock=b['lead'][i]+60*target[0],pose=target[7:12],rate=drive.T.drive(arm,target))
                expected = z['u'][p,LEAD-b['lead'][i]:]
                estimate = player.program(skill,skill['cue'],b['at_cue'][i,5:],limits)
                np.testing.assert_allclose(estimate[:len(expected)],expected,atol=1.e-10,rtol=0.)
                skills.append(skill)
    assert len(skills)==4
    return sorted(skills,key=lambda k:k['index']),set(b['launch'][teacher.previous.roster(files)])


def cuts(files):
    cases = {}
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'cuts-{slot}.npz'
        meta = path.with_suffix('.json')
        files.update([path,meta])
        log = _read(meta)
        assert all(digest(f)==h for f,h in log['pins'].items())
        cpu += log['cpu']
        with np.load(path) as f:
            data = dict(f)
        for j,k in enumerate(data['index']):
            cases[tuple(k)] = {name:x[j] for name,x in data.items()}
    assert len(cases)==57
    return cases,cpu


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body,tt1730_approach_history as opt
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(j.__file__) for j in (body,opt,t,t.A,long,advance,drive,drive.T,capture,teacher,preview,player))
    cases,cpu = cuts(files)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    arm = body.Arm()
    arm.coef[:3,0] += stand.DELTA
    skills,practiced = acquire(arm,m.limits,files)
    policy = player.Recall(skills)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for game,(panel,path,g) in enumerate(capture.games(files)):
            for j,p in enumerate(g['points']):
                launch = p['card']['id']
                assert launch not in practiced
                for k,w in enumerate(p['windows'][1:],1):
                    s = cases.pop((game,j,k))
                    args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
                    c = long.P.cache._Cut(s['state'],bool(s['received']),args)
                    start_at,h = capture.index(p,k)
                    f = opt.flight(preview.project(h['x']))
                    cue = opt.flight(h['x'])
                    ranked = policy.rank(f)
                    lead = w['t']-start_at
                    n = 32+lead
                    original = np.array(p['actions'][start_at:start_at+n])[:,:5]
                    u = [np.pad(original,((0,n-len(original)),(0,0)))]
                    if ranked:
                        assert len(ranked)==2
                        u.extend(player.program(skills[v],cue,s['ref'],m.limits,clock)[:n]
                                 for v,clock in [(ranked[0],True),(ranked[1],True),(ranked[0],False)])
                    u = np.stack(u)
                    with patch.object(advance,'LEAD',lead):
                        labels = []
                        for dz in (0.,-.001,.001):
                            cut = t.A.shifted(a,c,dz) if dz else c
                            out,_ = advance.extended(a,sim,cut,bool(s['latch']),u)
                            labels.append(out['legal'].astype(bool))
                            if not dz:
                                hits = (out['approach'][:,18]==1).tolist()
                    y = np.stack(labels,axis=1)
                    assert y[0,0]==p['credit'][k]['legal'],(game,k,y[0],p['credit'][k])
                    rows.append(dict(launch=launch,panel=panel,game=game,leg=k,feature=f.tolist(),cue=cue.tolist(),
                                     hit=hits,ranked=ranked,outcome=y.tolist()))
    assert not cases
    a.close()
    stock.close()
    _write(ROOT/'trials.json',dict(rows=rows,skills=[{k:np.asarray(v).tolist() for k,v in r.items()} for r in skills],
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
