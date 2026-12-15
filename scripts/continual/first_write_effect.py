"""CL165. Test first divergent actions from the same native states."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
import os
import numpy as np
from . import shadow_errors as shadow,live_stand,stand,switched_access as drive
from .shadow_errors import play,review,Deck,_read,_write,digest

ROOT = Path('artifacts/cl165_first_write_effect')


def find(panel,files):
    rows = shadow.records(panel,files)
    report = _read(shadow.ROOT/'results.json')['groups'][panel]['roles']
    practice = review.source.load()[0][0]
    roles = ('frozen','online','wins','losses')
    models = {r:review.train(practice,r) for r in roles}
    history = []
    for i,r in enumerate(rows):
        actions = {k:shadow.predict(p,r)[0] for k,p in models.items()}
        assert actions['frozen']==r['action']
        if actions['online']!=r['action']:
            assert report['online']['changes'][0]==[i,r['launch'],r['leg'],r['action'],actions['online']]
            assert actions['online']//3==r['action']//3
            return dict(index=i,launch=r['launch'],leg=r['leg'],actions=actions,history=history)
        assert all(v==r['action'] for v in actions.values())
        history.append(actions)
        if r['eligible']:
            for k,p in models.items():
                if k=='online' or k==('wins' if r['won'] else 'losses'):
                    p.learn(r['estimate'],r['onset'],None,r['gap'],0)
    raise AssertionError('no first change')


def capture(w,far,long,source,info):
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    p = next(p for p in _read(source)['points'] if p['card']['id']==info['launch'])
    window = p['windows'][info['leg']]
    with (live_stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        orig = a.exchange
        step = 0
        cuts = []
        def tap(*args,**kwargs):
            nonlocal step
            if step==window['t']:
                c = long.P.cache._Cut.capture(a,long.D.args(window,m,0))
                np.testing.assert_allclose(a.joints,c.args[1],atol=1.e-10,rtol=0.)
                np.testing.assert_allclose(a.data.ctrl[a._arm_ids[1][2]],c.args[3],atol=1.e-10,rtol=0.)
                cuts.append(c)
            step += 1
            return orig(*args,**kwargs)
        with patch.object(a,'exchange',tap):
            proof = w.replay(a,p,p['opening_count'])
        c, = cuts
        return p,window,c,long.P.V.table_contact(p['events'],window['t']),proof


def run():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    report = shadow.ROOT/'results.json'
    assert all(digest(k)==v for k,v in _read(report)['pins'].items())
    files = {Path(__file__),ROOT/'PROTOCOL.md',report,w.G.S.C.NEAR.source.PLAN,F.BANK}
    files.update(Path(o.__file__) for o in (shadow,play,review,review.policy,live_stand,stand,drive,w,far,long,t.A,
                                              F,opt,play.stroke,play.pan))
    sources = []
    for panel in (0,1):
        s = find(panel,files)
        assert s['launch']==(4626,12087)[panel] and s['leg']==(1,6)[panel]
        src, = [f for f in Deck(panel).root.glob('case-*/pan/direct/fixed-*.json.gz')
                if any(p['card']['id']==s['launch'] for p in _read(f)['points'])]
        files.add(src)
        sources.append((s,*capture(w,far,long,src,s)))
    with np.load(F.BANK) as f:
        bank = dict(f)
    setup = t.L.setup
    core = min(os.sched_getaffinity(0))
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for s,p,window,c,latch,proof in sources:
            tick = {k:np.asarray(v) for k,v in window['ticks'][0].items()}
            f = opt.flight(tick['x'])
            plain = F.gesture(tick,m.limits,bank,1)
            pan = play.stroke.refresh(play.pan,opt,window,f,m.limits,'pan',tick['ref'][:5])[0]
            roles = [s['actions'][k]%3 for k in ('frozen','online')]
            assert set(roles)=={0,2}
            u = np.stack([{0:plain,2:pan}[i] for i in roles])
            n = min(32,len(window['ticks']))
            j = window['t']
            np.testing.assert_allclose(u[0,:n],np.asarray(p['actions'][j:j+n])[:,:5],rtol=0.,atol=1.e-10)
            out,_ = drive.extended(a,sim,c,latch,u)
            y = [out['legal'].astype(bool)]
            assert y[0][0]==p['credit'][s['leg']]['legal']
            assert np.all(out['approach'][:,0]*60>6)
            for dz in (-.001,.001):
                cut = t.A.shifted(a,c,dz)
                y.append(drive.extended(a,sim,cut,latch,u)[0]['legal'].astype(bool))
            result = np.stack(y,axis=1)
            rows.append(dict(**s,proof=proof,results=result.tolist(),contact=out['approach'][:,18].tolist(),
                  ticks=(60*out['approach'][:,0]).tolist(),nominal=int(result[1,0])-int(result[0,0]),
                  stable=int(result[1].all())-int(result[0].all()),u=u.tolist()))
    a.close()
    stock.close()
    return dict(rows=rows,cpu=process_time()-start,
                passed=sum(r['nominal'] for r in rows)>0 and all(r['stable']>=0 for r in rows),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = run()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for v in r['rows']:
        print(v['launch'],v['actions'],v['results'],v['contact'])
