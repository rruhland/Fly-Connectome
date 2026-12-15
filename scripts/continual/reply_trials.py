"""CL277. Measure both actions at each eligible receipt after choices are locked."""
import os
import sys
from pathlib import Path
from time import process_time
import numpy as np
from . import reply_choices as study,shared_trials as trial
from .reply_choices import ROOT,low,live,src,cap,digest,_read,_write
from .shared_trials import stock,prior,job,access,advance,transplant,old


def states(files):
    early = prior.cuts(files)
    normal = old.cuts(files)
    for j in range(4):
        meta = ROOT/f'cuts-{j}.json'
        files.update((meta,meta.with_suffix('.npz')))
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        with np.load(meta.with_suffix('.npz')) as z:
            d = dict(z)
        for i,(g,p,k,b) in enumerate(d['index']):
            key = int(g)+32,int(p),int(k)
            s = {name:a[i] for name,a in d.items()}
            if not b:
                early[key+(1,)] = s
            else:
                normal[key] = s
    return early,normal


def play(t,long,a,sim,body,case,lead,tape):
    assert tape.shape==(lead+32,5) and abs(tape).max()<=.800000001
    result = job.branch(t,long,a,sim,body,case,lead,tape[None])
    return result['award'][0].tolist()


def run(panel):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy,tt29_arm_clearance as cad
    start = process_time()
    files = {ROOT/'PROTOCOL.md',ROOT/'choices.json',live.BANK,Path(__file__),stock.BANK,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (study,trial,stock,stock.prior,prior,prior.prior,low,low.cam,low.path,src,
                src.capture,transplant,cap,old,access,advance,advance.a,job,live,t,t.A,long,phy,cad))
    core = sorted(os.sched_getaffinity(0))[panel]
    data = _read(ROOT/'choices.json')
    assert all(digest(k)==v for k,v in data['pins'].items())
    games = list(src.games(files))
    early,normal = states(files)
    a,body,sim,scene,guard = access.setup(t,core,np.zeros(3))
    player = stock.Motor(False)
    ex = live.exemplar(panel)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for r in data['rows']:
            if r['panel']!=panel:
                continue
            ix = tuple(r['index'])
            i,j,k = ix
            p = games[i][2]['points'][j]
            assert k>=2 and p['card']['id']==r['launch']
            assert r['launch']!=(12658 if panel==0 else 15328)
            w = p['windows'][k]
            t0,h = cap.index(p,k)
            before,s = early[ix+(1,)],normal[ix]
            receipt = p['credit'][k-1]['t']+1
            assert receipt==before['tick'] and receipt<t0
            lead = w['t']-t0
            np.testing.assert_allclose(s['q'],h['q'],rtol=0.,atol=1.e-10)
            np.testing.assert_allclose(s['ref'],h['ref'],rtol=0.,atol=1.e-10)
            prior.check(a,body,long,phy,before,s,np.asarray(p['actions'][receipt:t0]))
            u,_,_ = player.choose(h['x'],h['q'],h['ref'])
            n = lead+32
            active = min(n,lead+len(w['ticks']))
            np.testing.assert_array_equal(u[:active],np.array(p['actions'][t0:t0+active])[:,:5])
            base = play(t,long,a,sim,body,s,lead,u[:n])
            assert base[0]==r['legal']
            changed,invalid = prior.prep(a,body,long,guard,phy,before,s,t0-receipt,low.windup(before['ref'],body.limits))
            if invalid:
                alt = [False]*3
            else:
                v,_ = trial.movement(player,changed,h['x'],ex,r['first'],lead,r['onset'])
                alt = play(t,long,a,sim,body,changed,lead,v)
            rows.append(dict(index=ix,stock=base,early=alt,invalid=invalid))
    a.close()
    scene.close()
    print(panel,len(rows),round(process_time()-start,2),flush=True)
    _write(ROOT/f'panel-{panel}.json',dict(rows=rows,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
