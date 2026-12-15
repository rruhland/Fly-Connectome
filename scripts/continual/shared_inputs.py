"""CL275. Find all public activations, including unreturned shots."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import pre_reply as prior,shared_stroke as motor,far_preparation as prefix
from .pre_reply import cap,capture,cue,old,digest,_read,_write

ROOT = Path('artifacts/cl275_shared_stroke')


def games(files):
    yield from capture.games(files)
    folder = Path('artifacts/cl255_serve_games')
    meta = folder/'results.json'
    files.add(meta)
    data = _read(meta)
    paths = sorted(folder.glob('panel-0/case-*/stock/direct/fixed-*.json.gz'))
    assert len(paths)==16
    for f in paths:
        files.add(f)
        assert data['pins'][str(f)]==digest(f)
        yield 2,f,_read(f)


def select(files):
    rows = []
    receipts = [0,0,0]
    for i,(panel,_,g) in enumerate(games(files)):
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True),1):
                receipts[panel] += int(c['legal'])
                x = next((x for t,x in w.get('outgoing',[]) if t==c['t']),None)
                if not motor.begin(k>=2,c['legal'],x):
                    continue
                assert k<len(p['windows'])
                seq = cue.samples(w['anticipation'],c['t'])
                tick,h = cap.index(p,k)
                assert seq[0][0]<=tick
                rows.append((dict(index=(i,j,k),launch=p['card']['id'],panel=panel,
                      outgoing=x,first=seq[0][1],receipt=c['t']+1,normal=tick,packet=h['x']),p))
    assert sum(receipts[:2])==85 and receipts[2]==29
    assert len(rows)==9 and sum(r['panel']==2 for r,p in rows)==2
    return rows


def extra(files,rows,long):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    plan = w.G.S.C.NEAR.source.PLAN
    files.add(plan)
    files.update(Path(v.__file__) for v in (w,far,long.D,cap.opening,cap.opening.live.base.stand,prefix))
    with (cap.opening.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(_read(plan)['ready']) as (a,_),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        for r,p in rows:
            if r['panel']!=2:
                continue
            for tick in [r['receipt'],r['normal']]:
                cut,latch = prefix.prefix(a,m,p,tick,w,long)
                yield r['index'],tick,dict(state=cut.state,received=cut.received,latch=latch,
                      q=cut.args[1],prev=cut.args[2],ref=cut.args[3])


def cases(files,long):
    rows = select(files)
    path = ROOT/"extra.npz"
    if not path.exists():
        records = list(extra(files,rows,long))
        np.savez_compressed(path,index=[[*ix,t] for ix,t,_ in records],
              **{k:np.stack([s[k] for _,_,s in records]) for k in records[0][2]})
        _write(path.with_suffix(".json"),dict(pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files|{path} if f.name!="shared_trials.py"}))
    files.update((path,path.with_suffix(".json")))
    assert all(digest(k)==v for k,v in _read(path.with_suffix(".json"))["pins"].items())
    with np.load(path) as z:
        cache = {(tuple(ix[:3]),ix[3]):{k:z[k][j] for k in z.files if k!="index"} for j,ix in enumerate(z["index"])}
    starts = prior.cuts(files)
    normal = old.cuts(files)
    for r,p in rows:
        ix = r['index']
        if r['panel']==2:
            before,s = cache[ix,r['receipt']],cache[ix,r['normal']]
        else:
            before,s = starts[ix+(1,)],normal[ix]
            assert before['tick']==r['receipt']
        h = cap.index(p,ix[2])[1]
        np.testing.assert_allclose(s['q'],h['q'],rtol=0.,atol=1.e-10)
        np.testing.assert_allclose(s['ref'],h['ref'],rtol=0.,atol=1.e-10)
        yield r,p,before,s
