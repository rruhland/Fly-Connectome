"""CL256. Test what even a hindsight selector would miss on CL255 starts."""
from pathlib import Path
from time import process_time
import multiprocessing as mp
import os
from unittest.mock import patch
import numpy as np
from . import serve_games as games,serve_stream_test as test
from .serve_stream_test import digest,_read,_write,cap

ROOT = Path('artifacts/cl256_opening_limits')
DATA = games.ROOT/'results.json'


def run(slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt571_consolidation as game,tt549_signed_onset as live,tt546_install as roi
    from scripts.experimental import tt2054_live_policy as F
    os.sched_setaffinity(0,{core})
    start = process_time()
    ready = _read(live.S.C.NEAR.source.PLAN)['ready']
    with np.load(F.BANK) as f:
        bank = dict(f)
    gate = test.runtime.Gate()
    # Record the actual closest precedent, but always issue the alternate.
    original = gate.risk.decide
    gate.risk.decide = lambda x:(True,*original(x)[1:])
    data = _read(DATA)
    rows = []
    with cap.opening.live.base.stand.arena_context():
        live.S.C.worker([core])
        a,res = live.S.M.WORLD[0]
        cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),live.S.C.NEAR.local.partner.enabled([]):
            for j in range(4):
                i = 4*slot+j
                first,alt = (data['checks'][k]['openings'][i] for k in games.ROLES)
                assert first['game']==alt['game']==i and first['point']==alt['point']==0
                def point(role):
                    file = games.Deck.root/f'case-{slot}'/role/'direct'/f'fixed-{j:02}.json.gz'
                    assert digest(file)==data['pins'][str(file)]
                    p = _read(file)['points'][0]
                    assert p['card']['id']==first['launch']==alt['launch']
                    return p
                p = point('stock')
                cue,onset,end,u,legal = test.check(a,res,ready,live,roi,game,F,bank,gate,p)
                assert gate.tape is not None and cue==first['cue'] and gate.neighbor==first['neighbor']
                np.testing.assert_allclose(u[:cue],p['actions'][:cue],atol=1.e-10,rtol=0.)
                assert abs(u[:,5]).max()<1.e-10 and abs(u).max()<=.8
                if alt['changed']:
                    assert legal==alt['legal'] and onset==alt['onset'] and alt['source']==gate.source
                    until = min(end or len(u),onset+32)
                    np.testing.assert_allclose(u[:until],point('nearest')['actions'][:until],atol=1.e-10,rtol=0.)
                touch = any(e['kind']=='contact' and e['side']==1 for e in a.events)
                assert touch or not legal
                rows.append(dict(launch=first['launch'],stock=first['legal'],early=legal,contact=touch,
                            changed=alt['changed'],cue=cue,onset=onset,hash=live.digest_json(u.tolist())))
    return rows,process_time()-start


def summary(rows):
    assert len(rows)==len(set(r['launch'] for r in rows))==16
    assert sum(r['changed'] for r in rows)==3
    missed = sum(not (r['stock'] or r['early']) for r in rows)
    return dict(stock=sum(r['stock'] for r in rows),early=sum(r['early'] for r in rows),
                contact=sum(r['contact'] for r in rows),ceiling=len(rows)-missed,
                rescued=sum(r['early'] and not r['stock'] for r in rows),
                displaced=sum(r['stock'] and not r['early'] for r in rows),retire_pair=missed>=2)


if __name__=='__main__':
    assert all(digest(k)==h for k,h in _read(DATA)['pins'].items())
    files = {DATA,Path(__file__),ROOT/'PROTOCOL.md',test.BANK,test.motor.BANK}
    files.update(Path(m.__file__) for m in (games,test,test.runtime,test.motor,cap))
    with mp.get_context('spawn').Pool(4) as pool:
        out = pool.starmap(run,list(enumerate(sorted(os.sched_getaffinity(0))[:4])))
    rows = [r for group,_ in out for r in group]
    result = summary(rows)
    print(result)
    _write(ROOT/'results.json',dict(rows=rows,summary=result,cpu=sum(cpu for _,cpu in out),
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
