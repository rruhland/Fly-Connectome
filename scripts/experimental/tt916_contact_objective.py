"""Does preferring any separation to a miss expose legal high movements?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt915_high_rehearsal as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt916_contact_objective')
PLAN = ROOT/'protocol.json'
original = B.P.cost


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(B.ROOT/'summary.json')
    assert s['correct']==[11,7] and s['saves']==0
    files = [Path(__file__),Path(B.__file__),B.PLAN,B.ROOT/'summary.json']
    p = _read(B.PLAN)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='Same 19 TT915 public preparations, same candidate '
        'budget, same random draws and challenges. Intervene on nominal '
        'fault loss. Every separated hit beats every miss. Among separated '
        'faults prefer departure velocity closer to a ballistic 0.6 s '
        'return to the far half center. Among misses prefer smaller '
        'distance to paddle. Keep legal ranks and actual awards unchanged. '
        'Compare contact rate on consecutive training rounds. '
        'Rehearsal diagnostics only.',
        gate='Require at least three additional robust legal movements '
        'for native reissue. Otherwise stop local twenty-tick search.')
    _write(PLAN,p)


def objective(scores,response):
    loss,legal = original(scores,response)
    separated = response[:,1]>0
    v = response[:,2:5]
    target = (np.array([0.,.685,.779])-response[:,5:8])/.6
    target[:,2] += .5*9.81*.6
    error = np.linalg.norm(v-target,axis=1)
    touch = 10*error/(1+error)
    miss = 20+10*np.minimum(2.,response[:,0])
    return np.where(legal,loss,np.where(separated,touch,miss)),legal


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    B.compiled()
    B.U.init()
    m = B.V.motor('paired')
    now = process_time()
    rows = []
    for i,(r,w,tape) in enumerate(B.samples()):
        if r['paid']:
            continue
        record = []
        for altered in (False,True):
            d,args = B.prepare(m,w,tape)
            rounds = []
            def measure(scores,response):
                loss,ok = (objective if altered else original)(scores,response)
                rounds.append(dict(hits=int(sum(response[:,1]>0)),legal=int(sum(ok))))
                return loss,ok
            with patch.object(B.P,'cost',measure):
                z = B.search(d,args,np.random.default_rng(p['seed']+i))
            if not altered:
                assert z==_read(B.ROOT/'summary.json')['rows'][i]['repair']
            record.append(dict(rounds=rounds,repair=z))
        rows.append(dict(r,n=i,variants=record))
        print(i,[v['repair']['robust'] for v in record],flush=True)
    s = [sum(v['variants'][j]['repair']['robust'] for v in rows) for j in range(2)]
    hits = [[sum(r['variants'][j]['rounds'][i]['hits'] for r in rows) for i in range(3)] for j in range(2)]
    print(s,hits)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,saves=s,hits=hits,
        advance=s[1]>=s[0]+3,cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
