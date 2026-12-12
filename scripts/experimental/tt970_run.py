"""Scope TT970 opponent helper storage to just one launch for each snapshot."""
import sys
import numpy as np
from time import process_time
from pathlib import Path
from .tt970_pose_coach import A,D,W,S,PLAN,path,search,U,_hash,_read,_write


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    ik = W.Faces(a)
    for i,b in enumerate(p['jobs']):
        with D.course(a),S.C.NEAR.local.partner.enabled([]):
            if i%2!=slot:
                continue
            f = path(i)
            if not f.exists():
                t = process_time()
                z = _read(U.path(i))
                pt = A.episode(b)
                k = b['k']
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for u in pt['actions'][:z['start']]:
                    end,cap,_ = A.O.advance(a,np.asarray(u))
                    assert not end and not cap
                assert np.array_equal(a.joints,pt['windows'][k]['pre'][0]['q'])
                origin = A.O.save(a)
                r = search(a,ik,z,p['seed']+i)
                if 'tape' in r:
                    arrival = A.J.K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
                    r['confirm'] = A.O.branch(dict(leg=k,arrival=arrival),origin,np.array(r['tape']))
                _write(f,dict(protocol=_hash(PLAN),c=b,cpu=process_time()-t,**r))
            v = _read(f)
            assert v['protocol']==_hash(PLAN)
            print(i,[r['touch'] for r in v['history']],v.get('confirm',{}).get('legal'),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
