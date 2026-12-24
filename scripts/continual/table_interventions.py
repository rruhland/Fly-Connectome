"""CL840. Collect matched single-action contrasts in the native training simulator."""
from collections import Counter
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import phase_transfer as source

ROOT=Path('artifacts/cl840_table_interventions')
PRACTICE=ROOT.parent/'cl636_action_sense'
STEP=.8*source.STRIDE


def references(initial,u):
    ref=[np.asarray(initial)[1:4]]
    for row in np.asarray(u):
        ref.append(np.clip(ref[-1]+row[1:4]*source.STRIDE,source.LOW,source.HIGH))
    return np.array(ref)


def variants(row):
    # Tick t reads q[t], ref[t] before issuing the change to ref[t+1].
    u=np.array(row['u'][-1])
    ref=references(row['ref'],u)
    for j,t in enumerate((5,13,21,29)):
        axis=(row['id']+row['leg']+j)%3
        for period in (1,2):
            for sign in (-1,1):
                v=u.copy()
                v[t,1+axis]+=.2*sign
                v[t+period,1+axis]-=.2*sign
                reason=None
                if t+6>=row['steps'][-1]:
                    reason='short'
                elif abs(v).max()>.8:
                    reason='limit'
                else:
                    expected=ref.copy()
                    expected[t+1:t+1+period,axis]+=sign*.25*STEP
                    if abs(references(row['ref'],v)-expected).max()>1.e-12:
                        reason='stop'
                yield (t,axis,period,sign),v,reason


def run(slot):
    from . import action_sense as practice
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as tt
    sys.setrecursionlimit(6000)
    start=process_time()
    core=sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    src=PRACTICE/f'case-{slot}.json.gz'
    doc=json.load(gzip.open(src))
    records=[]
    excluded=Counter()
    engine=practice.engine
    arena,hand,sim,stock,guard=engine.access.setup(tt,core,np.zeros(3))
    try:
        with tt.L.P.S.C.NEAR.local.partner.enabled([]),tt.L.P.T.course(arena):
            for case,row in zip(practice.records(slot,set()),doc['rows'],strict=True):
                (s,p,tick,j,r,h),key,tapes,_,_=case
                assert (row['id'],row['leg'])==(p['card']['id'],j)
                cut=long.P.cache._Cut(s['state'],False,(np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0]))
                base=np.array(row['u'][-1])
                # CL636 stores issued actions, with zeros after native termination.
                end=row['steps'][-1]
                np.testing.assert_array_equal(base[:end],tapes[-1,:end])
                assert not base[end:].any()
                valid=[]
                for info,u,reason in variants(row):
                    if reason is not None:
                        excluded[reason]+=1
                    else:
                        valid.append((info,u))
                def actor(u):
                    return lambda i,q,ref:u[i]
                policies=[actor(base)]+[actor(u) for _,u in valid]
                out,rates,q,length=practice.fork.evaluate(long,sim,arena,cut,policies)
                n=length[0]
                assert n==row['steps'][-1] and bool(out['legal'][0])==(row['side'][-1]!=0)
                np.testing.assert_allclose(q[0,:n],np.array(row['q'][-1])[:n],atol=1.e-10,rtol=0)
                contrasts=[]
                for i,((t,a,period,sign),v) in enumerate(valid,1):
                    assert np.array_equal(q[i,:t+1],q[0,:t+1])
                    assert np.array_equal(rates[i,:length[i]],v[:length[i]])
                    if t+6>=length[i]:
                        excluded['truncated']+=1
                        continue
                    contrasts.append(dict(t=t,axis=a,period=period,sign=sign,
                                          q=q[i,t:t+7,1:4].tolist(),legal=bool(out['legal'][i])))
                records.append(dict(id=row['id'],leg=j,legal=bool(out['legal'][0]),contrasts=contrasts))
                print(slot,len(records),len(contrasts),flush=True)
    finally:
        arena.close()
        stock.close()
    d=dict(slot=slot,sha256=sha256(src.read_bytes()).hexdigest(),records=records,excluded=excluded)
    assert sum(len(r['contrasts']) for r in records)+sum(excluded.values())==16*len(records)
    data=json.dumps(d,allow_nan=False,separators=(',',':')).encode()
    (ROOT/f'table-{slot}.json.gz').write_bytes(gzip.compress(data,mtime=0))
    print('CPU',slot,process_time()-start,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
