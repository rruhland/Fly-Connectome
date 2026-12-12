"""Matched native trial of an earlier directly corrected optical swing."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import tt1240_early_forecast as early, tt1219_residual_reach as proof
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

P, control = early.P, early.control
O, S, N, reach = proof.O, proof.S, proof.N, proof.reach
ROOT = Path('artifacts/tt1241_early_center')
PLAN = ROOT/'protocol.json'
ROLES = ('archive','early','small','center','opposite')


def design():
    files = [Path(__file__),Path(early.__file__),Path(proof.__file__),Path(reach.__file__),
        Path(reach.L.__file__),Path(O.__file__),early.PLAN,early.ROOT/'summary.json',proof.PLAN]
    s = _read(early.ROOT/'summary.json')
    p = _read(early.PLAN)
    idx = [i for i,r in enumerate(s['rows']) if early.name(r)!='train' and r['j'] is not None
           and np.linalg.norm(r['all'])>s['threshold']]
    assert len(idx)==7
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _write(PLAN,dict(pins=p['pins'],selected=idx,roles=ROLES,
        method='TT1240 all-attempt prediction above the previously fixed cutoff. All seven '
        'historical alerts were misses. The remaining 43 slow arrivals receive unchanged '
        'commands. At the early trigger commit to the current ten TT766 drives and stop '
        'refreshing. For that commitment aim the face toward the TT1065 projected intersection '
        'for those same drives. Use the TT752 bounded response, preserve orientation near '
        'contact and request a translation no more than 110 mm to leave 20 mm off center. '
        'Compare a fixed 35 mm, opposite sign and no translation. Replay the original game '
        'to each trigger and the original movement from it. All alternatives keep encoder '
        'feedback for ten controls, then hold. Reissue every signed tape in native physics. '
        'No rehearsal in the player. Earlier panels known. No matched changes on corrected TT1205.',
        gate='For the primary translation require at least two rapid saves, another save on '
        'the separate historical panel, no loss on either, and better than unadjusted early '
        'commitment and opposite sign in total. Report first-response evidence only.'))


def edit(m,path,t,axes,error):
    """Bound the inverse for one intended movement with the TT752 orientation constraint."""
    mat,_=reach.L.system(m,t,path)
    radius=np.linalg.norm(error)
    direction=error@axes/max(radius,1.e-8)
    def move(distance):
        target=np.tile(np.r_[distance*direction,np.zeros(3)],len(mat)//6)
        return reach.L.bounded(mat,target).reshape(10,5)
    distance=float(np.clip(radius*.001-.020,0.,.110))
    return move(.035),move(distance),distance


def prepare(motor,arm,w,row,s):
    ticks=w['ticks']
    j=early.onset(ticks)
    assert j==row['j']
    m=early.model(motor,row['early'],ticks[10]['x'])
    x=ticks[j]['x']
    d,path,t,error,axes,key=early.forecast(arm,m,x,ticks[j]['q'],ticks[j-1]['q'],ticks[j]['ref'])
    signal=error+key@np.asarray(s['weights']['all'])
    np.testing.assert_allclose(signal,row['all'],atol=1.e-10,rtol=0.)
    assert np.linalg.norm(signal)>s['threshold']
    small,full,distance=edit(m,path,t,axes,error)
    return m,d,small,full,distance


def setup(pt,k,j):
    a,(_,_,stride,lo,hi)=S.M.WORLD[0]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    ref=np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    w=pt['windows'][k]
    tick=w['t']+j
    for u in pt['actions'][:tick]:
        prev=a.joints.copy()
        end,cap,_=O.advance(a,u)
        assert not end and not cap
        ref=np.clip(ref+stride*u,lo,hi)
    assert a.joints.tolist()==w['ticks'][j]['q'] and ref.tolist()==w['ticks'][j]['ref']
    assert prev.tolist()==w['ticks'][j-1]['q']
    c=dict(leg=k,arrival=reach.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k]))
    state=O.save(a)
    tape=np.array(pt['actions'][tick:pt['credit'][k]['t']+1])
    old=O.branch(c,state,tape)
    assert old['legal']==pt['credit'][k]['legal']
    assert old['ticks']==len(tape)
    return state,c,dict(**old,tape=tape.tolist())


def trial(c,state,arm,m,h,d):
    a,(_,_,stride,lo,hi)=S.M.WORLD[0]
    O.load(a,state)
    prev,ref=np.array(h[0]['q']),np.array(h[1]['ref'])
    tape,observed=[],[]
    for j in range(170):
        q=a.joints.copy()
        if j<28:
            observed.append(dict(q=q.tolist(),x=h[1]['x'] if not j else None))
        u=m.actor.act('optical',d[j],q,prev,ref,m.limits) if j<10 else np.zeros(6)
        if j<10:
            tape.append(u.tolist())
        end,cap,info=O.advance(a,u)
        assert not cap
        prev,ref=q,np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    award=O.rally_outcomes(a.events)[c['leg']]
    assert award['reward'] is not None
    expected=(award['legal'],j+1,digest_json(a.events))
    replay=O.branch(c,state,np.array(tape))
    assert (replay['legal'],replay['ticks'],replay['events'])==expected
    error=P.intercept(arm,observed)
    return dict(**replay,tape=tape,observed=observed,error=error.tolist() if error is not None else None)


def evaluate(a,motor,arm,s,r,i):
    pt=_read(Path(r['file']))['points'][r['point']]
    k,j=r['leg'],r['j']
    w=pt['windows'][k]
    m,d,small,full,distance=prepare(motor,arm,w,r,s)
    state,c,old=setup(pt,k,j)
    h=w['ticks'][j-1:j+1]
    results=[old]
    for command in (d,d+small,d+full,d-full):
        results.append(trial(c,state,arm,m,h,command))
    assert results[1]['tape'][0]==pt['actions'][w['t']+j]
    return dict(protocol=_hash(PLAN),i=i,case=c,distance=distance,d=d.tolist(),
                small=small.tolist(),full=full.tolist(),results=results)


def run():
    p=_read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    s=_read(early.ROOT/'summary.json')
    start=process_time()
    arm=P.model.Arm()
    motor=control.N.T.motor('prior')
    S.C.worker([1])
    a=S.M.WORLD[0][0]
    a.max_steps=1000000
    outputs=[]
    for i,r in enumerate(s['rows']):
        if early.name(r)=='train':
            continue
        active=r['j'] is not None and np.linalg.norm(r['all'])>s['threshold']
        assert active==(i in p['selected'])
        row=dict(i=i,study=r['study'],launch=r['launch'],leg=r['leg'],active=active,
                 legal=[r['paid']]*len(ROLES))
        if active:
            path=ROOT/f'case-{i:03}.json.gz'
            if not path.exists():
                with proof.context(1187 if r['study']==1205 else r['study'])(a), S.C.NEAR.local.partner.enabled([]):
                    z=evaluate(a,motor,arm,s,r,i)
                _write(path,z)
            z=_read(path)
            assert z['protocol']==_hash(PLAN) and z['i']==i
            row.update(digest=_hash(path),legal=[v['legal'] for v in z['results']],
                       hit=[v['hit'] is not None for v in z['results']])
            print(i,r['launch'],row['legal'],row['hit'],round(process_time()-start,2),flush=True)
        outputs.append(row)
    stats={}
    for label in ('rapid','other'):
        subset=[r for r in outputs if early.name(r)==label]
        awards=np.array([r['legal'] for r in subset])
        stats[label]=dict(n=len(subset),changed=sum(r['active'] for r in subset),
                          wins=awards.sum(0).tolist(),saved=(awards&~awards[:,:1]).sum(0).tolist(),
                          lost=(~awards&awards[:,:1]).sum(0).tolist())
    a,b=stats['rapid'],stats['other']
    totals=np.add(a['wins'],b['wins'])
    advance=(a['saved'][3]>=2 and b['saved'][3]>=1 and not a['lost'][3]+b['lost'][3]
             and totals[3]>max(totals[1],totals[4]))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=outputs,stats=stats,
                                   advance=bool(advance),cpu=process_time()-start))
    print(stats,advance)


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run}[step]()
