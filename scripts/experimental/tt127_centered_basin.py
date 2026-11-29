"""Check whether actual centered rim scores are usable beyond their source tape."""

import argparse
from pathlib import Path

import numpy as np

from . import tt127_clamp_continuation as walk
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt4_transfer_trial import _hash, _read, _write

mpc,donor,tape,qual=walk.mpc,walk.donor,walk.tape,walk.qual
ROOT=walk.ROOT
PLAN=ROOT/'center-basin.protocol.json'
OPTICAL=ROOT/'center-optical.json.gz'
BASIN=ROOT/'center-basin.json.gz'
VERIFY=ROOT/'center-basin-witnesses.json.gz'
SCALE=np.array([.034,.030,.020,.17])


def saved():
    d=_read(walk.WITNESS)
    source=next(r for r in _read(donor.DONORS)['rows'] if r['case']['id']==9254)
    spec=source['case']
    c,old,anchor=qual.get(_read(Path(spec['source'])),spec)
    direct=[r for r in d['rows'] if r['arm']=='direct' and r['id']==9254]
    if not d['complete'] or len(direct)!=2 or c['opening']!='random':
        raise ValueError('Require the two independently replayed centered direct witnesses')
    return c,old,anchor,direct


def contract():
    c,_,_,_=saved()
    original=np.asarray(draw(c,0,'random',None)[0])
    rng=np.random.default_rng(1279254)
    seeds=rng.choice(2**30,20480,replace=False)
    probes=[]
    for s in seeds:
        target=np.asarray(draw(dict(c,seed=int(s)),0,'random',None)[0])
        diff=target-original
        probes.append((float(np.linalg.norm(diff/SCALE)),int(s),target.tolist(),float(diff[0])))
    picks=[]
    for sign in (-1,1):
        ranked=sorted(r for r in probes if r[3]*sign>0. and r[1]!=c['seed'])
        for j in (0,1,2,3,5,8):
            d,s,g,_=ranked[j]
            picks.append(dict(seed=s,target=g,normalized_distance=d,requested_x_direction=sign))
    p=dict(schema='centered-actual-rim-basin-1',input=_hash(walk.WITNESS),same_opening=9254,
           independent_seed_order=sorted(picks,key=lambda x:x['normalized_distance']),
           original_goal=original.tolist(),scale=SCALE.tolist(),clock_shifts=[-1,1],
           note='A single measured opening, other physical random far aims chosen by closeness of pre-drawn '
                'goals only without looking at results. Same law and normal native opponent. Independent draws '
                'are local robustness probes, not independent held releases. No reseeding or adapting the '
                'acting command after an exact branch has started. No RGB qualification unless independent '
                'native perturbations first establish a meaningful basin.')
    if not PLAN.exists():_write(PLAN,p)
    if _read(PLAN)!=p:raise ValueError('Changed planned local basin')
    return p


def optical():
    p=contract()
    if OPTICAL.exists():return
    c,old,anchor,direct=saved()
    ready,_=donor.receipt()
    output=[]
    with walk.lateral.fixture.school.enabled(),mpc.centered(ready[0.]):
        a=mpc.arena()
        cam,rig,*_=mpc.resources(a)
        try:
            for r in direct:
                native=r['physical']
                moves=native['commands']
                seen,hits=donor.capture(a,cam,rig,c,old,anchor,moves)
                if digest_json(a.events)!=r['event_sha256']:
                    raise ValueError('Causal observation changed the centered scored motion')
                depart=next(k for k in native['events'] if k['kind']=='separation' and k['collider']=='rival_racket')
                before=next(i for i,(u,v) in enumerate(zip(moves,old['actions'])) if u!=v)
                first=next((i for i,v in enumerate(seen) if v['time']>=depart['time'] and v['rgb_pv'] is not None
                            and v['rgb_pv'][4]<-.96),None)
                changed_q=np.asarray(seen[before]['q'])
                target=hits[0] if hits else r['impact']
                output.append(dict(candidate=r['candidate'],first_different_tick=before,
                                   first_inbound_rgb_tick=first,actual_far_separation_s=depart['time'],
                                   actual_contact_s=target['time'],frames=seen,hit=target,
                                   encoder_at_first_change=changed_q.tolist(),native_sha256=r['event_sha256']))
                print('causal optical',r['candidate'],before,first,target['time'],flush=True)
        finally:cam.close();a.close()
    _write(OPTICAL,dict(protocol=_hash(PLAN),rows=output))


def neutral(a,c,old,anchor):
    tape.setup(a,c,old,anchor)
    for _ in range(190):
        _,_,done,cap,_=a.exchange(walk.ZERO,mpc.FAR_COMMAND)
        d=a.point_placements()['delivered']
        if done or cap or (d and d[0]['near_bounce'] and d[0]['receive_line']):break
    p=a.point_placements()
    return p['delivered'][0] if p['delivered'] and p['delivered'][0].get('receive_line') else None


def summarized(a,clear,c,old,anchor,u):
    r=tape.matched_motion(a,c,old,anchor,u+[walk.ZERO]*155,clear)
    hit=r.get('contact')
    return dict(same=r['same'],legal=r['landed'],answered=r['answered'],
                penetration=r['clearance']['penetration_samples'],clearance=r['clearance'],
                radius_mm=None if hit is None else 1000*hit['radial_m'],depart=r['depart'],
                events_digest=digest_json(r['events']),offer=r['placements']['delivered'][:2])


def phase(a,clear,c,old,anchor,direct,opt):
    out=[]
    for candidate in direct:
        u=candidate['physical']['commands']
        o=next(r for r in opt['rows'] if r['candidate']==candidate['candidate'])
        first=o['first_inbound_rgb_tick'];start=o['first_different_tick']
        if first is not None:
            moves=old['actions'][:first]+u[first:]
            out.append(dict(candidate=candidate['candidate'],case='ordinary-until-first-inbound-RGB',tick=first,
                            outcome=summarized(a,clear,c,old,anchor,moves)))
        for n in (-1,1):
            moves=[walk.ZERO]*(start+n)+u[start:]
            out.append(dict(candidate=candidate['candidate'],case='same-incoming-clock-shift',ticks=n,
                            outcome=summarized(a,clear,c,old,anchor,moves)))
    return out


def basin():
    p=contract()
    c,old,anchor,direct=saved()
    opt=_read(OPTICAL)
    ready,_=donor.receipt()
    o=anchor['offer']['receive_line']
    d=_read(BASIN) if BASIN.exists() else dict(protocol=_hash(PLAN),rows=[],complete=False)
    if d['protocol']!=_hash(PLAN):raise ValueError('Changed local physical protocol')
    with walk.lateral.fixture.school.enabled(cameras=False),mpc.centered(ready[0.]):
        a=mpc.arena(width=64,height=48)
        cad=mpc.arena(width=64,height=48,detail='cad')
        guard=qual.GripClearance(cad.model,stock=True)
        try:
            if 'timing' not in d:
                d['timing']=phase(a,guard,c,old,anchor,direct,opt)
                _write(BASIN,d)
                print('timing',[(r['case'],r.get('ticks'),r['outcome']['legal'],r['outcome']['answered']) for r in d['timing']],flush=True)
            for q in p['independent_seed_order'][len(d['rows']):]:
                card=dict(c,seed=q['seed'])
                seed=dict(anchor,seed=q['seed'])
                offer=neutral(a,card,old,seed)
                if offer is None:
                    d['rows'].append(dict(probe=q,offer=None,actual=[]))
                else:
                    l=offer['receive_line']
                    delta=(np.asarray(l['xyz'])-o['xyz']).tolist()
                    dv=(np.asarray(l['velocity'])-o['velocity']).tolist()
                    when=offer['far_contact']['time']-anchor['offer']['far_contact']['time']
                    actual=[dict(candidate=s['candidate'],
                                 **summarized(a,guard,card,old,dict(seed,offer=offer),s['physical']['commands'])) for s in direct]
                    if not all(z['same'] for z in actual):raise ValueError('The new candidate changed its neutral actual offer')
                    d['rows'].append(dict(probe=q,offer=offer,delta_x_y_z_m=delta,delta_v_m_s=dv,
                                          far_contact_time_delta_s=when,actual=actual))
                _write(BASIN,d)
                r=d['rows'][-1]
                print('new draw',q['seed'],r.get('delta_x_y_z_m'),[(z['legal'],z['answered'],z['radius_mm']) for z in r['actual']],flush=True)
        finally:a.close();cad.close()
    d['complete']=True
    _write(BASIN,d)


def verify():
    p=contract()
    d=_read(BASIN)
    if not d['complete'] or d['protocol']!=_hash(PLAN):raise ValueError('Complete the local perturbation screen')
    c,old,anchor,direct=saved()
    ready,_=donor.receipt()
    witnesses=[]
    with walk.lateral.fixture.school.enabled(cameras=False),mpc.centered(ready[0.]):
        a=mpc.arena(width=64,height=48)
        cad=mpc.arena(width=64,height=48,detail='cad')
        clear=qual.GripClearance(cad.model,stock=True)
        try:
            for row in d['rows']:
                for v in row['actual']:
                    if not v['answered'] or v['penetration']:continue
                    card=dict(c,seed=row['probe']['seed'])
                    same=dict(anchor,seed=row['probe']['seed'],offer=row['offer'])
                    src=next(s for s in direct if s['candidate']==v['candidate'])
                    u=src['physical']['commands']
                    r=tape.matched_motion(a,card,old,same,u+[walk.ZERO]*155,clear)
                    if not qual.received(r) or digest_json(r['events'])!=v['events_digest']:
                        raise ValueError('Physically new neighboring offer was not repeatable')
                    witnesses.append(dict(seed=card['seed'],candidate=v['candidate'],physical=r,
                                          impact=walk.impression(a,card,old,same,r)))
                    print('neighbor replay',card['seed'],v['candidate'],r['contact']['radial_m'],flush=True)
        finally:a.close();cad.close()
    _write(VERIFY,dict(protocol=_hash(PLAN),basin=_hash(BASIN),source_gate=len(p['independent_seed_order']),rows=witnesses))


if __name__=='__main__':
    pp=argparse.ArgumentParser(description=__doc__)
    pp.add_argument('stage',choices=('plan','optical','basin','verify'))
    a=pp.parse_args()
    dict(plan=contract,optical=optical,basin=basin,verify=verify)[a.stage]()
