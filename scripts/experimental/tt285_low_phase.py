"""Try a paid low-stroke phase plateau on the same actual arrival."""

import argparse
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt280_short_low_audit as low
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit as score
from .tt29_rally_physics import BladeIK
from .tt4_transfer_trial import _hash, _read, _write
from .tt38_joint_mpc import LEASE

ROOT = Path('artifacts/tt285_low_phase')
PLAN = ROOT / 'protocol.json'
PAID = (9550, 2)
SOURCE, ROUTINE = 14411, 2721
DT = 1./60.
PLATEAU_CAP = 13


def learned_plateau():
    observed=_read(low.ROOT/'donor-9550-lesson.json')
    bank=_read(low.ROOT/'before-low.json.gz')
    a=next(x for r in bank['rows'] if r['card']['id']==PAID[0] for x in r['arrivals'] if x['leg']==PAID[1])
    if not a['paid'] or not 1.1<observed['optical']['outbound'][1] or not a['touched']:
        raise ValueError('No actual earned forward donor with observed optical innovation')
    t=observed['observed_time_s']
    x=[v for v in a['public'] if v['tick']*DT<=t and v['tick']*DT>=t-(PLATEAU_CAP+1)*DT]
    held=[]
    for k in range(5):
        latest=x[-1]['reference'][k]
        ticks=[]
        for w in reversed(x[-PLATEAU_CAP:]):
            if abs(w['u'][k])>.035 or abs(w['q'][k]-x[-1]['q'][k])>.014:
                break
            ticks.append(w['tick'])
        held.append(dict(axis=k,steps=len(ticks),measured_ticks=list(reversed(ticks)),last_reference_rad=latest))
    best=max(held,key=lambda k:k['steps'])
    if best['steps']<7 or sum(x['steps']==best['steps'] for x in held)!=1:
        raise ValueError('The reached paid movement does not isolate a sustained phase')
    return dict(source=observed['donor'],fitted_encoders=held,axis=best['axis'],
                at_least_steps=best['steps'],anchor_rad=best['last_reference_rad'],
                earned_observed_dz_m=observed['learned_dz_m'], observed_speed_mps=observed['optical']['outbound'])


def imminent(x, preceding, blade, normal, ref, lesson):
    """A two-frame low encounter relative to the occupied task pose, not a fixed plane."""
    if (x is None or preceding is None or not -1.235<x[1]<-.92 or not -4.35<x[4]<-2.50
            or x[2]<.89 or preceding[4]>-2.2 or normal[1]<.54):
        return None
    if abs(ref[lesson['axis']]-lesson['anchor_rad']) > .070:
        return None
    time, p=min(((float(t),low.forecast(np.asarray(x),t)) for t in np.linspace(.095,.211,24)),
                key=lambda i:abs((i[1]-blade)@normal-.018))
    d=p-blade
    if (abs(d@normal-.018)>.027 or not .043<abs(p[0])<.273 or abs(d[0])>.090
            or not -.14<d[2]<lesson['earned_observed_dz_m']+.008
            or np.linalg.norm(low.forecast(np.asarray(preceding),time+2.*DT)-p)>.012):
        return None
    return dict(eta_s=time,expected_ball=p.tolist(),current_blade=blade.tolist(),relative=d.tolist(),
                public_state=np.asarray(x).tolist(),reference_rad=float(ref[lesson['axis']]))


def warp(stock, axis, sign):
    # Change progress solely on the donor's attained sustained joint phase.
    # Negative stock motion still moves along the already available descent.
    out=np.asarray(stock).copy()
    out[axis]=np.clip(out[axis]-sign*max(0.,out[axis]),-.8,.8)
    return out


def archive():
    src,ready,selected=low.qualified(low.ROLLS['before'])
    return src,ready,{c['id']:(c,r,b) for c,r,b in selected}


def seal():
    src,_,lib=archive()
    p=dict(schema='tt285-earned-sustained-phase-counterfactual',source=lib[SOURCE][0],routine=lib[ROUTINE][0],
           learned=learned_plateau(),inputs={str(f):_hash(f) for f in (Path(__file__),src,
               low.ROOT/'before-low.json.gz',low.ROOT/'donor-9550-lesson.json',Path(low.opponent.__file__))},
           roles=['exact-stock','delay-earned-phase','advance-same-phase'],proof_only=True,
           method='Repeat the actual launch with the unchanged reactive player. Reissue the archived current '
                  'stock command each tick. Once two public camera packets corroborate a low future arc near '
                  'the measured tool and the earned actuator phase, consume that tick’s archived command '
                  'with the selected joint clock paused or sped up. Other joints and their forward-driving '
                  'phases are literally unchanged. No native contact, release ID, future tape or reach '
                  'certificate in the decision. These are evaluation-only tape counterfactuals, not '
                  'deployment policy. Keep exact measured command differences, legal award, actual reply '
                  'and natural endpoint. One of each sign. Only if distinct legal pay is earned, check '
                  'the existing paid 2721 challenge. No held games in this stage.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Counterfactual scope changed')
    if not PLAN.exists():
        PLAN.parent.mkdir(parents=True,exist_ok=True)
        _write(PLAN,p)
    return p


def receipt(plant, events, physics, chosen, selected, label, release, taken, changes):
    signature=lambda o:digest_json([o['far_contact'],o['near_bounce'],o['receive_line']])
    match=next((x for x in plant['delivered'] if signature(x)==signature(chosen)),None)
    hit=(match or {}).get('near_contact')
    bounce=chosen['near_bounce']['time']
    end=min((hit['time'] if hit else float('inf')),bounce+.50)
    points=[dict(t=v[0],ball=v[1:4],blade=v[7:10],normal=v[10:13],
                 **low.gap(np.asarray(v[1:4])-v[7:10],np.asarray(v[10:13])))
            for v in physics if bounce<=v[0]<=end]
    settled=next((e for e in events if hit and e['time']>=hit['time'] and e.get('collider')=='learner_racket'),None)
    counts=score(events,opening_side=1)
    return dict(label=label, release=release, same_offer=match is not None, leg=selected,
                receipt=None if match is None else signature(match),
                score=[counts['learner'],counts['opponent']],legal=bool(match and match['near_landed']),
                touch=bool(hit),answered=bool(match and match['near_landed'] and len(plant['delivered'])>selected+1),
                actual_departure_mps=None if settled is None else settled['velocity'],
                closest_disk=min(points,key=lambda x:x['disk_gap_m']) if points else None,
                cue=taken,actually_changed=len(changes),terminal_event=events[-1])


def diagnose(card, row, ready, selected, label, sign, lesson):
    physics, camera, controls, changes = [], [], [], []
    taken=None
    with low.stock.centered(ready),closing(low.opponent.arena()) as a:
        cam,rig,stride,lo,hi=low.stock.resources(a)
        eye=low.stock.Vision(rig,a.control_dt,raw=True)
        eye.eye=low.stock.LearnedOptics(eye.eye,low.stock.deck.prior.course.OPTIC)
        ik=BladeIK(a)
        gid=a.model.geom('learner_racket').id
        a.launch(row['shot'],card=card)
        a.partner.reset(seed=card['seed'])
        ref=np.asarray(ready).copy()
        current_notes={n['tick']:n.get('robust',0)>=1 and n.get('chosen') for n in row['searches']}
        last_robust=-100
        chimes={}
        # The native event only filters the separate assay recorder, not the actor.
        chosen=row['placements']['delivered'][selected]
        bounce=chosen['near_bounce']['time']
        local=a._contacts
        def micro(incoming):
            local(incoming)
            if bounce-.19<=a.data.time<=bounce+.57:
                center=a.data.geom_xpos[gid]
                normal=a.data.geom_xmat[gid].reshape(3,3)[:,2]
                physics.append([float(a.data.time),*a.ball,*a.velocity,*center,*normal])
        with closing(cam),patch.object(a,'_contacts',micro):
            for k in range(len(row['actions'])+120):
                if current_notes.get(k):
                    last_robust=k
                q=a.joints
                x=low.stock.observed(eye,k,cam.capture() if not k%2 else None,q)
                if not k%2:
                    chimes[k]=x
                if taken is None and not k%2 and k-last_robust>=LEASE:
                    blade,n=ik.pose(q[:5])
                    cue=imminent(x,chimes.get(k-2),blade,n,ref,lesson)
                    if cue is not None:
                        taken=dict(tick=k,**cue)
                u=np.array(row['actions'][k] if k<len(row['actions']) else np.zeros_like(ref))
                if taken is not None and 0<=k-taken['tick']<lesson['at_least_steps'] and k-last_robust>=LEASE:
                    if x is not None and x[4]<-.90:
                        m=warp(u,lesson['axis'],sign)
                        du=float(np.max(np.abs(np.clip(ref+m*stride,lo,hi)-np.clip(ref+u*stride,lo,hi))))
                        if du>1e-8:
                            changes.append(dict(tick=k,stock=u.tolist(),actual=m.tolist(),max_ref_change_rad=du))
                        u=m
                controls.append(u.tolist())
                if k>=max(0,int(bounce/DT)-5) and k<int(bounce/DT)+40:
                    camera.append(dict(tick=k,q=q.tolist(),reference=ref.tolist(),optical=None if x is None else x.tolist()))
                ref=np.clip(ref+u*stride,lo,hi)
                a.exchange(u,low.stock.FAR_COMMAND)
                if a.terminated or a.truncated:
                    break
            plant=a.point_placements()
            events=a.events
    if sign==0 and (digest_json(events)!=digest_json(row['events']) or
                    digest_json(plant)!=digest_json(row['placements']) or controls!=row['actions']):
        raise ValueError('Stock action/reference parity failed')
    result=receipt(plant,events,physics,chosen,selected,label,card['id'],taken,changes)
    if sign and not result['same_offer'] and changes:
        raise ValueError('Phase change altered the incoming receipt before its control')
    packet=dict(cards=[card],ready=ready,rows=[dict(shot=row['shot'],actions=controls,events=events,
                score=score(events,opening_side=1),placements=plant,
                tt285=dict(cue=taken,changed=changes,physical=physics,public=camera))],
                receipt=result,protocol_sha256=_hash(PLAN))
    _write(ROOT/(label+'.json.gz'),packet)
    print(label,result,flush=True)
    return result


def run():
    p=seal()
    _,ready,lib=archive()
    c,r,_=lib[SOURCE]
    all_results=[]
    for label,sign in zip(p['roles'],(0.,1.,-1.),strict=True):
        path=ROOT/(label+'.json.gz')
        all_results.append(_read(path)['receipt'] if path.exists() else diagnose(c,r,ready,0,label,sign,p['learned']))
    extra=None
    if all_results[1]['legal'] and not all_results[2]['legal']:
        c,r,_=lib[ROUTINE]
        extra=diagnose(c,r,ready,0,'routine-preservation',1.,p['learned'])
    _write(ROOT/'results.json',dict(counterfactuals=all_results,protected=extra,held=[],plan_sha256=_hash(PLAN)))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','run'))
    (seal if a.parse_args().stage=='seal' else run)()
