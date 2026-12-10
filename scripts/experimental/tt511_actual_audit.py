"""Factual paired motion, public departure and reward audit; no new physics."""
from pathlib import Path

import numpy as np

from . import tt511_physical_course as study
from .tt4_transfer_trial import _hash, _read, _write


def separation(record):
    contact=record['target_contact']
    if not contact:return None
    return next((dict(time=e['time'],velocity=e['velocity'])for e in record['events']
        if e['kind']=='separation'and e.get('collider')=='learner_racket'and
        contact['time']<=e['time']<contact['time']+.1),None)


def public_plane(record, plane=-.65):
    rows=[r for r in record['public']if r['t']%2==0 and r['x']is not None and r['x'][4]>.7]
    for i in range(len(rows)-1):
        if not rows[i]['x'][1]<=plane<=rows[i+1]['x'][1]:continue
        part=rows[max(0,i-1):min(len(rows),i+3)]
        if len(part)<3:continue
        times=np.array([r['t']/60 for r in part]);pos=np.array([r['x'][:3]for r in part])
        if np.max(np.diff(times))>.051 or np.any(np.diff(pos[:,1])<=0):continue
        center=times.mean();t=times-center
        fit=np.linalg.lstsq(np.c_[np.ones(len(t)),t,.5*t*t],pos,rcond=None)[0]
        roots=np.roots([.5*fit[2,1],fit[1,1],fit[0,1]-plane])
        roots=[float(z.real)for z in roots if abs(z.imag)<1.e-8 and t.min()<=z.real<=t.max()]
        if not roots:continue
        stamp=min(roots,key=abs);v=fit[1]+stamp*fit[2]
        return dict(plane_y=plane,time=center+stamp,velocity_world=v.tolist(),
            ticks=[r['t']for r in part],positions=pos.tolist(),
            native_contact_time_used=False)
    return None


def span(original,changed):
    a,b=(r['native_geometry_audit_only']for r in (original,changed))
    times=np.asarray([r['time']for r in a]);bt=np.asarray([r['time']for r in b])
    end=min(r['target_contact']['time']for r in (original,changed)if r['target_contact'])
    keep=(bt>=times[0])&(bt<=min(end,times[-1]));bt=bt[keep]
    if not len(bt):return {}
    pos=np.asarray([r['center']for r in a]);normal=np.asarray([r['normal']for r in a])
    compare_pos=np.column_stack([np.interp(bt,times,pos[:,i])for i in range(3)])
    compare_n=np.column_stack([np.interp(bt,times,normal[:,i])for i in range(3)])
    compare_n/=np.linalg.norm(compare_n,axis=1)[:,None]
    changed_pos=np.asarray([r['center']for r in b])[keep]
    changed_n=np.asarray([r['normal']for r in b])[keep]
    frame=study.action.axes(np.asarray(original['cue']['x']))
    delta=(changed_pos-compare_pos)@frame.T
    angle=np.degrees(np.arccos(np.clip(abs(np.sum(compare_n*changed_n,axis=1)),-1.,1.)))
    return dict(maximum_precontact_transverse_m=float(np.linalg.norm(delta[:,:2],axis=1).max()),
        maximum_precontact_longitudinal_m=float(abs(delta[:,2]).max()),
        maximum_precontact_normal_deg=float(angle.max()),
        span_end_s=end)


def main():
    p=study.check();root=study.ROOT;rows=[];export=[]
    for case in p['cases']:
        for family in ('tilt','drive'):
            zero=root/f"case-{case['index']}-{family}-{0.:+.3f}.json.gz"
            if not zero.exists():continue
            original=_read(zero)
            for path in sorted(root.glob(f"case-{case['index']}-{family}-*.json.gz")):
                altered=_read(path)
                if not altered['amount']:continue
                metrics=study.compare(original,altered);metrics.update(span(original,altered))
                ao,bo=separation(original),separation(altered)
                if ao and bo:
                    dv=np.asarray(bo['velocity'])-np.asarray(ao['velocity'])
                    metrics['native_separation_velocity_delta_audit_only']=dv.tolist()
                time=altered['target_contact']['time']if altered['target_contact']else None
                material=[r for r in altered['moves']if max(abs(np.asarray(r['actually_issued_delta'])))>.03]
                metrics['first_material_lead_clocks_audit_only']=None if not material or time is None else time*60-material[0]['t']
                pair=dict(id=case['card']['id'],case=case['index'],kind=case['kind'],leg=case['leg'],
                    family=family,amount=altered['amount'],source=str(path),source_sha256=_hash(path),
                    metrics=metrics,original_public_departure=original['departure'],
                    altered_public_departure=altered['departure'],
                    original_native_separation_audit_only=ao,altered_native_separation_audit_only=bo)
                pair['target_outcome_resolved']=bool(altered['target']and altered['target']['reward']is not None)
                pair['full_point_terminated']=any(e['kind']in('point','let','timeout')for e in altered['events'])
                pair.update(original_public_plane=public_plane(original),altered_public_plane=public_plane(altered))
                rows.append(pair)
                a,b=np.asarray(original['actions']),np.asarray(altered['actions']);n=min(len(a),len(b))
                diff=np.flatnonzero(np.max(abs(a[:n]-b[:n]),axis=1)>1.e-12)
                k=int(diff[0])if len(diff)else None
                state=None
                if k is not None:
                    x,y=original['public'][k],altered['public'][k]
                    if any(x[v]!=y[v]for v in ('x','q','ref')):raise ValueError('First differing command does not have identical actual public state')
                    state={v:x[v]for v in ('x','q','ref')}
                export.append(dict(release=case['card']['id'],leg=case['leg'],
                    onset=altered['cue'],first_distinguishing_index=k,
                    first_distinguishing_public=state,
                    first_commands=None if k is None else [a[k].tolist(),b[k].tolist()],
                    primitive=dict(family=family,sign=int(np.sign(altered['amount'])),size=abs(altered['amount']),
                        units='radians of requested face slope'if family=='tilt'else 'metres of requested normal drive',
                        intended_duration='Observed receive span; current optical progress ramp and observed outward handoff, not a fixed-time impulse',
                        handoff='First observed outward vy>.7; same TT503 then resumes',
                        feedback_law_sha256=_hash(Path(study.action.__file__))),
                    labels=dict(original_legal=metrics['original_legal'],legal=metrics['legal'],answered=metrics['powered']),
                    action_is_multiclock_feedback_option=True,one_step_impulse_label=False,
                    source=str(path),source_sha256=_hash(path)))
    _write(root/'paired-audit.json',dict(rows=rows,simulator_readouts_audit_only=True,
        positive_mode_preserves_center_at_every_time=False,
        warning='Mapped extra target displacement does not bound full closed-loop induced movement; actual excursions separately reported.'))
    _write(root/'mode-contrasts.json.gz',dict(rows=export,
        attribution='Labels belong to the whole defined feedback mode, not merely its first differing signed command.',
        hidden_native_observations_in_policy=False))
    data=[r for r in rows if r['family']=='tilt'and r['amount']in(.04,.08)]
    dose=[]
    for amount in (.04,.08):
        relevant=[r for r in data if r['amount']==amount]
        dose.append(dict(amount=amount,training_receipts=len(relevant),legal=sum(r['metrics']['legal']for r in relevant),
            answered=sum(r['metrics']['powered']for r in relevant),
            rescued=[r['id']for r in relevant if not r['metrics']['original_legal']and r['metrics']['legal']and r['metrics']['powered']],
            protected_lost=[r['id']for r in relevant if r['metrics']['original_legal']and not r['metrics']['legal']]))
    best=max(dose,key=lambda d:(d['legal'],-abs(d['amount'])))
    _write(root/'first-pass-dose.json',dict(family='tilt',amount=best['amount'],unit='radians',
        learned_from_actual_rewards=True,observations=dose,context_selector_fitted=False,
        decision='Most actual legal returns among settings admitted by both protected contact tests; smaller magnitude breaks ties.',
        deployment_scope='A frozen acquisition dose, not independently qualified global usage.',
        source_sha256=_hash(Path(study.action.__file__))))
    print('actual dose',dose,flush=True)


if __name__=='__main__':main()
