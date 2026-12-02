"""Matched-initial-state dry contrast for the two archived largest-motion donor examples."""
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from . import tt312_public_low_overlap as pre
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

PLAN=pre.ROOT/'dry-protocol.json'
RESULT=pre.ROOT/'dry-results.json'


def seal():
    v=next(k for k in _read(pre.RESULT)['targets'] if k['target'][1]==9432)
    if v['earliest_pass'] is not None:
        raise ValueError('Dry check only on the negative distinctness gate')
    slots=[]
    for record in v['checked_cues']:
        for q in record['separate_attained_phases']:
            slots.append((q['delta_blade_m'],q,record))
    _,contrast,q=max(slots,key=lambda v:v[0]);pair=[contrast[k] for k in ('first','second')]
    inputs=(pre.PLAN,pre.RESULT,Path(__file__),*pre.SOURCES.values())
    p=dict(schema='tt312-observed-vs-causal-dry-authority-v1',target=v['target'],source_cue=q['target'],
           paired_observed_relative_motion=contrast,groups=[k for k in q['gated_by_release'] if k['spec'] in pair],
           inputs={str(f):_hash(f) for f in inputs},steps=pre.WINDOW,
           rule='Single predeclared largest observed blade-displacement contrast from the sealed failed support test. '
                'Replay the identical actual target prefix twice and issue six ordinary rail-clipped reference '
                'controls relative to the same encoder and reference state, aligned by each lawful camera lead. '
                'End before physical ball contact, with no reward, new offer, held claim or alteration to the sealed gate.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Already sealed matched dry assignment differs')
    if not PLAN.exists():
        _write(PLAN,p)
    return p


def dry():
    p=seal(); spec={pre.spec(v):v for v in pre.checked()['cases']}
    s,i,leg=p['target']; d=_read(pre.SOURCES[s]); c,r=pre.point(d,i); t=p['source_cue']['t']; label=spec[(s,i,leg)]
    started=process_time();rows=[]
    for dnr in p['groups']:
        other,ident,which=dnr['spec']; doc=_read(pre.SOURCES[other]); _,rr=pre.point(doc,ident)
        a0=dnr['cue']['t']; timing=dnr['cue']['forecast'][-1];lt=p['source_cue']['forecast'][-1]
        with pre.optic.fast_bounce.enabled(),pre.optic.stock.centered(d['ready']),closing(pre.far.arena()) as a:
            indices=a._arm_ids[1][2];scale=a.control_dt/a.model.opt.timestep
            step=a._joint_increments[indices]*scale;lo,hi=a._joint_low[indices],a._joint_high[indices]
            series=pre.ref_tape(rr,doc['ready'],step,lo,hi)[a0:,:5]
            keys=np.arange(len(series)); series-=series[:1].copy()
            a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);ref=np.asarray(d['ready']).copy()
            for u in r['actions'][:t]:
                a.exchange(u,pre.optic.stock.FAR_COMMAND);ref=np.clip(ref+np.asarray(u)*step,lo,hi)
            now=a.data.time; want=digest_json([e for e in r['events'] if e['time']<=now+1e-10])
            if want!=digest_json(a.events) or any(abs(a.joints[:5]-p['source_cue']['q'])>1e-9):
                raise ValueError('Dry start must be same measured encoder and native prefix')
            if np.max(abs(ref[:5]-a.joints[:5]-p['source_cue']['lag']))>1e-11:
                raise ValueError('Dry contrast did not start from the same reference lag')
            blade=a.model.geom('learner_racket').id
            def state():
                return dict(encoder=a.joints[:5].tolist(),blade_center=a.data.geom_xpos[blade].tolist(),
                            blade_normal=a.data.geom_xmat[blade].reshape(3,3)[:,2].tolist(),ball_native=a.ball.tolist(),
                            local_clock_s=float(a.data.time-now))
            begin=state();n=len(a.events);initial=ref.copy();trace=[]
            for j in range(p['steps']):
                tau=j*timing/lt
                want=initial.copy();want[:5]+=np.array([np.interp(tau,keys,series[:,k]) for k in range(5)])
                u=np.clip((np.clip(want,lo,hi)-ref)/step,-.8,.8)
                a.exchange(u,pre.optic.stock.FAR_COMMAND);ref=np.clip(ref+step*u,lo,hi)
                trace.append(dict(control=u.tolist(),attained=state()))
            fresh=a.events[n:]
            if any(e.get('side')==1 and e['kind'] in ('legal_return','contact') for e in fresh):
                raise ValueError('Dry contrast touched the ball or accidentally created new credit')
            rows.append(dict(donor=dnr['spec'],source_before=begin,physical_after=state(),controls=trace,
                             exact_same_native_prefix=digest_json(a.events[:n]),direct_contact_or_credit=0))
    if rows[0]['source_before']!=rows[1]['source_before']:
        raise ValueError('The two dry body motions do not start at a truly identical physical point')
    a,b=[r['physical_after'] for r in rows]; x=np.asarray(a['blade_center'])-b['blade_center']
    f=np.asarray(a['blade_normal']); g=np.asarray(b['blade_normal']);sign=np.sign(f@g); n=f+sign*g;n/=np.linalg.norm(n)
    dist=dict(native_difference_xyz_m=x.tolist(),native_distance_m=float(np.linalg.norm(x)),
              native_tangent_distance_m=float(np.linalg.norm(x-(x@n)*n)),
              encoder_rms_rad=float(np.sqrt(np.mean((np.asarray(a['encoder'])-b['encoder'])**2))))
    _write(RESULT,dict(plan_sha256=_hash(PLAN),scope='Observation followed by matched-state open-loop body-only dry check.',
                       measured=dist,branches=rows,sealed_preflight_pass_unchanged=False,cpu_s=process_time()-started))
    print('TT312 matched-state six-tick dry contrast',dist,flush=True)


if __name__=='__main__':
    dry()
