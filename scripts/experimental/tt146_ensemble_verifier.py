"""Verify immutable commanded alternatives under simultaneous public optical beliefs."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt124_contact_curriculum as common
from . import tt129_commitment as commitment
from . import tt129_reopen as earlier
from . import tt134_teacher_state as fixed
from . import tt134_vertical_receiver as changed
from . import tt141_optical_fusion as fusion
from . import tt142_feedback_impulse as effects
from .tt75_forward_install import Session
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt146_ensemble_verifier')
PLAN, OUT = ROOT / 'protocol.json', ROOT / 'verification.json.gz'
settings_source = Path('artifacts/tt75/protocol.json')
mpc, school, course = common.mpc, common.school, common.course
MODELS = ('nominal','vertical-only','full-pv','horizontal-only')
PRIMARY = MODELS[1]
JITTER_P = np.array([.0018, -.0023, .0028])
JITTER_V = np.array([.023, .043, .073])


def inputs():
    p = _read(earlier.PLAN)
    term = _read(commitment.OUT)
    original = _read(earlier.OUT)
    stock = _read(earlier.tt.PLAN)
    diagnosis = {r['id']:r for r in _read(fixed.OUT)['rows']}
    if not term['complete']:
        raise ValueError('Missing previously scored exact motions')
    for r in term['rows']:
        rc = next(x for x in p['roster'] if x['id']==r['id'])
        history = next(z['arms'][commitment.WHICH] for z in original['rows'] if z['id']==r['id'] and z['stage']=='repeat')
        card = dict(stock['roster'][rc['case']]['card'], reply_seed=rc['reply_seeds'][0])
        expected = diagnosis[r['id']]['states']
        yield dict(key=f'fixed-old-{r["id"]}', card=card, history=history, leg=0, tick=r['tick'],
                   moves=[np.asarray(r['direct_motion'])], physical=[bool(r['actual']['landed'])],
                   expectation=np.r_[expected['public_q'][:3], expected['public_v'][:3]],
                   legacy_bounced=expected['public_bounced'], stored_dense=None)
    for r in _read(changed.OUT)['rows']:
        d=r['decision']
        blob=r['branches']['ordinary-belief']
        if not blob['physical']['landed'] or not blob['physical']['matched_near_bounce']:
            raise ValueError('Missing previously scored fixed paid control')
        yield dict(key=f'changed-paid-{r["id"]}', card=r['card'], history=r['ordinary_full'], leg=0, tick=d['tick'],
                   moves=[np.asarray(d['arms']['ordinary-belief']['action'])], physical=[True],
                   expectation=np.asarray(d['legacy_pv']), legacy_bounced=bool(d['bounced']), stored_dense=np.asarray(d['dense_pv']))
    for c, lost, won, leg in effects.paired():
        t=effects.stamp(lost,won)
        a,b=[r['placements']['delivered'][leg] for r in (lost,won)]
        if not (lost['actions'][:t]==won['actions'][:t] and a['near_landed'] is False and b['near_landed'] is True
                and all(a[k]==b[k] for k in ('far_contact','near_bounce'))):
            raise ValueError('Paired near-contact paths are not the same physical arrival')
        paths=[np.asarray(r['actions'][t:t+school.H]) for r in (lost,won)]
        yield dict(key=f'paired-{c["id"]}', card=c, history=lost, leg=leg, tick=t, moves=paths,
                   physical=[False,True], expectation=None, legacy_bounced=None,stored_dense=None)


def signature(path):
    return sha256(np.ascontiguousarray(path,dtype='<f8').tobytes()).hexdigest()


def seal():
    files = (*effects.ARCHIVES,commitment.OUT,earlier.PLAN,earlier.OUT,earlier.tt.PLAN,fixed.OUT,changed.OUT,
             fixed.CPP,mpc.BANK.with_suffix('.json'),course.OPTIC,settings_source)
    cases = []
    for c in inputs():
        if any(not (u.ndim==2 and u.shape[1]==6 and len(u)>1 and np.max(np.abs(u))<=.800000001) for u in c['moves']):
            raise ValueError('Recorded signed movement changed bounds')
        cases.append(dict(key=c['key'], release=c['card']['id'], leg=c['leg'], tick=c['tick'],
                          prefix_sha256=school.digest_json(c['history']['actions'][:c['tick']]),
                          candidate_sha256=[signature(u) for u in c['moves']], causal_fit_cached=c['stored_dense'] is not None))
    p = dict(schema='tt146-only-finalist-ensemble-1', files={str(f):_hash(f) for f in files},cases=cases,
             decisions='Do not change any nominal state, originally issued sign rates, rollout boundaries or proposal availability. Repeat the same complete raw rates under the nominal model, then under same-clock dense z/vz with fixed nominal spin. Reuse the two original fixed perturbations for both. Full p/v and fixed-horizontal models, also keeping original spin, are descriptive only and cannot determine this gate.',
             choice='The original nominal legal candidates and their original fixed-jitter ordering determine the default. A correction can replace that default only if the primary extra model and both its small fixed perturbations all reject it, and an existing legacy-eligible alternative retains at least the original choice’s old perturbation support, plus current legal and at least one extra perturbation under the added public belief. Missing estimates, no default, ordinary singleton, and ambiguous contacts preserve the original action decision. Any stronger physically protective live policy requires its own experiment.',
             advance='Both changed-arrival TT134 actually paid tapes must remain supported at the nominal and primary alternate beliefs. On at least one actual paired 3431 or 5530 offer the rule must change the formerly preferred archived miss to the genuinely paid option. Without both criteria, no additional full-game CPU or actor modification. These handpicked alternate archived tapes are not yet evidence that two acceptable candidates coexist in a fresh ordinary generated shortlist.')
    ROOT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Changing physical verification roster')
    _write(PLAN,p)
    print('sealed',[(x['key'],x['tick'],len(x['candidate_sha256'])) for x in cases],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['files'].items()):
        raise ValueError('Locked native or physical evidence differs')
    return p


def condition(legacy,dense,old_phase,new_phase):
    if dense is None:
        return {}, 'no fresh public fit'
    if old_phase!=new_phase:
        return {}, 'public bounce phases disagree'
    legacy,dense=np.asarray(legacy),np.asarray(dense)
    if not (legacy.shape==dense.shape==(6,) and np.isfinite(legacy).all() and np.isfinite(dense).all()) or max(legacy[4],dense[4])>=-.9:
        return {}, 'no coherent inbound state'
    proposals={}
    dz,dv=(dense-legacy)[[2,5]]
    if abs(dz)<=.025 and abs(dv)<=.50:
        vertical=legacy.copy()
        vertical[[2,5]]=dense[[2,5]]
        proposals[PRIMARY]=vertical
    mixed=fusion.compatibility(legacy,dense)
    if mixed=='joint_inbound':
        proposals['full-pv']=dense
        proposals['horizontal-only']=fusion.combine(legacy,dense)
    return proposals, 'eligible' if PRIMARY in proposals else 'outside prior TT134 z/vz sanity bounds'


def actuated(clinic,kernel,paths,belief):
    a=clinic.twin
    previous=fixed.get(a)
    p,v=a._ball_joint,a._ball_dof
    angular=a.data.qvel[v+3:v+6].copy()
    planned=np.zeros((len(paths),school.T,6))
    for i,u in enumerate(paths):
        planned[i,:len(u)]=u
    modes=[]
    try:
        for d in (0.,-1.,1.):
            fixed.mj.mj_setState(a.model,a.data,previous,fixed.MODE)
            a.ball[:]=belief[:3]+d*JITTER_P
            a.velocity[:]=belief[3:]+d*JITTER_V
            if d:
                a.data.qvel[v+3:v+6]=angular+[16.+17.*d,0.,0.]
            feedback=np.zeros((len(paths),9))
            touches=np.full((len(paths),19),np.nan)
            with patch.object(clinic.predict,'trial',kernel):
                returned,y=clinic.predict.trajectories(planned,school.AIM,(school.H+1)*mpc.DT,feedback=feedback,approaches=touches)
            loss,legal=mpc.cost(y,feedback)
            modes.append([dict(legal=bool(ok), loss=float(L), touch=bool(touch[18]==1),
                        separation=bool(f[1]>.5), radius_m=float(f[8]) if f[1]>.5 else None,
                        outgoing_mps=f[2:5].tolist() if f[1]>.5 else None)
                          for ok,L,touch,f in zip(legal,loss,touches,feedback,strict=True)])
    finally:
        fixed.mj.mj_setState(a.model,a.data,previous,fixed.MODE)
    results=[]
    for main,negative,positive in zip(*modes,strict=True):
        two=[negative,positive]
        votes=sum(t['legal'] for t in two)
        score=.43*main['loss']+.57*np.mean([t['loss'] if t['legal'] else (2.75+.12*min(t['loss'],10.)) for t in two])
        results.append(dict(main,votes=votes,score=float(score),perturbations=two))
    return results


def pick(original, additional):
    ranked=sorted([i for i,d in enumerate(original) if d['legal']], key=lambda i:original[i]['score'])
    if not ranked:
        return None,None,'nominal had no eligible path'
    main=ranked[0]
    if additional is None:
        return main,main,'no primary extra belief'
    if len(ranked)==1:
        return main,main,'only one nominally eligible path'
    if additional[main]['legal'] or additional[main]['votes']:
        return main,main,'incumbent not comprehensively rejected'
    for j in ranked[1:]:
        if original[j]['votes']>=original[main]['votes'] and additional[j]['legal'] and additional[j]['votes']:
            return main,j,'supported alternate within the existing shortlist'
    return main,main,'no corroborated eligible alternate'


def observe(a,cam,rig,clinic,c,settings):
    '''Acquire public beliefs only. No native ball access anywhere in this host.'''
    t=c['tick']; card=c['card']; row=c['history']
    s=None if c['stored_dense'] is not None else Session(a,rig,cam,settings)
    a.launch(row['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    if s is not None:
        s.begin()
    eye=mpc.Vision(rig,a.control_dt,raw=True)
    eye.eye=mpc.LearnedOptics(eye.eye,course.OPTIC)
    clinic.previous=None
    clinic.bounced=False
    axes=a._arm_ids[1][2]
    try:
        for j in range(t+1):
            q=a.joints.copy()
            ref=a.data.ctrl[axes].copy()
            mpc.observed(eye,j,cam.capture() if j%2==0 else None,q)
            clinic.observe(j,eye.eye,q,ref)
            if j<t:
                a.exchange(np.asarray(row['actions'][j]),mpc.FAR_COMMAND)
        expected=[e for e in row['events'] if e['time']<=a.data.time+1e-8]
        if school.digest_json(a.events)!=school.digest_json(expected) or not clinic.sync():
            raise ValueError('Common archived issued physical prefix or optics-only sync changed')
        old=np.r_[clinic.twin.ball.copy(),clinic.twin.velocity.copy()]
        phase=bool(clinic.twin._received_bounce)
        legacy_error=None if c['expectation'] is None else float(np.max(np.abs(c['expectation']-old)))
        if c['expectation'] is not None and (legacy_error>1e-8 or phase!=c['legacy_bounced']):
            raise ValueError('Not the same archived causal nominal belief')
        now=t*a.control_dt
        dense=c['stored_dense']
        observations={}
        dense_phase=c['legacy_bounced'] if s is None else None
        if s is not None:
            fit=s.fit(now)
            if fit is not None:
                packet,estimate=fit
                if estimate.time>now+1e-8:
                    raise ValueError('Causal fit time is later than the recorded clock')
                dense=np.asarray(packet[0])
                dense_phase=bool(estimate.bounce is not None)
                observations=dict(fit_time=float(estimate.time),dense_residual=float(estimate.residual),dense_fit_spin_not_used=np.asarray(packet[1]).tolist())
        extra,reason=condition(old,dense,phase,dense_phase)
        return dict(legacy=old.tolist(),dense=None if dense is None else dense.tolist(),legacy_bounced=phase,
                    dense_bounced=dense_phase,packet_source='prior cached optical snapshot' if s is None else 'new causal high-rate replay',
                    notes=observations,reason=reason,stats={} if s is None else s.stats(), archived_nominal_difference=legacy_error,
                    prefix_event_sha256=school.digest_json(expected)), {'nominal': old, **extra}
    finally:
        if s is not None:
            s.close()


def summarize(rows):
    paid=[r for r in rows if r['case']['key'].startswith('changed-paid-')]
    matched=[r for r in rows if len(r['labels'])==2]
    preserve=sum(PRIMARY in r['checks'] and all(r['checks'][k][0]['legal'] for k in ('nominal', PRIMARY)) for r in paid)
    changed_good=sum(r['nominal_pick'] is not None and r['verifier_pick'] is not None and not r['labels'][r['nominal_pick']]
                     and r['labels'][r['verifier_pick']] for r in matched)
    changed_bad=sum(r['nominal_pick'] is not None and r['verifier_pick'] is not None and r['labels'][r['nominal_pick']]
                     and not r['labels'][r['verifier_pick']] for r in matched)
    return dict(paid_source_preserved=preserve, proposed_corrected_pair_choices=changed_good,
                proposed_regressive_pair_choices=changed_bad,
                advance=preserve==2 and changed_good>=1 and changed_bad==0)


def run():
    p=checked()
    book=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if book['protocol']!=_hash(PLAN):
        raise ValueError('Different verification receipts')
    assigns=list(inputs()); cases=p['cases']; settings=_read(settings_source)['settings']
    ready=np.asarray(_read(mpc.BANK.with_suffix('.json'))['ready'])
    with TemporaryDirectory(prefix='tt146-existing-rates-') as temp, school.enabled(), mpc.centered(ready):
        kernel=fixed.kernel(temp)
        for c, case in zip(assigns[len(book['rows']):],cases[len(book['rows']):],strict=True):
            prefix_sig=school.digest_json(c['history']['actions'][:c['tick']])
            if (c['key']!=case['key'] or prefix_sig!=case['prefix_sha256']
                    or [signature(u) for u in c['moves']]!=case['candidate_sha256']):
                raise ValueError('Existing candidate list changed')
            start=process_time()
            a=mpc.arena(); cam,rig,*_=mpc.resources(a)
            clinic=mpc.OpticalClinic(body=True)
            try:
                optical,models=observe(a,cam,rig,clinic,c,settings)
                advice={m:actuated(clinic,kernel,c['moves'],b) for m,b in models.items()}
                k,j,why=pick(advice['nominal'],advice.get(PRIMARY))
                receipt=dict(case=case,optical=optical,checks=advice,nominal_pick=k,verifier_pick=j,decision=why,
                             labels=c['physical'],cpu_s=process_time()-start)
                book['rows'].append(receipt)
                _write(OUT,book)
                print(c['key'],optical['reason'],[(m,[(d['legal'],d['votes']) for d in checks]) for m,checks in advice.items()],
                      'pick',k,j,'labels',c['physical'],'cpu',round(receipt['cpu_s'],2),flush=True)
            finally:
                clinic.twin.close()
                cam.renderer._gl_context.make_current()
                cam.close()
                a.close()
    book.update(complete=len(book['rows'])==len(p['cases']),summary=summarize(book['rows']))
    _write(OUT,book)
    print(book['summary'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('seal','run'))
    (seal if p.parse_args().mode=='seal' else run)()
