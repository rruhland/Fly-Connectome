"""Small paired-view motor lesson and native same-sensor intervention course."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt559_learner_body as R,tt563_matched_motor as motor
from . import tt546_install as optics,tt546_public_roi as roi
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt563_matched_sensor_motor')
PLAN=ROOT/'protocol.json';MODEL=ROOT/'matched-motor.npz'
S=R.S
SEED=563257


def seal():
    if PLAN.exists():return check()
    prior=R.seal();credit=_read(R.RESULT);lessons=_read(R.ROOT/'follow-checkpoint.json.gz')['lessons']
    scores={r['id']:r for r in credit['rows']};by={r['id']:r for r in lessons};cases=[]
    for width in ('compact','lateral'):
        for positive in (True,False):
            eligible=[]
            for c in prior['cases']:
                if c.get('known_exact_regression_diagnostic') or c['id'] not in by or c['width']!=width:continue
                taught=by[c['id']]['value']>0
                old=scores[c['id']]['original']
                if taught!=positive:continue
                if not positive and not (old['legal'] and old['powered'] and old['next_legal']):continue
                eligible.append(c)
            eligible.sort(key=lambda c:digest_json([SEED,c['id']]))
            if len(eligible)<4:raise ValueError('Insufficient paid/help stratified source parents')
            for j,c in enumerate(eligible[:4]):
                cut=_read(R.path(c,'fallback'))['cut']
                if cut is None:raise ValueError('Missing real attained cut')
                role=by[c['id']]['chosen'] if positive else 'original'
                path=R.path(c,role) if positive else Path(c['source'])
                cases.append(dict(c,positive=positive,split='train' if j<2 else 'held',
                    lesson_role=role,lesson_path=str(path),cut=cut))
    for j,c in enumerate(cases):c['index']=j
    retention=[]
    for i in (2,3):
        path=Path(f'artifacts/tt553_relative_practice/fresh-{i:02}-learned.json.gz')
        p=_read(path)
        if len(p['points'])!=1 or not p['complete']:raise ValueError('Need complete known retention points')
        retention.append(dict(id=p['points'][0]['card']['id'],path=str(path),expected=p['returns']))
    if [p['id'] for p in retention]!=[4084,10932]:raise ValueError('Retention source changed')
    pins=[Path(__file__),Path(motor.__file__),R.PLAN,R.RESULT,R.ROOT/'follow-checkpoint.json.gz',
        motor.F.TRAIN,Path(motor.F.__file__),S.V.CAM_CHECKPOINT,Path(S.C.NEAR.local.partner.__file__),
        Path(optics.__file__),Path(roi.__file__),Path(roi.__file__).with_name('tt546_roi_pixels.cpp'),
        Path(S.C.speed.__file__),*[Path(c['lesson_path']) for c in cases],
        *[Path(c['source']) for c in cases],*[Path(r['path']) for r in retention]]
    p=dict(schema='tt563_attained_motor_same_sensor_lesson_pilot_v1',seed=SEED,core=1,niceness=5,
        cases=cases,retention=retention,pins={str(f):_hash(f) for f in pins},
        sensor='Actual60Hzstereo through qualifiedTT546public-historyROI with same-clock full fallback. '
            'Original even30Hz and supplemental odd30Hz estimator histories remain separate. Each motor view maintains its own chronological phase/body/input history. '
            'First train parent perwidth is rerendered once with full images and ROI; require all30/60public packets and allphysical events exact before remainingROIpaths.',
        labels='Eight source-disjoint TT559 parents: four genuinely improved actually issued half-help motions and four original TT553 paid-current/paid-next motions. '
            'Actual signed commands, public encoders/ref and fresh pixels only. Do not fit teacher_ref, nominal cost, private contact geometry or failed command as successful target. '
            'New dense view of old paid action is valid attainment, not proof of best action with better information. Target approach before original actual help cut is unlabelled, '
            'not taught as delayed zero. Native reward identifies earned training window only.',
        model='ImmutableTT553motor prior plus learned instantaneous full5joint signed correction. Fixed128RFF+linear features andridge.035, nobackprop. '
            'Current publicx,q,ref,dq,base signedu, own public five-clock phase and actual accepted-sample age. Public outward rearms, existing publicphase0 opens each approach. '
            'No seed/width/receipt/referee/teacher/runtimephysics or stored action path. Shared learned-axis bounds from actual label ranges plus original actuator rails.',
        comparison='Density-only unchangedTT553; old-view-only fitted motor; same-capacity/effective-parent-weight paired30/60fit. '
            'Allthree test on identical real dense sensor and actual original incoming. Each view target is actually issued signed command minus that views own current prior command.',
        exam='Eight wholly release-held TT559cuts, four genuinely helped and four paidzero, balanced widths. Force exact original signed prefix to the legitimate attained cut '
            'while every tested actor advances only on actual observations/encoders/reference; log unissued pre-cut differences. Then freely issue the selected current policy '
            'through current and actual following return or natural endpoint, with original340control trial bound. No score supplied to actor. This is a matched intervention, '
            'not autonomous earlier-roll-in proof. Allthree roles run everycase, no fit/threshold sweep.',
        preservation='Regardless of intervention score, run original30Hz whole points4084and10932 under unchangedTT553anddualfit. '
            'No forced prefix in these four physical points, normalTT478. Density-only original role must exactly reproduce old paid source.',
        gate='Dualfit must rescue>=2 distinct matched current misses relative density-only, with actual powered answers; lose0density-onlypaidcurrentreturns; '
            'have more actual current+following paid than BOTHdensity-only andoldfit. Allresults mustresolve. '
            'On30Hz preservation retain both original paid openings and no lower paired point median. Otherwise stop without larger rerender or newcohort.',
        cost='Expected4to7CPUminutes onecore: eight training physical paths plus two full-image parity repeats;24held matched trials andfour30Hzwholepoints. '
            'No117kclockteacher rerender. No new measured release enrollment; known historical receipts are mechanism/retention, not fresh qualification.')
    ROOT.mkdir(exist_ok=True);_write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT563 frozen source changed:{f}')
    return p


def original(c):return R.first_arrival(c)


def lesson(c):
    if c['positive']:return _read(Path(c['lesson_path']))
    return original(c)


def age(result):return result[4] if result[2] else result[3]


def execute_lesson(c,kind):
    old=lesson(c);a,res=S.M.WORLD[0];wide,rig,stride,lo,hi=res
    a.launch(old['shot'],card=old['card']);a.partner.reset(seed=old['card']['seed'])
    sense=optics.observer(rig,a.control_dt,True,wide) if kind=='roi' else S.V.Interleaved(rig,a.control_dt,True)
    view30=motor.Player();view60=motor.Player();ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy()
    if c['positive']:limit=len(old['actions'])
    else:
        stamp=old['counted_times'][c['leg']+1]
        limit=min(len(old['actions']),int(np.ceil(stamp/a.control_dt))+1)
    target=R.R.pair_result(old,c['leg'])
    award=next(e['time'] for e in old['events'] if e['kind']=='legal_return' and e['side']==1 and
        e['time']>old['placements']['delivered'][c['leg']]['near_contact']['time'])
    owned={r['t']:r for r in old.get('public_issued',[])}
    rows=[];cpu,wall=process_time(),perf_counter()
    with patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(limit):
            q=a.joints.copy();r=sense.step(t,wide,q);x30,x60=r[:2]
            u30=view30.command(x30,q,ref,stride,lo,hi,r[3]);u60=view60.command(x60,q,ref,stride,lo,hi,age(r))
            u=np.asarray(old['actions'][t])
            if (not c['positive'] or t<c['cut']['t']) and not np.array_equal(u30,u):
                raise ValueError(f'Original attained30Hz command differs:{c["id"]}/{t}')
            if t in owned:
                z=owned[t]
                if (not np.array_equal(x30,z['x']) or not np.array_equal(q,z['q']) or not np.array_equal(ref,z['ref'])
                        or not np.array_equal(u30,z['base'])):raise ValueError('Original owned public/body/prior label differs')
            rows.append(dict(t=t,x30=x30,x60=x60,q=q,ref=ref,u=u,
                key_30=view30.key,key_60=view60.key,base_30=u30,base_60=u60,
                label_window=bool(c['cut']['t']<=t and t*a.control_dt<award)))
            _,_,done,cap,_=a.exchange(u,S.MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            if done or cap:
                if t+1!=limit:raise ValueError('Lesson replay ended before actual recorded path')
                break
    expected=[e for e in old['events'] if e['time']<=float(a.data.time)+1.e-9]
    if digest_json(a.events)!=digest_json(expected):raise ValueError('Lesson real physical event prefix differs')
    got=R.R.pair_result(dict(events=a.events,placements=a.point_placements()),c['leg'])
    if got!=target:raise ValueError('Lesson earned target/following payoff differs')
    return S.C.servo.util.normalize(dict(id=c['id'],positive=c['positive'],kind=kind,public=rows,
        events=a.events,placements=a.point_placements(),target=got,controls=len(rows),source=c['lesson_path'],
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,captures=dict(sense.count),
        camera_counts=dict(sense.camera.count) if kind=='roi' else None))


def package():
    with np.load(MODEL) as z:return {k:z[k].copy() for k in z.files}


def evaluate(c,role,model):
    old=original(c);a,res=S.M.WORLD[0];wide,rig,stride,lo,hi=res
    a.launch(old['shot'],card=old['card']);a.partner.reset(seed=old['card']['seed'])
    sense=optics.observer(rig,a.control_dt,True,wide);actor=motor.Player(role,model if role!='base' else None)
    witness=motor.Player();ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy()
    actions=[];public=[];own=far=0;done=cap=bounded=False;precut_changed=0;cpu,wall=process_time(),perf_counter()
    with patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            if t>=c['cut']['t']+R.R.CAP:bounded=True;break
            q=a.joints.copy();r=sense.step(t,wide,q);x30,x60=r[:2]
            baseline30=witness.command(x30,q,ref,stride,lo,hi,r[3])
            proposed=actor.command(x60,q,ref,stride,lo,hi,age(r))
            if t<c['cut']['t']:
                u=np.asarray(old['actions'][t])
                if not np.array_equal(baseline30,u):raise ValueError('Current prefix no longer matches original pupil')
                precut_changed+=int(np.max(abs(proposed-u))>.025)
            else:u=proposed
            if t==c['cut']['t']:
                cut=c['cut']
                if (x30.tolist()!=cut['x'] or q.tolist()!=cut['q'] or ref.tolist()!=cut['ref'] or
                        digest_json(actions)!=cut['prefix_sha256']):raise ValueError('Held attained camera/body/signed cut differs')
            public.append(dict(t=t,x=x60,q=q,ref=ref,u=u,key=actor.key,prior=actor.nominal,correction=actor.delta))
            actions.append(u.tolist());_,_,done,cap,info=a.exchange(u,S.MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            for e in info['events']:
                if e['kind']=='legal_return':
                    if e['side']==-1:far+=1
                    elif far:own+=1
            if done or cap or own>=c['leg']+2:break
    got=R.R.pair_result(dict(events=a.events,placements=a.point_placements()),c['leg'])
    before=R.R.pair_result(old,c['leg']);same=bool(got and got['incoming']==before['incoming']==c['arrival'])
    if not same:raise ValueError('Held physical incoming differs before action')
    return S.C.servo.util.normalize(dict(id=c['id'],role=role,actions=actions,public=public,events=a.events,
        placements=a.point_placements(),graded=got,original=before,native_same_incoming=same,
        censored=bool(cap or bounded),ended=done,unissued_precut_changes=precut_changed,
        issued_postcut_changed=sum(t>=c['cut']['t'] and np.max(abs(np.asarray(z['u'])-z['prior']))>.025 for t,z in enumerate(public)),
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,captures=dict(sense.count),camera_counts=dict(sense.camera.count)))


def retained(c,role,model):
    old=_read(Path(c['path']))['points'][0];a,res=S.M.WORLD[0];wide,rig,stride,lo,hi=res
    a.launch(old['shot'],card=old['card']);a.partner.reset(seed=old['card']['seed'])
    sense=optics.observer(rig,a.control_dt,False,wide);actor=motor.Player(role,model if role!='base' else None)
    ref=np.asarray(_read(S.C.NEAR.source.PLAN)['ready']).copy();actions=[];cpu,wall=process_time(),perf_counter()
    with patch.object(S.M.C.core,'draw',S.C.plan.DRAW),S.C.NEAR.local.partner.enabled([]):
        for t in range(a.max_steps):
            q=a.joints.copy();r=sense.step(t,wide,q);u=actor.command(r[1],q,ref,stride,lo,hi,r[3])
            actions.append(u.tolist());_,_,done,cap,_=a.exchange(u,S.MP.FAR_COMMAND);ref=np.clip(ref+stride*u,lo,hi)
            if done or cap:break
    point=dict(card=old['card'],shot=old['shot'],actions=actions,events=a.events,placements=a.point_placements())
    if role=='base' and any(digest_json(point[k])!=digest_json(old[k]) for k in ('actions','events','placements')):
        raise ValueError('30Hz original preservation source no longer exact')
    scores=R.rally_outcomes(a.events)
    return S.C.servo.util.normalize(dict(point,role=role,paid=sum(z['legal'] for z in scores),
        opening=bool(scores and scores[0]['legal']),censored=cap,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


def report():
    p=check();rows=[]
    for c in [z for z in p['cases'] if z['split']=='held']:
        files=[ROOT/f"held-{c['index']:02}-{role}.json.gz" for role in ('base','old','dual')]
        if not all(f.exists() for f in files):continue
        data=[_read(f) for f in files]
        rows.append(dict(id=c['id'],width=c['width'],positive=c['positive'],
            paid=[r['graded']['legal'] for r in data],answered=[r['graded']['powered'] for r in data],
            following=[r['graded']['next_legal'] for r in data],censored=[r['censored'] for r in data],
            changed=[r['issued_postcut_changed'] for r in data]))
    totals=[sum(int(z['paid'][k])+int(z['following'][k] is True) for z in rows) for k in range(3)]
    rescue=[r['id'] for r in rows if not r['paid'][0] and r['paid'][2] and r['answered'][2]]
    loss=[r['id'] for r in rows if r['paid'][0] and not r['paid'][2]]
    retention=[]
    for c in p['retention']:
        files=[ROOT/f"retain-{c['id']}-{role}.json.gz" for role in ('base','dual')]
        if all(f.exists() for f in files):
            data=[_read(f) for f in files];retention.append(dict(id=c['id'],paid=[r['paid'] for r in data],
                opening=[r['opening'] for r in data],censored=[r['censored'] for r in data]))
    complete=len(rows)==8 and len(retention)==2
    gate=None
    if complete:
        gate=bool(not any(any(r['censored']) for r in [*rows,*retention]) and len(rescue)>=2 and not loss
            and totals[2]>max(totals[:2]) and all(r['opening'][1] for r in retention)
            and np.median([r['paid'][1] for r in retention])>=np.median([r['paid'][0] for r in retention]))
    out=dict(protocol_sha256=_hash(PLAN),complete=complete,gate=gate,roles=['unchanged_dense','old_fit_dense','dual_fit_dense'],
        current_following_paid=totals,answered_current_rescues=rescue,lost_paid_current=loss,held=rows,retention=retention)
    _write(ROOT/'results.json',out);return out


def native():
    p=check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    cpu,wall=process_time(),perf_counter();S.C.worker([p['core']]);roi.kernel()
    training=[c for c in p['cases'] if c['split']=='train'];first={width:next(c['id'] for c in training if c['width']==width) for width in ('compact','lateral')}
    for c in training:
        kinds=('full','roi') if c['id']==first[c['width']] else ('roi',)
        for kind in kinds:
            file=ROOT/f"lesson-{c['index']:02}-{kind}.json.gz"
            if not file.exists():_write(file,execute_lesson(c,kind))
        if len(kinds)==2:
            a,b=[_read(ROOT/f"lesson-{c['index']:02}-{kind}.json.gz") for kind in kinds]
            if any(digest_json(a[k])!=digest_json(b[k]) for k in ('public','events','placements')):
                raise ValueError('Full/ROI lesson optics or actual physical path differs')
        print('TT563 attained dense lesson',c['id'],c['positive'],flush=True)
    files=[ROOT/f"lesson-{c['index']:02}-roi.json.gz" for c in training]
    if not MODEL.exists():
        model,audit=motor.fit(files);np.savez_compressed(MODEL,**model)
        _write(ROOT/'fit.json',dict(audit,protocol_sha256=_hash(PLAN),model_sha256=_hash(MODEL),lessons={str(f):_hash(f) for f in files}))
    model=package()
    if _read(ROOT/'fit.json')['model_sha256']!=_hash(MODEL):raise ValueError('Changed fitted endpoint')
    held=[c for c in p['cases'] if c['split']=='held']
    for j,c in enumerate(held):
        roles=('base','old','dual');roles=roles[j%3:]+roles[:j%3]
        for role in roles:
            file=ROOT/f"held-{c['index']:02}-{role}.json.gz"
            if not file.exists():_write(file,evaluate(c,role,model))
            q=_read(file);print('TT563 held',c['id'],role,q['graded'],q['issued_postcut_changed'],flush=True)
        report()
    for j,c in enumerate(p['retention']):
        for role in (('base','dual') if j%2==0 else ('dual','base')):
            file=ROOT/f"retain-{c['id']}-{role}.json.gz"
            if not file.exists():_write(file,retained(c,role,model))
            q=_read(file);print('TT563 30Hzretention',c['id'],role,q['paid'],flush=True)
    report();_write(ROOT/'attempt-clock.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','native','report'));q=a.parse_args()
    result=globals()[q.stage]()
    if q.stage=='seal':print(_hash(PLAN),[(c['id'],c['split'],c['positive']) for c in result['cases']],flush=True)
