"""Play earned motor alternatives on assigned actual later arrivals, preserving the entire prior own-award history."""
from argparse import ArgumentParser
from collections import deque
from copy import copy
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt326_supported_left_course as teacher
from . import tt296_online_retention as retention
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt336_exact_later_repertoire')
PLAN=ROOT/'protocol.json'
CENSUS=Path('artifacts/tt330_tracking_preparation/ordinary/reach/later-body/archived-alternatives.json')
PAID=teacher.ROOT/'middle-low-anchors.json'
HELD=((12055,17),(5766,5))
TT337=((12647,2),(14500,1),(12629,3))
t=teacher.g
BANK={'mixed':teacher.ROOT/'live.json.gz','diverse':retention.LIVE}
DT=1/60.


def ordered(key):
    return sha256(('TT336|'+key).encode()).hexdigest()


def offers(r):
    return {o['leg']:o for o in r['placements']['delivered']}


def archived(s,i):
    d=_read(s); r=next(x for x in d['rows'] if x['shot']['id']==i)
    c=next(x for x in d['cards'] if x['id']==i)
    return d,r,c


def seal():
    if PLAN.exists():return checked()
    z=_read(CENSUS); shots=[]
    for v in sorted((v for v in z['cases'] if not v['touched']),key=lambda v:ordered(v['exact_incoming'])):
        if (v['release'],v['leg']) in HELD+TT337:continue
        shots.append(dict(source=v['source'],release=v['release'],leg=v['leg'],expect=v['exact_incoming'],allocation=ordered(v['exact_incoming']),
                          class_='untouched'))
    misses=shots[:4]
    supported=_read(PAID)['groups']['paid_and_answered_at_actual_low_center']
    positive=next(v for v in sorted(supported,key=lambda v:ordered(v['incoming_key'])) if v['id'] not in {w['release'] for w in misses})
    prefix,role=positive['source'].split('/')
    if prefix!='tt287':raise ValueError('Expected fixed distinct oldest paid control')
    control=dict(source=str(t.ROOT/(role+'.json.gz')),release=positive['id'],leg=positive['leg'],
                 expect=positive['incoming_key'],allocation=ordered(positive['incoming_key']),class_='paid_control')
    candidates=misses+[control]; local={CENSUS,PAID,Path(__file__),Path(teacher.old.driver.__file__),
                                      teacher.PLAN,teacher.GATE,*BANK.values(),*(t.weights(f) for f in BANK.values())}
    ancestor_paths=(teacher.old.SOURCE,t.SOURCE,retention.SOURCE)
    ancestors={_hash(p):p for p in ancestor_paths}
    for v in candidates:
        p=Path(v['source']);i,j=v['release'],v['leg']; d,r,c=archived(p,i); o=offers(r)
        if v['class_']=='untouched' and (_hash(p)!=z['corpus'][v['source']] or o[j]['near_contact'] is not None):
            raise ValueError('Archived untouched actual receipt changed')
        if not o[j-1]['near_landed'] or j==0 or bool(o[j]['near_landed'])!=(v['class_']=='paid_control'):
            raise ValueError('Need exact preceding official realised own award and intended target outcome')
        h=teacher.arrival(r['events'],o[j])
        if h!=v['expect']:raise ValueError('Changed sealed full physical arrival hash')
        source=ancestors[d['carry_sha256']]; local.update([p,source,t.weights(source)])
        v.update(card=c,shot=r['shot'],ancestor=str(source),cap=2*j+3)
    plan=dict(cases=candidates,untouched_jointly_reserved=HELD,tt337=TT337,other_untouched_not_selected=shots[4:],
              immutable_pins={str(f):_hash(f) for f in sorted(local)}, design='Deficit-enriched natural receipts, not held '
              'performance: first four SHA-256 of TT336|physical incoming digest after shared reserves. First valid paid '
              'control from a different raw release sorted by the same rule. Exactly original ordinary camera, encoders '
              'and commands through the official prior own legal score, then temporarily use TT326 learned prior rows. '
              'Far/near unchanged geometry and physics. Observe a genuine miss or the next genuine legal far answer '
              'to a paid target. An earlier far failure is separate, and an unidentical actual target is not a result. '
              'Evaluate no other rows or amplitudes. Try a clearly different actual TT296 online-diverse bank only '
              'if TT326 supplied an exact eligible arrival but issued no changed control by the first target resolution.')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN,plan)
    return checked()


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['immutable_pins'].items()):
        raise ValueError('TT336 original roster or byte provenance changed')
    return p


def branch(v, role):
    loc=ROOT/f'{v["release"]}-{v["leg"]}'
    out=loc/(role+'.json.gz'); plan=loc/'case-plan.json'
    setup=dict(parent=_hash(PLAN),assessment=[v['card']],shots={str(v['release']):v['shot']},cap=v['cap'])
    loc.mkdir(exist_ok=True,parents=True)
    if not plan.exists():_write(plan,setup)
    elif _read(plan)!=setup:raise ValueError('Case did not match the fixed roster')
    reference, r0, c=archived(Path(v['source']),v['release']); anc=Path(v['ancestor'])
    bank=BANK[role]; history=load_rows(bank); b=_read(bank)['rows'][-1]['memory']['after']; orig=t.MP.play
    j=v['leg']

    def run(*a,**kw):
        arena, pl = a[0],a[10]
        ref=copy(pl.priors); ref.online=deque(history,maxlen=len(history))
        if hasattr(ref,'stamp'):ref.stamp=None
        if ref.digest()!=b:raise ValueError('Different actual learned alternate')
        step,act=pl.step,arena.exchange
        ticks=0; switch=None; q0=None
        def eye(*b,**kw):
            nonlocal q0
            if switch is None:return step(*b,**kw)
            if q0 is None:
                clock, cam, state, joints, command_ref=b[:5]
                packet=cam.latest
                q0=dict(clock=clock, measured_joints=np.asarray(joints).tolist(),
                        command_ref=np.asarray(command_ref).tolist(), latest_camera_s=packet.time if packet is not None else None,
                        visible_estimate=np.asarray(state).tolist() if state is not None else None)
            with patch.object(pl,'priors',ref):
                return step(*b,**kw)
        def exchange(*a,**kw):
            nonlocal ticks,switch
            ans=act(*a,**kw); ticks+=1
            if switch is None and any(e['kind']=='legal_return' and e['side']==1 for e in ans[-1]['events']):
                if teacher.audit(arena.events,opening_side=1)['learner']==j: switch=ticks
            return ans
        with patch.object(pl,'step',eye),patch.object(arena,'exchange',exchange):
            out=orig(*a,**kw)
        if ref.digest()!=b:raise ValueError('Frozen alternate unexpectedly wrote to its history')
        out['tt336']=dict(role=role,bank=b,switch=switch,public_boundary=q0)
        return out

    def measurements(path):
        if Path(path)!=t.FEEDS:raise ValueError('Changed measured source')
        return {c['id']:v['shot']}
    with (patch.object(t,'checked',lambda:setup),patch.object(t,'CAP',v['cap']),patch.object(t.MP,'play',run),
          patch.object(t.MP,'measured_launches',measurements),patch.object(t.active,'Trace',teacher.old.Trace),
          patch.object(teacher.OP,'portfolio',teacher.old.ORDINARY),teacher.old.driver.enabled()):
        t.evaluate(role='tt336-'+role,plan=plan,path=out,source=anc,draw_count=1)
    doc=_read(out); r=doc['rows'][0]
    if doc['plan_sha256']!=_hash(plan) or doc['carry_sha256']!=_hash(anc) or doc['ready']!=reference['ready']:
        raise ValueError('Wrong archived source or constructed camera/proprioception context')
    return result(v,r0,r,out,role)


def result(v,a,b,out,role):
    j=v['leg'];e=b['tt336'];h=e['switch']
    pos=offers(b); before=offers(a)[j]; after=pos.get(j)
    same=False
    if h is not None:
        prefix=lambda r:[z for z in r['events'] if z['time']<=h*DT+1.e-8]
        same=(a['actions'][:h]==b['actions'][:h] and digest_json(prefix(a))==digest_json(prefix(b)) and
              teacher.audit(prefix(b),opening_side=1)['learner']==j)
    incoming=teacher.arrival(b['events'],after) if after else None
    exact=bool(same and incoming==v['expect'])
    changed=None; amp=None; delta_n=None
    if exact:
        def boundary(r,o):
            # Compare all commands before either actual touch or natural receiving fault.
            return min(len(r['actions']), int(np.ceil(o['near_contact']['time']/DT-1.e-8))) if o['near_contact'] else len(r['actions'])
        cap=min(boundary(a,before),boundary(b,after))
        dif=np.abs(np.asarray(a['actions'][h:cap])-np.asarray(b['actions'][h:cap]))
        delta_n=int(np.sum(np.max(dif,axis=1)>1.e-9)) if dif.size else 0
        amp=float(np.max(dif)) if dif.size else 0.
        changed=next((t for t in range(h,cap) if np.max(np.abs(np.asarray(a['actions'][t])-b['actions'][t]))>1.e-9),None)
    t1=after and after['near_contact']; tr=next((x for x in b['tt278'] if x['leg']==j),None)
    return dict(id=v['release'],leg=j,assigned=v['class_'],role=role,exact_prev_award=same,
                same_initial_public_body_by_exact_prefix=same,prior_switch_tick=h,public_boundary=e['public_boundary'],
                target_far_exists=after is not None,eligible_far_failure=bool(h and after is None),
                observed_target_sha256=incoming,exact_target=exact,
                original_touch=before['near_contact'],actual_touch=t1,
                paid=bool(after and after['near_landed']),powered_answer=j+1 in pos,
                own_paid_but_no_powered_answer=bool(after and after['near_landed'] and j+1 not in pos),
                score=[b['score']['learner'],b['score']['opponent']],physical=tr,
                first_distinct_issued_command=changed,changed_command_ticks=delta_n,max_physical_command_change=amp,
                at_least_one_changed_candidate=bool(delta_n),source_actions=[str(out),_hash(out)],
                terminal=b['events'][-1],cpu_s=b['runtime_cpu_s'],in_game_s=b['events'][-1]['time'])


def execute():
    p=seal()
    retained=[]; fact=ROOT/'results.json'
    for v in p['cases']:
        one=branch(v,'mixed');retained.append(one)
        print('TT336 real case',one['id'],one['leg'],one['role'],one['exact_prev_award'],one['exact_target'],
              one['changed_command_ticks'],bool(one['actual_touch']),one['paid'],one['powered_answer'],flush=True)
        if one['assigned']=='untouched' and one['exact_target'] and not one['at_least_one_changed_candidate']:
            two=branch(v,'diverse');retained.append(two)
            print('TT336 conditional diverse',two['id'],two['leg'],two['exact_target'],two['changed_command_ticks'],
                  bool(two['actual_touch']),two['paid'],two['powered_answer'],flush=True)
        _write(fact,dict(plan_sha256=_hash(PLAN),complete=False,observations=retained))
    _write(fact,dict(plan_sha256=_hash(PLAN),complete=True,observations=retained))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','go'));k=a.parse_args().stage
    seal() if k=='seal' else execute()
