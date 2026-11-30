"""Look for actual credited support without launching another rim/threshold trial."""
from collections import Counter, deque
from pathlib import Path

import numpy as np

from . import tt227_natural_low_audit as evidence
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt49_cumulative_memory import load_rows, identical
from .tt39_joint_credit import Credited
from .tt119_short_experience import bank_model
from .tt150_paid_center import project, category

ROOT=evidence.ROOT
OUT=ROOT/'archive-context.json'
HISTORY=(
    ('TT187 without reuse', 'tt187_continued_ordinary_skill/live.json.gz'),
    ('TT200 fresh recorded flights', 'tt200_new_recorded_flights/live.json.gz'),
    ('TT198 actual reuse', 'tt198_reused_motion_credit/live.json.gz'),
    ('TT204 actual reuse', 'tt204_confirmed_reuse_outcomes/actual.json.gz'),
    ('TT204 shuffled outcome association', 'tt204_confirmed_reuse_outcomes/shuffled.json.gz'),
    ('TT216 first visit', 'tt216_long_online_course/live-72.json.gz'),
)
PUBLIC=(Path('artifacts/tt75/forward-only/fresh-stock.json.gz'),
        Path('artifacts/tt75/forward-only/fresh-dense.json.gz'))


def inventory(ready):
    stats={}
    arrivals={}
    near=[]
    screened=set()
    for name,relative in HISTORY:
        f=Path('artifacts')/relative;d=_read(f)
        count=Counter()
        if d['ready']!=ready or (name!='TT216 first visit' and len(d['rows'])!=len(d['cards'])):
            raise ValueError('Scope excludes incomplete and nonmatching physical configurations')
        for c,row in zip(d['cards'],d['rows']):
            if any(p['draw']!='random' for p in row['placements']['requested']):
                raise ValueError('Not an ordinary naturally drawn offer')
            for o in row['placements']['delivered']:
                l=o.get('receive_line')
                if not l:continue
                x,z,_=project(l)
                rg=category(x,z)
                yes=bool(o['near_landed'])
                count[rg+'_offered']+=1
                count[rg+'_paid']+=yes
                if rg=='center_low':
                    tag=digest_json([o['far_contact'],o['near_bounce']])
                    arrivals.setdefault(tag,set()).add(yes)
                if abs(x)<.10 and 1.<=z<1.018 and yes:
                    key=digest_json([o['far_contact'],o['near_bounce'],o['near_contact']])
                    if key in screened:continue
                    screened.add(key)
                    hit=o['near_contact']
                    h=np.array(hit['ball']);vel=np.array(hit['incoming'])
                    dt=(-1.53-h[1])/vel[1]
                    local=None
                    if -.05<dt<0:
                        pos=h+dt*vel+np.array([0.,0.,-4.905*dt**2])
                        local=pos.tolist()
                    near.append(dict(release=c['id'],source=str(f),leg=o['leg'],projected=[x,z],
                         evaluator_short_backward_check_if_contact_after_plane=local))
        stats[name]=dict(count=count,source=str(f),sha256=_hash(f),rows=len(d['rows']))
    status=Counter('mixed' if len(v)>1 else ('paid' if True in v else 'missed') for v in arrivals.values())
    return dict(courses=stats,unique_projected_center_low=status,
                close_projected_central_payments=sorted(near,key=lambda q:q['projected'][1]))


def cue_matches(paid_card,public,included):
    def cue(t):
        f=public['rows'][t]
        return np.r_[f['x'],f['q'][:5],np.subtract(f['logical_reference'][:5],f['q'][:5])]
    project_point=[(t,cue(t)) for t in (77,82)]
    out={str(t):{} for t,q in project_point}
    for file in PUBLIC:
        d=_read(file)
        if d['ready']!=included['ready']:raise ValueError('Changed optical study body')
        for c,r in zip(d['cards'],d['rows']):
            if c['id']==paid_card['id'] or c['id'] in included['forbidden']:continue
            views=r['forward_observer']['decisions']
            for o in r['placements']['delivered']:
                ref=o.get('receive_line')
                if ref is None or o['near_landed']:continue
                x,z,_=project(ref)
                if z>=1.025:continue
                family=category(x,z)
                last=o['near_contact']['step']-1 if o['near_contact'] else len(r['actions'])
                for v in views:
                    j=v['tick'];s=v.get('prior')
                    if not o['near_bounce']['step']<=j<last or s is None:continue
                    if s[4]>-.9 or not v.get('encoders') or not v.get('reference'):continue
                    q,goal=v['encoders'][:5],v['reference'][:5]
                    packet=np.r_[s,q,np.subtract(goal,q)]
                    for k,target in project_point:
                        if abs(target[1]-packet[1])>.10:continue
                        dist=float(np.linalg.norm((target-packet)/evidence.MP.OPEN_NORM))
                        row=dict(distance=dist,release=c['id'],seed=c['seed'],reply_seed=c['reply_seed'],leg=o['leg'],
                                 projected_class=family,projection=[x,z],tick=j,archived_camera_and_encoder_key=packet.tolist(),
                                 source=str(file),actual_miss=True)
                        key=(c['id'],family);a=out[str(k)]
                        if key not in a or row['distance']<a[key]['distance']:a[key]=row
    return {k:sorted(v.values(),key=lambda q:q['distance'])[:5] for k,v in out.items()}


def run():
    n=_read(evidence.NATIVE);p=_read(evidence.PLAN);u=_read(evidence.PUBLIC)
    if n['protocol']!=_hash(evidence.PLAN) or n['camera']!=_hash(evidence.PUBLIC):
        raise ValueError('Changed exact opening proof')
    doc=_read(evidence.INPUT);bank=evidence.AFTER
    tag=('live',p['actual_case']['point_serial']+1,1)
    saved=_read(OUT)['observed_practice'] if OUT.exists() else None
    r=doc['rows'][p['actual_case']['index']]
    first=next(v for v in r['events'] if v['kind']=='legal_return' and v['side']==1
               and v['time']>n['original_offer']['near_contact']['time'])
    frames=u['rows']
    observed=deque(maxlen=150)
    for i,f in enumerate(frames[:first['step']]):
        x=None if f['x'] is None else np.asarray(f['x'])
        observed.append((i,x,np.asarray(f['q']),np.asarray(f['logical_reference']),
                         np.asarray(frames[i+1]['logical_reference'])))
    model=bank_model([],tag[1])
    nclips=Credited.keep(model.priors,list(observed),tag)
    learned=list(model.priors.online)
    clips=[dict(context=k.tolist(),sha256=evidence.new.base.signature(g),tag=label) for k,g,label in learned]
    if not clips or nclips!=len(clips):raise ValueError('Native reward did not leave an actual motor lesson')
    if bank.exists() and evidence.replay.weights(bank).exists():
        archive=[r for r in load_rows(bank) if r[2]==tag]
        if len(archive)!=len(learned) or any(not identical(a,b) for a,b in zip(archive,learned,strict=True)):
            raise ValueError('Recovered first real reward did not recreate exact archived fragment bytes')
        hashes=dict(source=str(bank),sha256=_hash(bank),weights_sha256=_hash(evidence.replay.weights(bank)))
    elif saved and digest_json(clips)==digest_json(saved['actual_rows']):
        hashes={k:saved[k] for k in ('source','sha256','weights_sha256')}
    else:
        raise ValueError('No compact archived motor credit proof')
    prior_old=_read(Path('artifacts/tt150_paid_center/inventory-expanded.json'))
    old=prior_old['consistent_counts']
    forbid={v['id'] for v in doc['cards']}
    forbid.update(v['card']['id'] for v in _read(evidence.MP.BANK.with_suffix('.json'))['practice'])
    forbid.update(v['id'] for v in _read(evidence.new.SOURCE)['cards'])
    scout=cue_matches(n['card'],u,dict(ready=doc['ready'],forbidden=forbid))
    q=dict(protocol=_hash(evidence.PLAN),native=_hash(evidence.NATIVE),
           observed_practice=dict(learned_after_original_first_pay=len(clips),actual_rows=clips,
                genuine_old_reuse_record=int(any(v.get('reuse_outcome') for v in doc['rows'][26]['searches']
                    if v['tick']<=n['original_offer']['near_contact']['step'])),
                **hashes),
           previous_976_corpus=dict(low_offered=old.get('center_low_missed',0)+old.get('center_low_returned',0),
                low_paid=old.get('center_low_returned',0)),
           extended_inventory=inventory(doc['ready']),
           weak_held_matches=dict(method='Use actual stock-camera/encoder/issued-reference keys at a matching optical '
                'longitudinal clock (<=.10m difference), nearest release-distinct archived low and near-low real misses. '
                'Excludes all TT216 assigned measured IDs, initial motor donors and immediate ancestor TT198 releases. '
                'Eligibility and distances are diagnostic only, no label or exact state enters control.',
                paths={str(f):_hash(f) for f in PUBLIC},nearest=scout),
           gate='The donor is not native low-center. Do not use it as a center teacher or launch another single-rim retry.')
    _write(OUT,q)
    print(q['extended_inventory']['unique_projected_center_low'],'earned actual windows',len(clips),
          'nearest stock-optical weak distinct',[(t,[(v['release'],v['distance'],v['projection']) for v in z])
           for t,z in scout.items()],flush=True)


if __name__=='__main__':
    run()
