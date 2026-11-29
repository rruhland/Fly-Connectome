"""Fix the public geometry only in TT206's paid preparation admission."""
import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt206_paid_low_preparation as parent
from . import tt213_projection_audit as earlier
from . import tt194_within_rally as court
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt217_phase_admission')
PLAN=ROOT/'protocol.json'
SUPPORT=ROOT/'recorded-public-support.json'
OUT=ROOT/'physical.json.gz'
VERIFY=ROOT/'witness.json.gz'
FRESH=((parent.SECOND,9,'low'),(Path('artifacts/tt187_continued_ordinary_skill/frozen.json.gz'),3,'low'),
       (parent.SECOND,11,'routine'),(Path('artifacts/tt187_continued_ordinary_skill/frozen.json.gz'),5,'routine'))
EXPECTED=(13769,10345,3849,7997)
INDEPENDENT_TEACHER=(13509,3821,4790)
MODES=('stock','old-mounted','phase-mounted','old-centered','phase-centered')
S=parent.station


def unchanged_files():
    return [parent.PLAN,parent.OUT,parent.ROOT/'summary.json',S.PLAN,S.START,earlier.OUT,
            Path(parent.__file__),Path(earlier.__file__)]


def seal():
    old=parent.preflight()
    held=[dict(s,cohort='tt206_retest') for s in old['cases'] if s['role']=='low']
    others=[dict(parent.item(p,i,r),cohort='disjoint') for p,i,r in FRESH]
    if tuple(a['id'] for a in others)!=EXPECTED:raise ValueError('Changed original fresh condition')
    if len(held)!=2 or set(EXPECTED)&({q['id'] for q in old['cases']+old['retention']}|set(INDEPENDENT_TEACHER)):
        raise ValueError('Assignment overlaps original test or TT214')
    if any((v['role']=='low')!=(v['actual_opening_height']<1 and not v['incumbent_paid']) for v in others):
        raise ValueError('Changed selected archived physical role')
    p=dict(schema='tt217-preparation-phase-only-v1',cases=held+others,tt214=list(INDEPENDENT_TEACHER),
        files={str(p):_hash(p) for p in unchanged_files()+[Path(x['source']) for x in held+others]},
        change='Only the target optical height used by TT206 retrieval becomes a projected single table bounce when '
               'the public tracker has not seen the table bounce, the view is clearly descending and a known-table '
               'crossing is feasible. Use the fixed TT213 carrier. No actual phase flag, contact timing, native truth '
               'or future frame enters the actor. Otherwise use the original p/v projection exactly. Preserve '
               'lateral descriptor, bounds, camera estimator, all donor readouts and increments (ascending), current '
               'motor bank, aims, RNG, legal shortlist and sample budget.',
        control='Use fixed true branches against matched native stock and exact original retrieval on both same '
                'earned examples. The TT206 low failures are explicit retests; two separate known low misses and '
                'two routine successes were sealed from the same frozen original bank before camera capture. Both '
                'arms must preserve their exact archived native incoming. Validate actual legal own score and '
                'real far answer separately, no virtual votes or quiet reseeding.',
        stop='First check support on actual public searches using both unchanged donors. If corrected retrieval has '
             'no newly supported low role, stop without new trajectories. A paired exact real payoff with a powered answer '
             'and no newly lost routine is required for more transfer. Negative evidence never changes baseline.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=p:raise ValueError('Changed sealed same-offer transfer')
    if not PLAN.exists():_write(PLAN,p)
    return p


def height(x,bounced):
    p=parent.projection(x)
    if bounced or x[5]>=-.55 or x[2]<=earlier.trained.BOUNCE_Z:
        return p,False
    z=earlier.fixed_projection(np.asarray(x))
    if z is None:return p,False
    p=p.copy();p[1]=z
    return p,True


def retrieve(lesson,x,q,ref,bounced,stock):
    if x is None or not -.96<x[1]<-.52 or x[4]>=-.9:
        return stock(lesson,x,q,ref)
    p,c=height(x,bounced)
    if not c:return stock(lesson,x,q,ref)
    if p[1]>1.025:return None,'not_public_low'
    if lesson is None:return None,'no_template'
    candidates=[]
    for i,s in enumerate(lesson['readouts']):
        u=parent.projection(np.asarray(s[:6]));d=p-u
        if p[0]*u[0]<=0 or abs(d[0])>.17 or abs(d[1])>.065 or abs(x[1]-s[1])>.19 or abs(x[4]-s[4])>1.05:
            continue
        z=np.linalg.norm(np.r_[d/[.09,.04],(x[1]-s[1])/.11,(x[4]-s[4])/.65,
                          (q[:5]-s[6:11])*.35,((ref-q)[:5]-s[11:16])/.35])
        candidates.append((float(z),i))
    return (min(candidates),None) if candidates else (None,'outside_paid_public_support')


class PhaseProbe(parent.Probe):
    def __init__(self,*a,correct=False,**kw):
        super().__init__(*a,**kw)
        self.correct=correct

    def search(self,tick,x,q,reference,base):
        api=parent.retrieve
        p,c=height(x,bool(self.engine.bounced))
        if self.correct:
            with patch.object(parent,'retrieve',lambda lesson,x,q,r:retrieve(lesson,x,q,r,bool(self.engine.bounced),api)):
                super().search(tick,x,q,reference,base)
        else:super().search(tick,x,q,reference,base)
        self.admission[-1].update(public_bounced=bool(self.engine.bounced),raw_deep=parent.projection(x).tolist(),
                                   table_deep=p.tolist(),public_descent_compensated=bool(c))


def originals(spec,p):
    if spec['cohort']=='tt206_retest':
        source=next(a for a in _read(parent.OUT)['rows'] if a['id']==spec['id'])
        return source['arms']
    return {}


def supports(lesson,row):
    """A causal recorded-context forecast, not a winner or motor eligibility proof."""
    get=parent.retrieve
    found=[]
    for r in row['search']:
        x,q,g=(np.asarray(r[k]) for k in ('world_ball','q','ref'))
        if (not -.96<x[1]<-.52) or x[4]>=-.9: continue
        b=r.get('public_bounced',False)
        u,v=get(lesson,x,q,g),retrieve(lesson,x,q,g,b,get)
        p,used=height(x,b)
        found.append(dict(tick=r['tick'],current=x.tolist(),table=p.tolist(),
                          has_actual_public_bounce_flag='public_bounced' in r,
                          applied_table=bool(used),old=u,new=v))
    return found


def first(spec,p,mode):
    arch=_read(Path(spec['source']))['rows'][spec['row']]
    old=_read(parent.PLAN)
    k=mode.removeprefix('old-').removeprefix('phase-')+'-lesson'
    rule=old['donors'][k]['roots'] if k in old['donors'] else None
    def construct(*a,**kw):return PhaseProbe(*a,correct=mode.startswith('phase-'),lesson=rule,**kw)
    with patch.object(S,'ContinuePlayer',construct),S.actor_resources(_read(S.PLAN),'center') as box:
        a=box[0];guard=court.GripClearance(a.model,stock=True);previous=a.exchange;go=0
        def check(u,v):
            nonlocal go
            if not go:court.guarded(a,guard)
            result=previous(u,v);go+=1
            if a.clearance_result()['penetration_samples']:
                raise ValueError(f'{spec["id"]}/{mode} penetrated stock CAD')
            return result
        with patch.object(a,'exchange',check):
            r=parent.first_only(box,spec,arch,())
        r['clearance']=a.clearance_result()
    truth=arch['placements']['delivered'][0]
    offer=r['placements']['delivered'][0]
    if any(digest_json(truth[k])!=digest_json(offer[k]) for k in ('far_contact','near_bounce','receive_line')):
        raise ValueError('The actual native original first physical delivery was not matched')
    if mode=='stock' and r['actions']!=arch['actions'][:len(r['actions'])]:
        raise ValueError('Stock public model, bank or exact decisions changed before registered probe')
    oldmode=mode.replace('old-','')+'-lesson'
    witness=originals(spec,p).get(oldmode)
    if witness and mode.startswith('old-') and (r['actions']!=witness['actions'] or digest_json(r['events'])!=digest_json(witness['events'])):
        raise ValueError('Could not reproduce the previously sealed TT206 control')
    return r


def record(p,d):
    old=_read(parent.PLAN)['donors']
    options={}
    for spec,row in zip(p['cases'],d['rows'],strict=False):
        stock=row['arms'].get('stock') or originals(spec,p).get('stock')
        if stock is None:continue
        options[str(spec['id'])]=dict(role=spec['role'],cohort=spec['cohort'],
                **{z:supports(old[z]['roots'],stock) for z in ('mounted-lesson','centered-lesson')})
    _write(SUPPORT,dict(plan=_hash(PLAN),cases=options))
    return options


def run(stage):
    p=seal();S.nice_required()
    d=_read(OUT) if OUT.exists() else dict(plan=_hash(PLAN),rows=[],cpu_s=0.)
    if d['plan']!=_hash(PLAN):raise ValueError('Changed phase audit')
    clock=process_time();cpu=d['cpu_s']
    for i,s in enumerate(p['cases']):
        if len(d['rows'])<=i:d['rows'].append(dict(spec=s,arms={}))
        r=d['rows'][i]
        if 'stock' not in r['arms']:
            if stage=='support' and s['cohort']=='tt206_retest':
                r['arms']['stock']=originals(s,p)['stock']
            else:r['arms']['stock']=first(s,p,'stock')
            d['cpu_s']=cpu+process_time()-clock
            _write(OUT,d)
            print(s['id'],'stock',r['arms']['stock']['paid'],flush=True)
    options=record(p,d)
    if stage=='support':return
    evidence=any(x['new'][0] is not None and x['new']!=x['old'] for g in options.values() if g['role']=='low'
                 for name in ('mounted-lesson','centered-lesson') for x in g[name])
    if not evidence:
        d.update(aborted_no_support=True,complete=True)
        _write(OUT,d)
        return
    for s,r in zip(p['cases'],d['rows'],strict=True):
        for mode in MODES[1:]:
            if mode in r['arms']:continue
            oldmode=mode.replace('old-','')+'-lesson'
            archived=originals(s,p).get(oldmode)
            r['arms'][mode]=archived if mode.startswith('old-') and archived else first(s,p,mode)
            d['cpu_s']=cpu+process_time()-clock
            _write(OUT,d)
            z=r['arms'][mode]
            print(s['id'],mode,z['paid'],z['answered'],[v['tick'] for v in z['search'] if v['admitted']],flush=True)
    d['complete']=True
    _write(OUT,d)


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('stage',choices=('seal','support','physical'))
    mode=q.parse_args().stage
    seal() if mode=='seal' else run(mode)
