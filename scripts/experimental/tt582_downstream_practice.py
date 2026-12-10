"""Actual repeated reactive replies for two legal motor laws on a common receive."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch

import numpy as np

from . import tt573_expanded_course as E, tt571_consolidation as C
from . import tt579_effect_servo as motor, tt562_rehearsal_course as R
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

A=C.A;T=E.T
ROOT=Path('artifacts/tt582_robust_downstream')
PLAN=ROOT/'protocol.json'
SEED=582415;RAY=8;N_SEEDS=4;CAP=580;HORIZON=2
ROLES=('stock','side-minus')


def pick():
    original=E.check();root_by={q['id']:q for q in original['practice']}
    data=_read(motor.FIT)
    if not data['final']or data['source_protocol']!=_hash(E.PLAN):
        raise ValueError('Need actual first physical branch receipts')
    eligible=[];seen=set();parents=set()
    for q in data['fit_rows']:
        c=root_by[q['id']]
        a,b=q['options'][0],q['options'][RAY]
        if not (a['result']and b['result']and a['result']['legal']and b['result']['legal']):
            continue
        if b['issued']['controls']<3:continue
        if c['id']in seen or c['parent_id']in parents:
            raise ValueError('Non-independent earlier actual source')
        seen.add(c['id']);parents.add(c['parent_id'])
        eligible.append(dict(c,prior_index=c['index'],
            original_files={r:str(E.dest(c,k))for r,k in zip(ROLES,(0,RAY),strict=True)}))
    # Do not load next or far-score outcomes for enrollment. Balance both widths
    # and use physically paid early and later ordinary chronological encounters.
    selected={'fit':[],'held':[]}
    for width in A.WIDTHS:
        w=[q for q in eligible if q['width']==width]
        w=sorted(w,key=lambda z:digest_json([SEED,'split',z['lesson'],z['id']]))
        ordinary=[q for q in w if q['lesson']=='ordinary']
        deeper=[q for q in w if q['lesson']!='ordinary']
        if len(ordinary)<9 or len(w)<16:
            raise ValueError('Not enough distinct actually paid branches in each width')
        # At least five unselected paid ordinary cases in fit and four in held.
        core=ordinary[:9]
        extras=sorted([q for q in w if q not in core],
                      key=lambda z:digest_json([SEED,'balance',z['id']]))
        selected['fit'].extend([*core[:5],*extras[:5]])
        selected['held'].extend([*core[5:9],*extras[5:7]])
    case=[]
    rng=np.random.default_rng(SEED+91)
    for group,v in selected.items():
        v.sort(key=lambda q:digest_json([SEED,'work',q['id']]))
        for c in v:
            case.append(dict(c,index=len(case),phase=group,
                futures=[int(x)for x in rng.integers(1,2**30,size=N_SEEDS)]))
    return case,eligible


def check():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):
        raise ValueError('Changed robust-future protocol inputs')
    return p


def seal():
    if PLAN.exists():return check()
    src=E.check();raw=A.check();cases,elig=pick()
    ROOT.mkdir(exist_ok=True)
    with patch.multiple(R,ROOT=ROOT,SEED=SEED,NEW={'fresh':16}):
        deck,n=R.fresh_decks()
    exam=deck['fresh']
    used={q[k]for q in cases for k in ('id','parent_id')}
    old=src['old']
    prior={v['id'] for v in src['permanently_held']+src['initial_practice']+old+raw['acquisition']}
    prior.update((3719,5984)) # Previous independent TT560 comparative future cases.
    if used&prior or used&set(map(int,exam['fingerprints'])):
        raise ValueError('Robust outcome source overlaps known held or earlier repeated-future evidence')
    files=[Path(__file__),E.PLAN,T.PLAN,Path(T.__file__),Path(E.__file__),A.PLAN,C.EXAM,
           A.skill.MODEL,motor.FIT,Path(motor.__file__),
           *[Path(q['origin'])for q in cases],
           *[Path(f)for q in cases for f in q['original_files'].values()],
           *[Path(q['baseline'])for q in old]]
    p=dict(schema='tt582-fixed-pure-law-repeated-reactive-downstream-credit',seed=SEED,
        cases=cases,eligible=len(elig),ray=RAY,mode=T.NAMES[RAY],n_seeds=N_SEEDS,horizon=HORIZON,
        safety_cap=CAP,fresh=exam,old=old,registries=n,pins={str(f):_hash(f)for f in files},
        selection='Prior expanded true practice, not any reserved whole-game exam. Use only actual '
                  'current legal baseline/challenger and material received-stroke movement. Four new independent '
                  'request seed draws on each, same per matched arm, before any relative following outcomes. '
                  'Split whole prior game parents into 20 learning, 12 never used as future labels in learner fit. '
                  'These are conditionally paid sources, not a representative natural-game sample.',
        candidate='Literal unchanged TT553, or a single training-proved unchanged TT573 side-minus '
                  'signed direct feedback law at that one chosen optical receive. Its current reference, '
                  'encoders and camera respond as normal. At first optical outward motion, both continue '
                  'under exactly the same frozen TT553 arm. No forecast affects the actuators.',
        physical='One actual reached physical/public prefix per source. Repeat an unrestricted genuine '
                 'TT478 request seed beginning only after the current racket contact, before the later '
                 'paid far-side land if TT478 requests early. An opponent can react differently to '
                 'different strokes despite common requested futures. All physical followups remain in '
                 'scope, including real winners and occasions where no further ball was offered. Four '
                 'current movement/contact prefixes are checked per arm against its actual original.',
        credit='Real legal current award and first two actually offered subsequent returns or natural '
               'point termination. Train signed paired current/continued rewards, with a separate downside '
               'penalty for newly lost current or earned following returns. One-draw comparison reads '
               'exact same data, model and scope but only draw zero for each root. Do not pretend that '
               'opponent miss creates a following arm fault. A true legal winner still receives one.',
        endpoint='At most 256 actual denominator suffixes in total, some may conclude before any '
                 'subsequent offer. Native cap is a safety/measurement resolution bound. Full optional '
                 'fresh 16 and old 12 require actual held outcome advantage before native enrollment. '
                 'Retain exact earlier physical and current-opening protection; no tuning, truncating '
                 'whole assessment, or odds-based preferred replacement of starts.')
    _write(PLAN,p)
    print('TT582 sealed',_hash(PLAN),len(elig),[(c['id'],c['width'],c['phase'])for c in cases],flush=True)
    return p


def file(c,role,j):
    return ROOT/f"branch-{c['index']:02}-{role}-{j}.json.gz"


def branch(c,role,seed,s):
    a,z=A.S.M.WORLD[0];wide,rig,stride,lo,hi=z
    s['plant'].restore(a);A.restore_helpers(s['helpers']);a.model.geom_rgba[:]=s['color']
    from copy import deepcopy
    eye=A.roi.observer(rig,a.control_dt,False,wide)
    eye.base=deepcopy(s['vision'],{id(rig):rig});eye.camera.prior=deepcopy(s['camera'])
    pupil=deepcopy(s['pupil']);old=_read(A.skill.MODEL);t0=process_time()
    cut=s['cut'];start=cut['t']
    x,q,ref,u,prev=[np.asarray(cut[k])for k in ('x','q','ref','u','prev')]
    mover=T.Motor(s,T.INTENTS[RAY],old)if role!='stock'else None
    actions=[];view=[];expired=False;done=capped=False
    best=sum(v['legal']for v in rally_outcomes(a.events))
    # TT478 draws its next request immediately after physical contact, not
    # only after the current legal bounce. Index legs to preserve that timing.
    rule=lambda card,leg:A.DRAW(card if leg<=c['leg'] else dict(card,reply_seed=seed),leg)
    with patch.object(A.S.M.C.core,'draw',rule):
        for j in range(CAP):
            if j:
                q=a.joints.copy();_,x,_,_,_=eye.step(start+j,wide,q)
                u=pupil.command(x,q,ref,stride,lo,hi)
            if x is not None and x[4]>.85:expired=True
            sent=u if expired or mover is None else mover(None,x,q,ref,stride,lo,hi,u,prev)
            actions.append(sent.tolist())
            view.append(dict(t=start+j,x=None if x is None else x.tolist(),q=q.tolist(),
                             ref=ref.tolist(),change=float(max(abs(sent-u)))))
            prev=q
            _,_,done,capped,native=a.exchange(sent,A.S.MP.FAR_COMMAND)
            ref=np.clip(ref+stride*sent,lo,hi)
            for e in native['events']:
                if e['kind']=='legal_return'and e['side']==1:
                    best+=1
            if done or capped or best>=c['leg']+1+HORIZON:
                break
    row=dict(role=role,seed=seed,cut=cut,actual_suffix=actions,public_suffix=view,
       events=list(a.events),placements=a.point_placements(),done=bool(done),cap=bool(capped),
       unresolved=not(done or best>=c['leg']+1+HORIZON),cpu_s=process_time()-t0)
    posted=rally_outcomes(row['events'])
    # A powered flag for the last counted shot may be false because no third
    # future is enrolled, not because it was unanswerable.
    row['outcomes']=posted[c['leg']:c['leg']+1+HORIZON]
    row['target']=A.receipts.pair_result(row,c['leg'])
    return A.S.C.servo.util.normalize(row)


def verify(c,role,actual,original):
    key=c['leg']
    p=actual['placements']['delivered'][key]
    q=original['placements']['delivered'][key]
    if p['near_contact']is None or q['near_contact']is None:
        raise ValueError('A previously paid same-current shot lost its contact under future draw')
    t=p['near_contact']['step']
    n=t-actual['cut']['t']+1
    if (actual['cut']!=original['cut']or p['near_contact']!=q['near_contact']
        or actual['actual_suffix'][:n]!=original['actual_suffix'][:n]
        or p['near_landed']!=q['near_landed'] or not actual['target']['legal']
        or actual['target']['incoming']!=c['arrival']):
        raise ValueError(f'Reply variation changed actual already-paid stroke at {c["id"]}/{role}')
    return dict(prefix_controls=n,paid=True,actual_incoming=True,current_contact=True)


def play(core,part,parts):
    p=check();A.S.C.worker([core]);beg=process_time();wall=perf_counter()
    for c in p['cases']:
        if c['index']%parts!=part or all(file(c,r,j).exists()for r in ROLES for j in range(N_SEEDS)):
            continue
        with patch.object(A.S.M.C.core,'draw',A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            s=A.snapshot(c)
            if s is None:raise ValueError('Enrolled exact actual cue did not appear')
            originals={r:_read(Path(c['original_files'][r]))for r in ROLES}
            _write(ROOT/f"prefix-{c['index']:02}.json",dict(id=c['id'],cut=s['cut'],
                cpu_s=s['prefix_s'],protocol=_hash(PLAN),futures=c['futures']))
            for j,seed in enumerate(c['futures']):
                for r in (ROLES if j%2==0 else reversed(ROLES)):
                    f=file(c,r,j)
                    if f.exists():continue
                    z=branch(c,r,seed,s)
                    audit=verify(c,r,z,originals[r])
                    _write(f,dict(z,id=c['id'],phase=c['phase'],protocol=_hash(PLAN),audit=audit))
                    flags=[(a['legal'],a['powered'],a['won_on_return'])for a in z['outcomes']]
                    print('TT582 actual',c['index'],c['id'],c['phase'],r,j,flags,flush=True)
    _write(ROOT/f'worker-{part}.json',dict(core=core,cpu_s=process_time()-beg,wall_s=perf_counter()-wall,
                                         protocol=_hash(PLAN)))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('seal','play'))
    a.add_argument('--core',type=int,default=3)
    a.add_argument('--part',type=int,default=0)
    a.add_argument('--parts',type=int,default=2)
    q=a.parse_args()
    if q.stage=='play':play(q.core,q.part,q.parts)
    else:seal()
