"""The physical teacher owns only an early prefix and the TT487 pupil finishes."""
from argparse import ArgumentParser
from collections import Counter,deque
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt501_early_equilibrium as src
from . import tt503_factored_servo as factored
from . import tt476_teacher_capacity as mentor
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


ROOT=Path('artifacts/tt505_earned_prefix');PLAN=ROOT/'protocol.json';ALLOC=ROOT/'allocation.json'
CHEAP=ROOT/'cheap-prefix.json.gz';SEARCH=ROOT/'search-prefix.json.gz';RESULT=ROOT/'actual-credit.json';PUPIL=ROOT/'pupil.json'
STOCK=src.stock;M=mentor.motor;MP=mentor.MP;SEED=5053825
CAP_DEPTH=-1.055


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed physiology, course, or published controller')
        return p
    ROOT.mkdir(exist_ok=True,parents=True)
    b=_read(src.CUT);G=_read(src.GRADE)['physical'];avoid={q['id'] for q in G if any(q['new_legal'])}
    cases=[d for d in b['rows'] if d['cue'] is not None and d['origin']['id'] not in avoid]
    a=STOCK.source.direct.lesson.prior.seal(ALLOC,Path(__file__),SEED,0,1000)
    held=[q for w in src.SCOPES for q in [v for v in a['assessment'] if v['exposure']==w][:8]]
    if len(held)!=16 or {c['id'] for c in held}&{z['origin']['id'] for z in cases}:raise ValueError('Prospective paid-retention course overlaps')
    p=dict(schema='tt505-actually-executed-early-trained-mentor-prefix-with-original-finisher',cases=cases,
           held=held,shots=a['shots'],cap_depth=CAP_DEPTH,
           pins={str(f):_hash(f) for f in (Path(__file__),ALLOC,src.PLAN,src.CUT,src.CONTROL,src.GRADE,STOCK.PLAN,STOCK.ROOT/'residual.npz',
                  mentor.PLAN,mentor.BANK,Path(mentor.__file__),Path(factored.__file__),factored.early.ROOT/'prior.npz',
                  Path(STOCK.local.partner.__file__))},
           acquisition='Same exact physically reached TT487 receipts not solved by TT501, and its four previously paid controls. '
                       'Compare unchanged, early cheap original temporal readout only, and the actually selected trained teacher choices '
                       'only inside the early prefix. The cheap motor owns only genuine cheap readout clocks; no silent raw reset. '
                       'No search before its ordinary legal phase. If all issued early choices are exactly reproduced by the cheap role, '
                       'reuse the verified same suffix rather than run a duplicate complete point. Preserve pulse, no-change, '
                       'lost returns and failures. Legal credit wants action followed by unassisted real finish, not proposal or forecast.',
           gate='Require material actual motion and at least four observed clocks from the last donated non-incumbent command to touch. '
                'Target two distinct old faults that become legal plus receive powered answers. Store all actual mentor successes, paid protections '
                'and misses with groups by release. The unchanged TT487 finisher must issue all subsequent controls. At least two new '
                'earned returns and no loss of a matched protected old receive are needed before opening the 16 unselected full-game assessments.',
           deployment='Teach learned local early feedback only from actual issued successful movements, preserving original late TT487. '
                      'No teacher, nominal lookahead, source time index or native events in learner inference. Evaluate ordinary whole score and exact receipts, not just teacher result.');
    _write(PLAN,p);return p


def current(pupil,x,q,ref,stride,lo,hi):
    raw=pupil.observed.base(x,q).copy();key=pupil.observed.key(x,q,ref,raw);hold=raw.copy();hold[:5]+=pupil.adjustment(key)
    return raw,hold,np.clip((np.clip(hold,lo,hi)-ref)/stride,-.8,.8)


def eligible_search(x):return x is not None and x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77


def motor_issue(target,qref,stride,lo,hi):return np.clip((np.clip(target,lo,hi)-qref)/stride,-.8,.8)


def features(x,q,ref,last,stock):
    return np.r_[src.observation(x,q,ref,last),stock[:5]/.60]


def live_model(package,origin,key):
    if not package:return np.zeros(5)
    G=[q for q in package['windows'] if q['group'] not in package.get('exclude',[])];S=[q for q in package['anchors'] if q['group'] not in package.get('exclude',[])];
    if not G or not S:return np.zeros(5)
    d=np.sqrt(np.mean((np.asarray([r['key'] for r in S])-origin)**2,axis=1));
    wins=np.exp(-.5*(d/.50)**2);risk=np.asarray([r['score'] for r in S]);
    if d.min()>.83 or np.sum(wins*(risk>0))<.34 or np.sum(wins*(risk<0))>.55*np.sum(wins*(risk>0)):
        return np.zeros(5)
    A=np.asarray([q['key'] for q in G]);dist=np.sqrt(np.mean((A-key)**2,axis=1));
    if dist.min()>.56:return np.zeros(5)
    if dist.min()<1.e-7:return np.asarray(G[int(np.argmin(dist))]['action'])
    ids=np.argsort(dist)[:10];weights=np.exp(-.5*(dist[ids]/.25)**2);
    Y=np.asarray([G[i]['action'] for i in ids]);return np.sum(weights[:,None]*Y,axis=0)/(np.sum(weights)+.12)


def native(job):
    pick,c,shot,role,planned,reference0,package=job
    a,res=M.WORLD[0];cam,rig,stride,lo,hi=res;stock=STOCK.Player('residual');cheap=factored.CheapControls();
    teacher=mentor.TEACHER if role=='search' else None
    if role=='search' and teacher is None:raise ValueError('Advisory role has no trained physical coach')
    cfg=_read(STOCK.source.PLAN);ready=np.asarray(cfg['ready']);ref=ready.copy();r0=next_trial=0;owned=False;closed=False;
    search_n=0;anchor=None;fresh=True;num=0;prev=None;rows=[];U=[];leases=[];cuts=[];zipped=None;
    a.launch(shot,card=c);a.partner.reset(seed=c['seed']);eye=MP.Vision(rig,a.control_dt,raw=True);
    eye.eye=MP.LearnedOptics(eye.eye,mentor.G.COURSE.OPTIC);start=process_time();
    if teacher is not None:
        teacher.begin();teacher.serial=mentor.SERIAL+c['index'];state_hash=teacher.priors.digest()
    trace=[];
    with patch.object(M.C.core,'draw',M.draw),STOCK.local.partner.enabled(trace):
        for t in range(a.max_steps):
            q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if t%2==0 else None,q);
            raw,goal,u0=current(stock,x,q,ref,stride,lo,hi);history=tuple(cheap.samples);
            temporal,_,vis=cheap.observe(x,q,raw);A=src.observation(x,q,ref,q if prev is None else prev) if x is not None else None;
            if x is not None and x[4]>.90 and x[1]>-1.05:fresh=True;owned=False;closed=False;anchor=None
            if fresh and x is not None and -.79<x[1]<-.20 and x[4]<-1.04:
                num+=1;fresh=False;closed=False;anchor=A;owned=(planned is None or num==planned);
                cuts.append(dict(t=t,n=num,key=anchor.tolist(),targeted=owned))
            if owned and x is not None and (x[1]<=CAP_DEPTH or x[4]>-.72):owned=False;closed=True
            mode='stock';u=u0;did_step=False;under=None;
            if owned and x is not None:
                if role in ('cheap','search') and vis:
                    u=motor_issue(temporal,ref,stride,lo,hi);mode='cheap';
                if role=='search' and (eligible_search(x) or teacher.best is not None and t-teacher.tick<teacher.lease):
                    did_step=True;nn=len(teacher.notes);teacher.samples=deque(history,maxlen=7);
                    if next_trial!=num:next_trial=num;teacher.best=None;teacher.next=t
                    d=teacher.step(t,eye.eye,x,q,ref,raw);search_n+=len(teacher.notes)-nn
                    active=teacher.best is not None and 0<=t-teacher.tick<teacher.lease
                    if active:
                        new=motor_issue(d,ref,stride,lo,hi);
                        mode='search' if np.max(abs(new-u))>.015 else mode;u=new
                if role=='pupil' and anchor is not None:
                    under=features(x,q,ref,q if prev is None else prev,u0);z=live_model(package,anchor,under);
                    if np.any(z):u=np.clip(u0+np.r_[z,0.],-.8,.8);mode='pupil'
            if teacher is not None and not did_step:teacher.engine.observe(t,eye.eye,q,ref.copy())
            if (role=='search' and closed and planned==num and reference0 is not None and t<len(reference0['actions'])
                    and U==reference0['actions'][:t] and u.tolist()==reference0['actions'][t]):
                # Same populated world, exact issued prefix and literal native event
                # continuation. Reuse the already physically played cheap suffix.
                ev0=[r for r in reference0['events'] if r['time']<=t/60.+1.e-8];
                if digest_json(ev0)==digest_json(a.events):
                    zipped=t;break
            if x is not None and under is None and mode!='stock':under=features(x,q,ref,q if prev is None else prev,u0);
            motion=np.max(abs(u-u0));
            if mode!='stock':leases.append(dict(t=t,n=num,mode=mode,body_key=None if under is None else under.tolist(),
                delta=(u[:5]-u0[:5]).tolist(),material=bool(motion>.085)));
            rows.append(dict(t=t,x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist(),mode=mode));
            _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND);U.append(u.tolist());ref=np.clip(ref+u*stride,lo,hi);prev=q.copy();
            if done or capped:break
    if teacher is not None and teacher.priors.digest()!=state_hash:raise ValueError('Frozen acquisition mentor changed memory')
    if zipped is None:
        r=dict(actions=U,events=a.events,placements=a.point_placements(),public_demonstration=rows,cues=cuts,leases=leases);
    else:r=reference0
    O=rally_outcomes(r['events']);s=dict(legal=sum(q['legal'] for q in O),powered=sum(q['powered'] for q in O),offers=len(O),
           winner=sum(q['won_on_return'] for q in O),completed=all(q['reward'] is not None for q in O),no_feed=not O)
    return src.normalize(dict(key=pick,card=c,role=role,summary=s,record=r,cpu=process_time()-start,
                             verified_reused_cheap_prefix=zipped,search_n=search_n,actual_search=[q for q in leases if q['mode']=='search']))


def worker(cores,coach):mentor.worker(cores,'teacher' if coach else 'direct')


def batch(path,J,cores,tag,coach=False):
    p=seal();d=_read(path) if path.exists() else dict(pin=_hash(PLAN),tag=tag,rows=[]);
    if d['pin']!=_hash(PLAN) or d['tag']!=tag:raise ValueError('Mismatch in checkpointed final teaching batch')
    seen={q['key']:q for q in d['rows']};todo=[q for q in J if q[0] not in seen];
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=worker,initargs=(tuple(cores),coach)) as pool:
            for q in pool.imap_unordered(native,todo,chunksize=1):
                seen[q['key']]=q;d['rows']=[seen[j[0]] for j in J if j[0] in seen];_write(path,d);
                print('TT505',path.stem,q['key'],q['summary'],q['search_n'],q['verified_reused_cheap_prefix'],flush=True)
    return d


def acquisition(cores):
    p=seal();D=[]
    for b in p['cases']:
        z,k=b['origin'],b['cue'];D.append((str(z['id']),z['card'],z['shot'],'cheap',k['n'],None,None))
    cheap=batch(CHEAP,D,cores,'exact-learned-temporal-prefix');refs={q['key']:q['record'] for q in cheap['rows']}
    jobs=[(i,c,s,'search',n,refs[i],None) for i,c,s,_,n,_,_ in D];
    return batch(SEARCH,jobs,cores,_hash(CHEAP),coach=True)


def pair(base,mentor0,case):
    z=case['origin'];cue=case['cue'];i=z['leg'];j=cue['tick'];g=mentor0['record'];A,B=map(rally_outcomes,(base['events'],g['events']));
    d,e=base['placements']['delivered'][i],g['placements']['delivered'][i];
    same=base['actions'][:j]==g['actions'][:j] and A[:i]==B[:i] and STOCK.source.direct.lesson.prior.arrival(base['events'],d)==STOCK.source.direct.lesson.prior.arrival(g['events'],e)
    if not same:raise ValueError('Actually reached native incoming or controls changed by teacher before the specified cue')
    Issued=g['leases'];M=[q for q in Issued if q['material']];actual_s=mentor0['actual_search'];
    if not all(q['n']==cue['n'] for q in Issued):raise ValueError('Teacher claimed the wrong receive')
    if M:
        last=M[-1]['t'];b1=e['near_contact'];diff=None if b1 is None else b1['time']*60.-last
    else:diff=None
    complete=mentor0['summary']['completed'];
    present=list(filter(lambda q:q['mode']=='search' and q['material'],actual_s));
    return dict(actual_powered=bool(B[i]['powered']),legal=bool(B[i]['legal']),baseline_legal=bool(A[i]['legal']),
        continuation=sum(r['legal'] for r in B),baseline_score=sum(r['legal'] for r in A),
        touched=bool(e['near_contact']),actual_teacher_distinct=len(present),
        handoff_clocks=diff,active_material=len(M),no_reissue_duplicate=mentor0['verified_reused_cheap_prefix'],completed=complete,
        earned=bool(complete and M and diff is not None and diff>=4. and B[i]['legal']),windows=Issued,origin=cue['key'])


def evidence():
    p=seal();base={q['key']:q['result']['record'] for q in _read(src.CONTROL)['rows']};
    model={r:{w['key']:w for w in _read(f)['rows']} for r,f in [('cheap',CHEAP),('search',SEARCH)]};H=[];C=Counter();
    for x in p['cases']:
        z=x['origin'];k=str(z['id']);a=base[k];E={r:pair(a,q[k],x) for r,q in model.items()};h=E['search'];u=E['cheap'];
        C.update(legal_new_cheap=u['earned'] and not u['baseline_legal'],legal_new_search=h['earned'] and not h['baseline_legal'],
                 new_powered_teacher=h['earned'] and h['actual_powered'] and not h['baseline_legal'] and h['actual_teacher_distinct']>0 and not u['legal'],
                 lost_cheap=u['baseline_legal'] and not u['legal'],lost_search=h['baseline_legal'] and not h['legal'],
                 material_search=h['actual_teacher_distinct']>0,distinct_control=h['active_material']>0,
                 exact_duplicate=h['no_reissue_duplicate'] is not None);
        H.append(dict(group=z['id'],leg=z['leg'],scope=z['scope'],data=E))
    allowed={r['group'] for r in H if any(v['earned'] and v['actual_powered'] and not v['baseline_legal'] for v in r['data'].values())};
    data=src.normalize(dict(plan=_hash(PLAN),cheap=_hash(CHEAP),search=_hash(SEARCH),statistics=C,rows=H,distinct_new=sorted(allowed),gate=len(allowed)>=2));
    _write(RESULT,data);print('TT505 actual evidence',dict(C),sorted(allowed),flush=True);return data


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','acquisition','evidence','all'));a.add_argument('--cores',nargs='+',type=int,default=[2,4]);s=a.parse_args();
    if s.stage=='seal':seal()
    if s.stage in ('acquisition','all'):acquisition(s.cores)
    if s.stage in ('evidence','all'):evidence()
