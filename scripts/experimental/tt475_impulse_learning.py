"""Fit a single direct sagittal policy from measured signed physical responses."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np

from . import tt475_impact_policy as x
from . import tt435_effect_report as paired
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=x.ROOT;PIN=ROOT/'update-protocol.json';GRADED=ROOT/'effect-audit.json';WITNESS=ROOT/'trained-physics.json.gz'
EXAM=ROOT/'held-physical.json.gz'


def seal():
    p=x.seal()
    if PIN.exists():
        s=_read(PIN)
        if any(_hash(Path(f))!=h for f,h in s['pins'].items()):raise ValueError('Changed frozen adaptive update')
        return s
    s=dict(pins={str(f):_hash(f) for f in (Path(__file__),x.PLAN)},
           estimator='Pool physically matched per-release central differences of actual paid-minus-fault value. '
                     'Penalize losses above the small observed optical tie-break. Use all three motor response directions equally '
                     'and estimate one new sagittal map by regularized signed regression, not action lookup or prior move playback. '
                     'Every currently missed branch must demonstrate more than just changed task units to advance.',
           reward='Actual official legal is 1, including an outright winning shot. Extra penalty of 0.45 when disturbing a prior paid '
                  'receipt. Small public optical tie-break up to .12 for confirmed outward progress and observed passage near '
                  'the actual successful vertical band. A missing cue/plane or departure cannot be substituted with a target.',
           selection='Fit and freeze exactly one resulting feedback map. On the same development receipts, require '
                     '≥2 distinct formerly unpaid cues genuinely scored and zero prior paid loss. At least three distinct bodies '
                     'must have material signed actuator changes before installing the map. Open the separately sealed 16 new '
                     'full games only upon this physical gate; evaluate every started point natively to termination.')
    _write(PIN,s);return s


def quality(v):
    if v['status']!='observed_outward':return .0
    f=v['crossings'][1];p=v['observed_forward_m']
    score=.028+.038*min(1.,(p or 0.)/.98)
    if f is not None:
        z=f[2];score+=.053*np.exp(-((max(0.,1.32-z,z-1.55))/.22)**2)
    return float(score)


def value(b,whose):
    r=b['actual']['reward']
    return (float(r) if r is not None else 0.)-.45*float(bool(whose and r==0))+quality(b['outgoing'])


def attained(a,b,c):
    T=a['game']['public'];Z=b['game']['public'];j=c['tick'];model,_=x.body()
    records=[]
    for h in (4,8):
        t=j+h
        if t>=min(len(T),len(Z)) or any(v[t][1] is None or v[t][1][4]>-.6 for v in (T,Z)):continue
        aa,ab,ba,bb=model.predict([T[t-2][2],T[t][2],Z[t-2][2],Z[t][2]])
        records.append(dict(clocks=h,translation_m=(ab[:3]-bb[:3]).tolist(),
                            body_velocity_difference_mps=((ab[:3]-aa[:3]-bb[:3]+ba[:3])*30).tolist(),
                            face_change=((ab[5]-aa[5]-bb[5]+ba[5])*30)))
    ctl=max((np.max(np.abs(np.asarray(u)-v)) for u,v in zip(a['game']['actions'][j:j+10],b['game']['actions'][j:j+10])),default=0.)
    return dict(actual_signed_delta=float(ctl),distinct_body=records)


def derive():
    seal();p=x.seal();d=_read(x.ACTUAL);c=_read(x.CASES)
    if d['plan']!=_hash(x.PLAN) or d['cases']!=_hash(x.CASES) or len(d['rows'])!=len(c['cases']):
        raise ValueError('All preexpressed variants must physically finish')
    if x.MODEL.exists():
        q=_read(x.MODEL)
        if q['source']!=_hash(x.ACTUAL) or q['rules']!=_hash(PIN):raise ValueError('A different training stream already owns the learned policy')
        return q
    grades=[];G=Counter();groups={k:Counter() for k in x.KINDS};
    for z in d['rows']:
        c=z['case'];r=z['branches'];G['paid_controls']+=c['earned']==1
        G['known_deficits']+=c['earned']==0
        for j in range(3):
            a,b=r[2*j:2*j+2];
            if a['sign']!=-1 or b['sign']!=1 or not a['direction']==b['direction']==j:
                raise ValueError('Signed physical comparisons were not stored pairwise')
            vals=[value(v,c['earned']) for v in (a,b)];pub=[v['actual']['reward'] for v in (a,b)];des=[v['outgoing'] for v in (a,b)];
            physical=attained(b,a,c);g=groups[c['classification']];g['pairs']+=1;g['physical']+=physical['actual_signed_delta']>.09
            g['higher_legal']+=pub[1]>pub[0];g['lower_legal']+=pub[1]<pub[0];
            g['new_legal']+=bool(not c['earned'] and max(pub)==1)
            g['paid_loss']+=bool(c['earned'] and min(pub)==0)
            g['first_plane_visible']+=int(sum(v['crossings'][0] is not None for v in des));
            g['far_plane_visible']+=int(sum(v['crossings'][1] is not None for v in des));
            grades.append(dict(id=z['id'],group=c['classification'],leg=c['leg'],direction=j,
                         legal=pub,shaped_delta=float(vals[1]-vals[0]),signed_body=physical,
                         both_visible=[v['status']=='observed_outward' for v in des]))
    strength=[];gain=Counter();lost=Counter()
    for j in range(3):
        q=[z for z in grades if z['direction']==j and z['signed_body']['actual_signed_delta']>.09];
        if not q:strength.append(0.);continue
        terms={v:np.array([z['shaped_delta'] for z in q if z['group']==v]) for v in x.KINDS}
        avg={k:float(np.mean(q)) if len(q) else 0. for k,q in terms.items()}
        w=np.sum([1.0*avg['forward_short'],.85*avg['reverse_floor'],.52*avg['unknown_fault'],.82*avg['paid']]);strength.append(float(w))
        for z in q:
            for k,sign in enumerate((-1,1)):
                if z['group']!='paid' and z['legal'][k]==1:gain[(j,sign)]+=1
                if z['group']=='paid' and z['legal'][k]==0:lost[(j,sign)]+=1
    E=np.asarray(strength);Q=np.asarray(p['fit_directions']);
    # A weak dense signal is useful for causal credit but cannot instantiate a
    # proposed policy without some actual positive legal local control evidence.
    ever=[z for z in grades if z['group']!='paid' and 1 in z['legal']];first_pass=len({z['id'] for z in ever})>=2
    physics=len({z['id'] for z in grades if z['signed_body']['actual_signed_delta']>.09})>=3
    if np.linalg.norm(E)<1.e-8:mix=np.zeros_like(Q[0]);candidates=False
    else:
        g=(E/np.sum(abs(E)))@Q.reshape(3,-1);mix=(.62*g).reshape(2,3);candidates=True
    s=dict(rules=_hash(PIN),source=_hash(x.ACTUAL),signed_weights=strength,beta=mix.tolist(),
           requires_physical_retest=bool(candidates and first_pass and physics),total_gain=len({z['id'] for z in ever}),
           release_distinct_physical_authority=physics,positive_cases=sorted({z['id'] for z in ever}),
           aggregate_actual_gain={str(k):v for k,v in gain.items()},aggregate_actual_loss={str(k):v for k,v in lost.items()})
    _write(GRADED,dict(practice=_hash(x.ACTUAL),rules=_hash(PIN),counts={k:dict(v) for k,v in groups.items()},rows=grades));_write(x.MODEL,s)
    print('TT475 measured field',s,'acquired groups',groups,flush=True);return s


def trial(z):
    c,shot,theta,clock,role=z;ori=process_time();f=x.apply(c,shot,theta,clock);return dict(id=c['id'],role=role,game=f,cpu_s=process_time()-ori)


def play(cores,stage):
    p=x.seal();m=derive();c=x.enroll();a=_read(x.BASELINE);b={r['id']:r['row'] for r in a['rows']}
    if not m['requires_physical_retest']:return None
    if stage=='sense':
        d=p['rounds']['practice'];by={a['id']:a for a in d['assessment']}
        tasks=[(by[z['id']],d['shots'][str(z['id'])],m['beta'],z['tick'],'learned') for z in c['cases']];f=WITNESS
    else:
        if not _read(ROOT/'training-results.json')['advance']:return None
        d=p['rounds']['transfer'];f=EXAM
        tasks=[(z,d['shots'][str(z['id'])],m['beta'] if role=='learned' else None,None,role) for z in d['assessment'] for role in ('base','learned')]
    n=_read(f) if f.exists() else dict(plan=_hash(x.PLAN),model=_hash(x.MODEL),rows=[])
    if n['plan']!=_hash(x.PLAN) or n['model']!=_hash(x.MODEL):raise ValueError('Different actual direct policy used')
    seen={(r['id'],r['role']):r for r in n['rows']};q=[z for z in tasks if (z[0]['id'],z[-1]) not in seen]
    if q:
        with get_context('spawn').Pool(len(cores),initializer=x.M.worker,initargs=(tuple(cores),)) as w:
            for z in w.imap_unordered(trial,q,chunksize=1):
                seen[(z['id'],z['role'])]=z;n['rows']=[seen[(r[0]['id'],r[-1])] for r in tasks if (r[0]['id'],r[-1]) in seen];
                _write(f,n);print('TT475 actual',stage,z['id'],z['role'],z['game']['own'],z['game']['far'],len(z['game']['impulse']),flush=True)
    if stage=='sense':
        result=[];gain=[];drop=[]
        for r,native in zip(n['rows'],c['cases'],strict=True):
            j=native['leg'];z=r['game'];old=b[r['id']];t=native['tick'];game_return=rally_outcomes(z['events']);
            if z['actions'][:t]!=old['actions'][:t] or x.raw_policy.prior.arrival(z['events'],z['placements']['delivered'][j])!=native['arrival']:
                raise ValueError('The fitted trial changed its prior physically matched arm approach')
            v=game_return[j]['reward'];old=native['earned']
            if v==1 and old==0:gain.append(r['id'])
            if old==1 and v==0:drop.append(r['id'])
            result.append(dict(id=r['id'],leg=j,type=native['classification'],base=old,after=v,powered=game_return[j]['powered'],
                               real_correction_clocks=len(z['impulse']),departure=x.public_out(z,j,t)))
        a=dict(model=_hash(x.MODEL),tape=_hash(WITNESS),rows=result,gains=gain,losses=drop,advance=bool(len(gain)>=2 and not drop))
        _write(ROOT/'training-results.json',a);print('TT475 earned holdout permission',a['advance'],gain,drop,flush=True)
        return a
    a=[{**r['game'], 'id':r['id']} for r in n['rows'] if r['role']=='base'];b=[{**r['game'], 'id':r['id']} for r in n['rows'] if r['role']=='learned']
    d=paired.pair(a,b);q={}
    from .tt446_late_report import profile
    for k,sub in (('base',a),('learned',b)):
        T=Counter()
        for z in sub:T.update(profile(z))
        v=[z['own'] for z in sub];q[k]=dict(**dict(T),own=v,median=float(np.median(v)),zeros=v.count(0),five=sum(x>=5 for x in v),ten=sum(x>=10 for x in v))
    _write(ROOT/'held-results.json',dict(tape=_hash(EXAM),model=_hash(x.MODEL),roles=q,same_receipts=d))
    print('TT475 held full',q,d['actual_exact'],flush=True);return q


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('step',choices=('seal','derive','sense','held'));a.add_argument('--cores',nargs='+',type=int,default=[1,4]);p=a.parse_args()
    if p.step=='seal':seal()
    elif p.step=='derive':derive()
    else:play(p.cores,p.step)
