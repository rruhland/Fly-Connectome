"""Can the same feedback perturbation predict the same physical departure on another release?"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import tt431_reward_feedback as t
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt436_paired_effect_transfer')
PLAN = ROOT / 'protocol.json'
RESULT = ROOT / 'results.json'
PAIR_LEDGER = ROOT / 'paired-effects.json.gz'
SOURCE = t.source.ARCHIVE
FILES = tuple(t.ROOT/f'generation-{g}.json.gz' for g in range(1,t.GENS+1))
BASE = t.ROOT/'zero-physical.json.gz'
DIRECTION_SCALE = np.repeat(np.asarray(t.WIDTH).ravel(),5)
DT = 1/60
ACTION_WINDOWS = ((0,4),(4,8),(8,12))
MODELS = ('direction','public_context','enacted_diagnostic')
RIDGES = dict(direction=8.,public_context=8.,enacted_diagnostic=8.)
TARGETS = ('vx','vy','vz','paid','powered')


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p['pins'].items()):raise ValueError('Prior physical experiment or readout changed')
        return p
    files=(Path(__file__),*FILES,BASE,SOURCE,t.PLAN)
    p=dict(schema='tt436-retrospective-physical-signed-effect-transfer',pins={str(f):_hash(f) for f in files},
           data='All saved TT431 opponent-identical mirrored physical branches during optimization; TT431 optimizer-excluded '
                'candidate-vs-unmodified physical practice archived separately. No TT431 whole-point final cards or scores.',
           split='Leave one entire release out. Harder check also excludes the entire optimizer generation of each query. '
                 'Fit one final map only on the actual mirrored pairs and apply unchanged to the six optimizer-excluded cases.',
           transform='Half signed physical difference in each target; output is what enacting the other sign changes. '
                     'Direction uses the assigned signed 8×5 parameter difference. Context adds contemporaneous optics and '
                     'encoders at the original allocation cut. Enacted diagnostic reads motor differences for the first '
                     'fixed 12 precontact clocks on both actual branches and is explicitly not an available prospective input.',
           errors='Report RMS vs predicting no effect, signed ranking for changes including legal/pay direction and powered '
                  'reply, and coherence across distinct bodies assigned the very same probe. Retain actual nonpaying exits.',
           fitting=dict(ridge=RIDGES,context_interaction=.42,phase_rate_mean_windows=ACTION_WINDOWS,
                        no_intercept='Signs reverse the prediction identically. Equal overall weight per distinct source release. '
                        'Weights and phase scales fixed before cross-validation; no tune on any held physical point.',
                        near_control='None. Native separation velocity is an evaluator truth label only.'))
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    return p


def native_exit(branch):
    """Evaluator label from first separation of the physically hit near ball."""
    hit=branch['touch']
    if hit is None:return None
    start=hit['time']
    e=next((e for e in branch['events'] if e.get('collider')=='learner_racket'
            and start < e['time'] < start + .1),None)
    return None if e is None else np.asarray(e['velocity'])


def flight_key(case,row):
    sensor=row['tt386']['sensor']; tick=case['tick']; _,x,q,ref,_=sensor[tick]
    if x!=case['optical']:raise ValueError('Mismatched original physical public cue')
    q=np.asarray(q);ref=np.asarray(ref); old=np.asarray(sensor[max(0,tick-2)][2]); x=np.asarray(x)
    # No hidden current geometry. Use recorded current/past public quantities only.
    raw=np.r_[x[0]/.15,(x[2]-.88)/.18,x[3]/1.0,(x[4]+3.8)/.75,(x[5]+.20)/1.7,
              q[0]/.45,(q[2]+1.70)/.42,(q[4]+.75)/.47,(q[0]-old[0])/.09,(q[4]-old[4])/.095,
              (ref[0]-q[0])/.12,(ref[4]-q[4])/.12]
    return np.clip(raw,-2.0,2.0)


def commanded_difference(case,a,b):
    n=ACTION_WINDOWS[-1][1]
    # Don't include a movement issued after the physical contact in this diagnostic input.
    end=int(np.floor((min(x['time'] for x in (a['touch'],b['touch']) if x is not None) -
                       case['tick']*DT)/DT + 1e-8)) if a['touch'] and b['touch'] else n
    if end<n or min(len(a['actions']),len(b['actions']))<n:return None
    delta=.5*(np.asarray(a['actions'])[:n,:5]-np.asarray(b['actions'])[:n,:5])
    return np.concatenate([np.mean(delta[i:j],axis=0) for i,j in ACTION_WINDOWS])/.18


@dataclass
class Contrast:
    release: int
    generation: int
    probe: int
    role: str
    direction: np.ndarray
    context: np.ndarray
    executed: np.ndarray|None
    value: np.ndarray
    details: dict


def build(g,probe,role,case,row,w1,w2,plus,minus):
    if any(x['censored'] or x['arrival']!=case['input_sha256'] for x in (plus,minus)):
        raise ValueError('A nonmatched physical label cannot supply a signed effect')
    va,vb=map(native_exit,(plus,minus)); ot=plus['touch']; ct=minus['touch']
    goals=[z['outgoing_optical']['crossings'] for z in (plus,minus)]
    v=0.5*(va-vb) if va is not None and vb is not None else np.full(3,np.nan)
    y=np.r_[v,.5*(plus['paid']-minus['paid']),.5*(plus['answer']-minus['answer'])]
    body_shift=None if not ot or not ct else np.linalg.norm(np.asarray(ot['racket'])-ct['racket'])
    relative_hit_shift=None if not ot or not ct else np.linalg.norm((np.asarray(ot['ball'])-ot['racket'])-(np.asarray(ct['ball'])-ct['racket']))
    first=goals[0][1]; second=goals[1][1]
    optical_delta=None if first is None or second is None else (.5*(np.asarray(first[1:])-second[1:])).tolist()
    info=dict(arrival=case['input_sha256'],archived_source_paid=case['archive_paid'],late=case['leg']>0,
              signs_paid=[plus['paid'],minus['paid']],signs_powered=[plus['answer'],minus['answer']],
              touch=[bool(ot),bool(ct)],native_exit=[None if z is None else z.tolist() for z in (va,vb)],
              impact_clock_delta=None if not ot or not ct else (ot['time']-ct['time'])/DT,
              contact_body_position_difference_m=body_shift, relative_hit_displacement_m=relative_hit_shift,
              y_minus065_optical_delta=optical_delta,optical_complete=[all(z) for z in goals])
    d=.5*(np.asarray(w1)-np.asarray(w2)).ravel()/DIRECTION_SCALE
    return Contrast(case['id'],g,probe,role,d,flight_key(case,row),commanded_difference(case,plus,minus),y,info)


def load():
    p=_read(t.PLAN); prior=_read(SOURCE); zero=_read(BASE)
    cases=p['source_roles']['train']+p['source_roles']['validate']
    zeros={c['id']:r for c,r in zip(cases,zero['rows'],strict=True)}
    if zero['plan']!=_hash(t.PLAN):raise ValueError('Baseline fits a different physical course')
    train=[];test=[]
    for g,f in enumerate(FILES,1):
        a=_read(f)
        if a['protocol']!=_hash(t.PLAN) or a['generation']!=g:raise ValueError('Source protocol mismatch')
        for j in range(4):
            left,right=2*j+1,2*j+2
            for k,c in enumerate(a['roster']):
                row=prior['rows'][c['index']]
                train.append(build(g,j,'mirror',c,row,a['weights'][left],a['weights'][right],a['physical'][left][k],a['physical'][right][k]))
        for k,(c,branch) in enumerate(zip(p['source_roles']['validate'],a['validation'],strict=True)):
            row=prior['rows'][c['index']]
            test.append(build(g,k,'candidate-vs-zero',c,row,a['chosen'],np.zeros(t.SHAPE),branch,zeros[c['id']]))
    if set(z.release for z in train)&set(z.release for z in test):
        raise ValueError('A historical optimizer-excluded source leaked into fitting')
    return train,test


def features(case,mode):
    if mode=='direction':return case.direction
    if mode=='public_context':return np.r_[case.direction,.42*np.multiply.outer(case.context,case.direction).ravel()]
    if mode=='enacted_diagnostic':return case.executed
    raise ValueError(mode)


def fit(x,y,releases,ridge):
    g, i, n=np.unique(releases,return_inverse=True,return_counts=True)
    w=len(x)/len(g)/n[i]
    # Dual ridge keeps the higher-dimensional preregistered interaction cheap.
    z=x*np.sqrt(w[:,None])
    b=np.linalg.solve(z@z.T+ridge*np.eye(len(z)), y*np.sqrt(w))
    return z.T@b


def predictions(train,tests=None,mode='direction',both=False):
    estimates=[]
    rows=tests if tests is not None else train
    grouped=defaultdict(list)
    for i,z in enumerate(rows):
        if features(z,mode) is not None:
            grouped[(z.release,z.generation if both else None) if tests is None else (None,None)].append((i,z))
    for watched,v in grouped.items():
        blocked,gen=watched
        held=[z for z in train if z.release!=blocked and z.generation!=gen and features(z,mode) is not None]
        if not held:continue
        x=np.array([features(a,mode) for a in held]);Y=np.array([a.value for a in held]);g=np.array([a.release for a in held])
        Q=np.array([features(a,mode) for _,a in v]);estimate=[]
        for ty in Y.T:
            mask=np.isfinite(ty)
            estimate.append(Q@fit(x[mask],ty[mask],g[mask],RIDGES[mode]))
        for (i,z),y in zip(v,np.asarray(estimate).T,strict=True):
            estimates.append(dict(row=i,release=z.release,generation=z.generation,estimate=y.tolist(),
                                  measured=[float(v) if np.isfinite(v) else None for v in z.value]))
    return sorted(estimates,key=lambda z:z['row'])


def stats(rows):
    if not rows:return None
    y=np.array([z['measured'] for z in rows],dtype=float); p=np.array([z['estimate'] for z in rows])
    ids=np.array([z['release'] for z in rows])
    sm={}
    for i,k in enumerate(TARGETS):
        valid=np.isfinite(y[:,i]); xx=y[valid,i]; zz=p[valid,i]
        g=ids[valid]
        rw=np.array([1/np.sum(g==sel) for sel in g]);rw/=rw.sum()
        metric=float(np.sqrt(rw@((xx-zz)**2)));base=float(np.sqrt(rw@(xx**2)))
        signal=np.flatnonzero(abs(xx)>(.04 if i<3 else 0.))
        if len(signal):
            got=int(sum(np.sign(xx[signal])==np.sign(zz[signal])))
            directions=[int(sum(np.sign(xx[signal][g[signal]==v])==np.sign(zz[signal][g[signal]==v])))/int(sum(g[signal]==v))
                        for v in np.unique(g[signal])]
        else:got=0;directions=[]
        sm[k]=dict(n=int(len(xx)),rms=metric,zero_rms=base,sign_correct=got,sign_cases=len(signal),
                   sign_accuracy_equal_release=float(np.mean(directions)) if directions else None)
    return sm


def coherence(rows):
    cohorts=defaultdict(list)
    for v in rows:cohorts[(v.generation,v.probe)].append(v)
    tall={}
    for i,k in enumerate(TARGETS):
        matches=conflicts=allAgree=0; used=0; deltas=[]
        for group in cohorts.values():
            tol=.04 if i<3 else 0.
            vals=[z.value[i] for z in group if np.isfinite(z.value[i]) and abs(z.value[i])>tol]
            if len(vals)<2:continue
            used+=1
            m=sum(bool(v>0) for v in vals); b=len(vals)-m
            matches+=m*(m-1)//2+b*(b-1)//2;conflicts+=m*b
            allAgree+=not (m and b)
        tall[k]=dict(probe_cohorts_with_two_informative_cases=used,agree_pairs=matches,disagree_pairs=conflicts,
                     unanimous_cohorts=allAgree)
    return tall


def actual_geometry(rows):
    good=[r for r in rows if r.details['y_minus065_optical_delta'] is not None and r.details['native_exit'][0] is not None
          and r.details['native_exit'][1] is not None]
    native=np.array([r.value[:3] for r in good]); stereo=np.array([r.details['y_minus065_optical_delta'] for r in good])
    ans=dict(total=len(rows),same_still_touched=sum(all(z.details['touch']) for z in rows),
             both_two_planes=sum(all(z.details['optical_complete']) for z in rows),
             both_far_camera_plane=len(good),
             rms_effect_camera=None if not len(good) else np.sqrt(np.mean(stereo**2,axis=0)).tolist(),
             z_sign_agreement_native_vs_later_stereo=None if not len(good) else int(np.sum(np.sign(native[:,2])==np.sign(stereo[:,1]))),
             abs_native_impact_time_delta_ticks=np.quantile([abs(z.details['impact_clock_delta']) for z in rows
                        if z.details['impact_clock_delta'] is not None],[.1,.5,.9]).tolist(),
             actual_contact_body_delta_mm=np.quantile([1000*z.details['contact_body_position_difference_m'] for z in rows
                        if z.details['contact_body_position_difference_m'] is not None],[.1,.5,.9]).tolist())
    return ans


def run():
    p=seal();a,v=load()
    result={}
    splits=(('unseen_release',None,False),('unseen_release_and_generation',None,True),('optimizer_excluded_archives',v,False))
    for name,data,both in splits:
        result[name]={}
        for mode in MODELS:
            z=predictions(a,data,mode,both)
            result[name][mode]=dict(stats=stats(z),details=z)
    out=dict(protocol=_hash(PLAN),train_releases=sorted(set(z.release for z in a)),
             optimizer_excluded_releases=sorted(set(z.release for z in v)),
             train_outcomes=actual_geometry(a),archived_other_outcomes=actual_geometry(v),
             compare_same_actual_signed_probe=coherence(a),prediction=result)
    def item(z):
        return dict(id=z.release,generation=z.generation,probe=z.probe,role=z.role,direction=z.direction.tolist(),
                    public_context=z.context.tolist(),actually_issued=None if z.executed is None else z.executed.tolist(),
                    physical_contrast=z.details,y=[float(v) if np.isfinite(v) else None for v in z.value])
    _write(PAIR_LEDGER,dict(protocol=_hash(PLAN),physical=[item(z) for z in a+v]))
    _write(RESULT,out)
    print('TT436 physical contrasts',out['train_outcomes'],out['compare_same_actual_signed_probe'],flush=True)
    for s,m in result.items():
        print(s, {n:{k:(round(d['rms']/d['zero_rms'],2),d['sign_correct'],d['sign_cases']) if d['zero_rms'] else None
                     for k,d in o['stats'].items()} for n,o in m.items()},flush=True)
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','run'))
    globals()[a.parse_args().stage]()
