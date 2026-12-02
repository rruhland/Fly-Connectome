"""Can public evidence from our own outgoing stroke forecast a deep TT273 reply?"""
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import process_time

import numpy as np

from . import tt302_original_stereo_replay as rgb, tt309_native_low_census as bench
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BallFlight
from .tt37_opponent import arena
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt345_outbound_anticipation')
GATES=(0.,.45)
SCALE=np.array([.25,.20,.20,1.,2.,2.5])
DEPTH=-1.40
RIDGE=.08
DT=1/60.
LEAD=.210  # original TT228 gained motor authority at this pre-far-contact lead; not a universal limit
NAMES=('reply_x','reply_z','low','low_middle')
TRAIN='tt287-live'
TEST='tt291-live'


def seal():
    p=_read(rgb.PLAN)
    deck={k:[v for v in p['roster'] if v['source']==k] for k in (TRAIN,TEST)}
    assert not {v['id'] for v in deck[TRAIN]}&{v['id'] for v in deck[TEST]}
    inputs=[Path(__file__),Path(bench.__file__),rgb.PLAN,*[rgb.SOURCES[t] for t in deck],
            *(rgb.ROOT/(rgb.key(v)+'.json.gz') for part in deck.values() for v in part)]
    memo=dict(schema='tt345-fixed-public-outgoing-before-far-stroke-v1',train=deck[TRAIN],assess=deck[TEST],gates=list(GATES),
              scale=SCALE.tolist(),ridge=RIDGE,fixed_depth=DEPTH,lead_reference=LEAD,inputs={str(f):_hash(f) for f in inputs},
              task='Every own legal return (exclude the launcher) on the earlier and later ordinary TT273 release cohorts. '
                   'After a prior public opponent legal score, use first actual 30 Hz stereo frame on an observed outbound '
                   '0/.45 m crossing with three coherent past stereo positions; no future frames. Compute the local signed '
                   'velocity and fit only the outgoing public six fields. Predict actual receipt x,z or low/low-middle at '
                   'the fixed deep y plane, separately conditional on a legal far answer, and whether a far answer is legal. '
                   'Native evaluator scores clock/incoming labels only. No IDs, partner controls, request/menu, ball truths, '
                   'future optical frames, or native time enter a predictor. No stance or new games/renders.',
              grade='Comparison to same training cohort constant [mean x,mean z,low prevalence,low-middle prevalence] and '
                    'actual far-response rate. Equal measured-release weight in fit and held loss. Missing optical or '
                    'post-impact view abstains and falls back to base-rate; report coverage and lead separately. '
                    'Incoming label only from isolated native table-departure segment anchored to the recorded actual '
                    'pre-contact/terminal remaining ball; no path after own touch. Unobserved/censored labels excluded '
                    'from both error calculations, all retained in coverage. Deep low at z<1.0m, middle abs(x)<=.25m. '
                    'A decisive lead needs simultaneous >=10% low Brier and z MAE gains at one clock, on a held matched '
                    'conditional subset with at least 12 actual low cases and half its opportunities >=210ms before far impact. '
                    'No retuning gates, law, target, split or regression after readout.')
    f=ROOT/'protocol.json';ROOT.mkdir(parents=True,exist_ok=True)
    if f.exists() and _read(f)!=memo:raise ValueError('A sealed measurement changed')
    if not f.exists():_write(f,memo)
    return memo


def gate_candidates(public_frames, lo, end):
    """First public crossing per gate, using only earliest causal stereo. end re-arms at next public far score."""
    history=[]; out={}; previous=None
    for p in public_frames:
        t=p['tick']*DT
        if not lo<=t<end or p['point'] is None or p['reprojection_px']>1.8:continue
        x=np.asarray(p['point']);y=x[1]
        if not (.69<x[2]<1.60 and abs(x[0])<.85):continue
        history.append((t,x)); history=history[-3:]
        if len(history)<3:previous=y;continue
        tt=np.array([b[0] for b in history]);q=np.array([b[1] for b in history]);tc=tt-tt.mean()
        v=(tc@q)/(tc@tc)
        if tt[-1]-tt[0]<=.101 and np.all(np.diff(q[:,1])>0.) and .65<v[1]<10 and abs(v[0])<6 and abs(v[2])<8:
            for g in GATES:
                if str(g) not in out and previous<g<=y:
                    out[str(g)]=dict(tick=p['tick'],x=np.r_[x,v].tolist(),earliest_input_s=float(tt[0]))
        previous=y
    return out


def deep_label(flight, r, o, trace):
    h=o['near_contact']; events=r['events']; bounce=o['near_bounce']['time']; far=o['far_contact']['time']
    far_departure=next(e for e in events if e.get('collider')=='rival_racket' and e['kind']=='separation' and far<=e['time']<=bounce)
    end=h['time'] if h else events[-1]['time']
    dep=bench.table_separation(events,o,end)
    if dep is None:return None,'no_post_bounce_separation',None
    end=next((e['time'] for e in events if dep['time']<e['time']<end and e['kind'] in ('net','contact','bounce')),end)
    path=bench.launch_native(flight,dep,end)
    mat=bench.anchored(path,trace,far_departure['time'])
    if mat is None or not mat['matched']:return None,'unmatched_filter_anchor',None
    p=path[:mat['index']+1]; choose=np.flatnonzero((p[:-1,2]>=DEPTH)&(p[1:,2]<DEPTH))
    if not len(choose):return None,'early_contact_censor' if h else 'plane_not_attained',None
    i=int(choose[0]);a=(p[i,2]-DEPTH)/(p[i,2]-p[i+1,2]);cross=p[i]+a*(p[i+1]-p[i])
    return [float(cross[1]),float(cross[3])],'actual_before_touch',float(cross[0])


def scene(doc, v, flight):
    r=doc['rows'][v['i']]; f=rgb.ROOT/(rgb.key(v)+'.json.gz'); p=_read(f)
    if not p['same_events_placements_score'] or p['event_sha256']!=digest_json(r['events']) or p['actions_sha256']!=digest_json(r['actions']):
        raise ValueError('Wrong or drifted archived public RGB observations')
    offers={o['leg']:o for o in r['placements']['delivered']}; traces={t['leg']:t for t in r['tt278']}
    term=len(r['actions'])*DT; out=[]
    for leg, prior in offers.items():
        if not prior['near_landed']:continue
        next_=offers.get(leg+1);since=prior['near_bounce']['time']; before=next_['near_bounce']['time'] if next_ else term
        own_score=next(e['time'] for e in r['events'] if e['kind']=='legal_return' and e['side']==1 and since<e['time']<before)
        far=next_['far_contact']['time'] if next_ else None
        out_touch=prior['near_contact']['time']; gates=gate_candidates(p['stereo_exposures'],since,before)
        label,note,at=deep_label(flight,r,next_,traces[leg+1]) if next_ else (None,'no_legal_far_answer',None)
        for g in gates.values():
            g['after_actual_own_hit']=g['tick']*DT>=out_touch
            g['before_actual_far_hit']=None if far is None else g['tick']*DT<far
            g['lead_s']=None if far is None else far-g['tick']*DT
            g['already_own_score']=g['tick']*DT>=own_score
        out.append(dict(release=v['id'],later_leg=leg+1,public_prior_score_s=since,public_own_pays_s=own_score,
                        native_far_contact_s=far,evidence_gates=gates,label_at_deep_plane=label,physical_label_status=note,
                        depth_clock_s=at,far_answer=next_ is not None))
    assert len(out)==r['score']['learner']
    return out


def weight(rows):
    counts=Counter(r['release'] for r in rows)
    return np.array([1/counts[r['release']] for r in rows])


def define(r,outcome):
    if outcome=='response':return [float(r['far_answer'])]
    x,z=r['label_at_deep_plane'];return [x,z,float(z<1.),float(z<1. and abs(x)<=.25)]


def avail(r,gate):
    p=r['evidence_gates'].get(gate)
    return p is not None and p['after_actual_own_hit'] and p['before_actual_far_hit'] is not False


def fit_prediction(rows,gate,outcome):
    # Learning and baselines use exactly the same eligible training releases. The replacement mean is
    # the train availability-aligned prior, so improvements cannot be a cohort-missingness artifact.
    source=[r for r in rows if (outcome=='response' or r['label_at_deep_plane'] is not None) and avail(r,gate)]
    Y=np.array([define(r,outcome) for r in source]);w=weight(source); x=np.array([r['evidence_gates'][gate]['x'] for r in source]);
    center=np.average(x,axis=0,weights=w); X=np.c_[np.ones(len(x)),np.clip((x-center)/SCALE,-4,4)]
    g=np.diag([0.,*([RIDGE]*6)])*sum(w); b=np.linalg.solve(X.T@(X*w[:,None])+g, X.T@(Y*w[:,None]))
    return np.average(Y,axis=0,weights=w),b,center,len(source),len({r['release'] for r in source})


def measure(train,held,gate,outcome):
    m,b,c,n,n_group=fit_prediction(train,gate,outcome); names=NAMES if outcome=='conditional_receipt' else ('legal_far_answer',)
    y=[]; pred=[]; available=[]; group=[]
    for r in held:
        if outcome!='response' and r['label_at_deep_plane'] is None:continue
        group.append(r);y.append(define(r,outcome)); u=avail(r,gate);available.append(u)
        v=np.r_[1.,np.clip((np.array(r['evidence_gates'][gate]['x'])-c)/SCALE,-4,4)]@b if u else m.copy()
        v[-(2 if outcome=='conditional_receipt' else 1):]=np.clip(v[-(2 if outcome=='conditional_receipt' else 1):],0.,1.)
        pred.append(v.tolist())
    y=np.array(y);pred=np.array(pred);available=np.array(available);w=weight(group)
    dist=lambda q: np.c_[abs(q[:,:2]), q[:,2:]**2] if outcome=='conditional_receipt' else q**2
    losses=[dist(pred-y),dist(m-y)]
    def score(sub):
        return dict(n=int(sum(sub)),by_release=len({r['release'] for r,u in zip(group,sub,strict=True) if u}),
                    actual=np.average(y[sub],axis=0,weights=w[sub]).tolist(),
                    cue_loss=dict(zip(names,np.average(losses[0][sub],axis=0,weights=w[sub]).tolist(),strict=True)),
                    prior_loss=dict(zip(names,np.average(losses[1][sub],axis=0,weights=w[sub]).tolist(),strict=True))) if np.any(sub) else None
    common=[r for r,u in zip(group,available,strict=True) if u]
    lead=[r['evidence_gates'][gate]['lead_s'] for r in common if r['evidence_gates'][gate]['lead_s'] is not None]
    best=sorted(zip(group,pred,available,strict=True),key=lambda it:(-float(it[1][-1]),it[0]['release'],it[0]['later_leg']))
    low_topq=None
    if outcome=='conditional_receipt':
        picks=[r for r,p,u in best if u][:max(len(common)//4,1)];
        low_topq=dict(n=len(picks),actual_low=sum(r['label_at_deep_plane'][1]<1. for r in picks),
                      actual_low_middle=sum(r['label_at_deep_plane'][1]<1. and abs(r['label_at_deep_plane'][0])<=.25 for r in picks))
    return dict(train_rows=n,train_releases=n_group,frozen_prior=dict(zip(names,m.tolist(),strict=True)),
                held_all=score(np.ones(len(y),bool)),held_with_cue=score(available),
                held_actual_low=int(sum(y[available,2])) if outcome=='conditional_receipt' else None,
                lead_quantiles_s=np.quantile(lead,[0.,.1,.5,.9,1.]).tolist() if lead else None,
                at_least_210_ms=sum(t>=LEAD for t in lead),expects_far_n=len(lead),top_quarter_low_middle=low_topq,
                forecasts=[dict(release=r['release'],leg=r['later_leg'],available=bool(a),proposed=x.tolist(),actual=y_.tolist())
                           for r,a,x,y_ in zip(group,available,pred,y,strict=True)])


def run():
    t=process_time();p=seal(); data={}
    with closing(arena(width=32,height=24)) as a:
        flight=BallFlight(a)
        for s,deck in [('train',p['train']),('held',p['assess'])]:
            d=_read(rgb.SOURCES[deck[0]['source']]);data[s]=[r for v in deck for r in scene(d,v,flight)]
    report={str(g):{k:measure(data['train'],data['held'],str(g),k) for k in ('conditional_receipt','response')} for g in GATES}
    stats={k:dict(own_pays=len(r),received=sum(x['far_answer'] for x in r),label_status=dict(Counter(x['physical_label_status'] for x in r))) for k,r in data.items()}
    _write(ROOT/'results.json',dict(protocol_sha256=_hash(ROOT/'protocol.json'),candidate_gates=report,coverage=stats,cases=data,
                                   cpu_s=process_time()-t,new_games=0,new_camera_frames=0))
    print(stats)
    for k,qs in report.items():
        for q,v in qs.items():print(k,q,{k:w for k,w in v.items() if k!='forecasts'})


if __name__=='__main__':run()
