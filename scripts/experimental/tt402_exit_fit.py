"""Fit local signed action effects on actual optical departure and official reward."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import tt402_exit_learning as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

FITTED=t.ROOT/'fit.json'
WIDTH=1.35


def stereo_departure(stereo,start,last):
    """Fit slope from measured public stereo positions, not privileged separation records."""
    if start is None:return None
    # Look for an outward segment in the short camera history after the locally
    # observed closing packet. Opaque bat/occlusion with no segment is unresolved.
    data=[(2*j,np.asarray(p)) for j,p in enumerate(stereo)
          if p is not None and start+2<=2*j<=last+23]
    options=[]
    for j in range(len(data)-2):
        if data[j][0]>last+13:break
        if data[j][1][1]>-.78:break
        for k in (3,4,5,6):
            if j+k>len(data):continue
            sample=data[j:j+k];ticks=np.array([q[0] for q in sample]);p=np.array([q[1] for q in sample]);s=(ticks-ticks[0])*t.DT
            if np.max(np.diff(ticks))>4 or s[-1]>.20:continue
            if np.any(np.diff(p[:,1]) < -.013) or p[-1,1]-p[0,1] < .043:continue
            y=p+.5*s[:,None]**2*np.array([0.,0.,9.81])
            design=np.c_[np.ones(len(s)),s]; v=np.linalg.lstsq(design,y,rcond=None)[0]
            rmse=float(np.sqrt(np.mean((design@v-y)**2)))
            if not (.60<v[1,1]<10. and np.linalg.norm(v[1])<12. and rmse<.018):continue
            options.append((ticks[0]+.30*rmse/.018-.08*k,v[1],ticks,rmse))
        if options:break
    if not options:return None
    _,v,ticks,e=min(options,key=lambda x:x[0])
    return dict(velocity=v.tolist(),fit_clocks=ticks.tolist(),camera_rmse_m=e)


def lessons(row,role,i):
    data=row['tt402']; control=data['ticks'];sensor=row['tt386']['sensor']
    assert len(sensor)==len(control)==len(row['actions'])
    official=[(e['side'],e['time']) for e in row['events'] if e['kind']=='legal_return']
    arrivals=[b for a,b in official if a==-1];reward=[b for a,b in official if a==1]
    out=[]
    for k,time in enumerate(arrivals):
        end=arrivals[k+1] if k+1<len(arrivals) else len(control)*t.DT
        begin=int(np.ceil(time/t.DT));finish=min(int(np.ceil(end/t.DT)),len(control))
        pos=[j for j in range(begin,finish) if control[j][0]>0.]
        context=None;exit=None;effect=0.;u=None
        if pos:
            onset=pos[0];early=[j for j in pos if j<=onset+10]
            context=control[onset][1];u=control[onset][2]
            exit=stereo_departure(data['raw_stereo'],onset,early[-1])
            wire=np.array([row['actions'][j] for j in early])-np.array([control[j][3] for j in early])
            effect=float(np.sqrt(np.mean(wire[:,:5]**2)))
        out.append(dict(role=role,id=i,sequence=k,seen_causal_cue=bool(pos),context=context,
                        origin=None if not pos else pos[0],public_arrival_time=time,issued_gain=u,
                        actual_command_change_rms=effect,departure=exit,reward=any(time<sc<end for sc in reward)))
    return out


def sample_context(x,q):
    return np.exp(-.5*np.mean(((x-q)/t.CONTEXT)**2,axis=1)/WIDTH**2)


def weighted(x,y,w,lam,shape=2):
    return np.linalg.solve(x.T@(w[:,None]*x)+lam*np.eye(shape),x.T@(w[:,None]*y))


def correction(model,context):
    """One tabulated local inverse readout, with smooth conservative support weighting."""
    xp,act,dv,sx,sv=(model[k] for k in ('px','actions','velocity_delta','sx','sv'))
    x0,v0,rr=(model[k] for k in ('bx','bv','reward_delta'))
    wp=sample_context(xp,context); ws=sample_context(sx,context);w0=sample_context(x0,context)
    actual=model['visible'].astype(bool)
    if wp.max()<.08 or ws.max()<.08 or w0.max()<.08:return np.zeros(2)
    jac=weighted(act[actual],dv[actual]/t.OUTPUT,wp[actual],.32)
    direction=weighted(act,rr[:,None],wp,.40).ravel()
    want=(ws@sv/ws.sum()-w0@v0/w0.sum())/t.OUTPUT
    alpha=np.linalg.solve(jac@jac.T+.40*np.eye(2),jac@want+.32*direction)
    trust=float(t.smooth((wp.max()-.13)/.33)*t.smooth((ws.max()-.13)/.33)*t.smooth((w0.max()-.13)/.33))
    return trust*np.clip(alpha,-.78,.78)


def fit():
    p=t.seal();files={k:t.ROOT/f'practice-{k}.json.gz' for k in t.STAGES['practice']}
    train={k:t.LAW.h.finished(a,len(p['decks']['practice']['assessment'])) for k,a in files.items()}
    cards=p['decks']['practice']['assessment']
    if any(d['cards']!=cards for d in train.values()):raise ValueError('Pairing lost original physical assignments')
    fitted_evidence={};obs=defaultdict(list);all_lessons=[];contrast=[];diagnostics=[];tallies=defaultdict(Counter)
    for j,c in enumerate(cards):
        row={k:a['rows'][j] for k,a in train.items()};anchor=c['id']
        for role,r in row.items():
            a=lessons(r,role,anchor);obs[role,anchor]=a;all_lessons.extend(a)
            tally=tallies[role];tally['actual_offers']+=len(a);tally['native_score']+=r['score']['learner']
            tally['public_optical_cues']+=sum(s['seen_causal_cue'] for s in a)
            tally['visible_departures']+=sum(s['departure'] is not None for s in a)
            tally['visible_paid_departures']+=sum(bool(s['departure'] and s['reward']) for s in a)
            tally['visible_unpaid_departures']+=sum(bool(s['departure'] and not s['reward']) for s in a)
        if not all(obs[m,anchor] for m in ('zero','minus','plus')):
            diagnostics.append(dict(id=anchor,eligible=False,reason='No actual shared opening far legal score'))
            continue
        a,b,z=[obs[m,anchor][0] for m in ('plus','minus','zero')]
        entered=all(s['seen_causal_cue'] for s in (a,b,z))
        if not entered:
            diagnostics.append(dict(id=anchor,eligible=False,reason='Panel lacked a shared late public cue'))
            continue
        k=a['origin']
        sd=[row[m]['tt386']['sensor'][k][:4] for m in ('plus','minus','zero')]
        # Public equality is an admissibility condition. Native IDs/positions witness
        # it only after the learning sample is formed, never become features.
        agrees=a['origin']==b['origin']==z['origin'] and sd[0]==sd[1]==sd[2] and a['context']==b['context']==z['context']
        issued=a['actual_command_change_rms']>.018 and b['actual_command_change_rms']>.018
        if not (agrees and issued):
            diagnostics.append(dict(id=anchor,eligible=False,reason='Different shared pre-cue state or insufficient issued perturbation',
                                    raw_changes=[a['actual_command_change_rms'],b['actual_command_change_rms']]))
            continue
        qa,qb=a['departure'],b['departure'];pv=None
        if qa and qb:pv=(np.asarray(qa['velocity'])-qb['velocity']).tolist()
        powers=np.array(a['issued_gain'])-b['issued_gain'];delta=float(a['reward'])-float(b['reward'])
        contrast.append(dict(id=anchor,x=a['context'],a=powers.tolist(),dv=pv,dr=delta,
                             same_public_opportunity=True,zero=z['departure'] is not None))
        native=[r['placements']['delivered'][0] for r in row.values()]
        native_hashes=[t.LAW.h.arrival(r['events'],n) for r,n in zip(row.values(),native,strict=True)]
        strict=len(set(native_hashes))==1
        if not strict:
            raise ValueError('A purported match did not have the same actual struck ball')
        diagnostics.append(dict(id=anchor,eligible=True,exact_actual_incoming=native_hashes[0],
                           exact_first_changed_clock=k,full_scores={m:r['score']['learner'] for m,r in row.items()},
                           opening_paid=[a['reward'],b['reward'],z['reward']],
                           both_optical_departures=bool(qa and qb),history=[a,b,z],
                           actual_native_outcome={m:dict(touched=r['placements']['delivered'][0]['near_contact'] is not None,
                                                         paid=r['placements']['delivered'][0]['near_landed'])
                                                  for m,r in row.items()}))
    visual=[a for a in all_lessons if a['departure'] is not None]
    paid=[a for a in visual if a['reward']];baseline=[a for a in visual if a['role']=='zero']
    visible=[b for b in contrast if b['dv'] is not None]
    # Prespecified feasibility gate only. A meaningful game needs unobserved held receipts.
    advance=len(contrast)>=6 and len(visible)>=4 and any(r['dr'] for r in contrast)
    out=dict(protocol_sha256=_hash(t.PLAN),fitter_sha256=_hash(Path(__file__)),advance=advance,
             counts=dict(paired_exact=len(contrast),exact_both_departures=len(visible),
                         exact_differential_reward=sum(r['dr']!=0. for r in contrast),
                         represented_paid_contexts=len(paid),zero_departure_contexts=len(baseline)),
             role_totals={k:dict(v) for k,v in tallies.items()},exact_practice=diagnostics,
             pure_optical_and_actual_public_reward=all_lessons,
             contrasting_action_effects=contrast,source={str(a):_hash(a) for a in files.values()})
    if advance:
        model=dict(px=np.array([r['x'] for r in contrast]),actions=np.array([r['a'] for r in contrast]),
                   velocity_delta=np.array([r['dv'] if r['dv'] is not None else [0.,0.,0.] for r in contrast]),
                   visible=np.array([r['dv'] is not None for r in contrast]),reward_delta=np.array([r['dr'] for r in contrast]),
                   sx=np.array([a['context'] for a in paid]),sv=np.array([a['departure']['velocity'] for a in paid]),
                   bx=np.array([a['context'] for a in baseline]),bv=np.array([a['departure']['velocity'] for a in baseline]))
        if len(paid)<4 or len(baseline)<2:raise ValueError('Native reward changed but no optical paid/blank support')
        np.savez_compressed(t.MODEL,**model)
        out['model_sha256']=_hash(t.MODEL)
        out['training_context_readouts']=[correction(model,x).tolist() for x in model['px']]
    _write(FITTED,out)
    print('TT402 fit',out['counts'],'advance',advance,'roles',out['role_totals'],flush=True)
    return out


if __name__=='__main__':fit()
