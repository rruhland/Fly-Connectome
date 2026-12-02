"""Offline causal short-window imitation at real wider MPC decision clocks."""
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt293_search_amortization')
FULL = (Path('artifacts/tt278_fresh_cell_transfer/after.json.gz'),
        Path('artifacts/tt287_ordinary_cell_learning/after.json.gz'))
LOW = tuple(Path(f'artifacts/tt280_short_low/{role}-low.json.gz') for role in ('before','after'))
JOINTS = Path('artifacts/tt283_stock_pose_authority/summary.json')
H = 4
DT = 1/60
DISTINCT_DONORS = 5
DISTANCE_LIMIT = .50
SPREAD_LIMIT = .20


def features(note, previous_note, controls, ref, tick, public=None, past=None):
    """Use only information at tick or earlier, before the chosen command."""
    p = np.array(note['p']); v = np.zeros(3)
    fresh = previous_note is not None and 0 < tick-previous_note['tick'] <= 12
    if fresh:
        v = (p - previous_note['p']) / ((tick-previous_note['tick'])*DT)
    last = controls[tick-1,:5]
    recent = controls[max(0,tick-4):tick,:5]
    f = np.r_[p/[.20,.32,.13],np.clip(v/[.8,3.,1.5],-3,3),float(fresh),
              ref[tick]/[.32,.25,.30,.37,.34], last/.55,(last-recent.mean(axis=0))/.35]
    if public is not None:
        optical = np.array(public['optical'])
        enc = np.array(public['q'][:5]); vel = np.array(public['dq'][:5]); lag = ref[tick]-enc
        prior = past.get(tick-2)
        prior_valid = prior is not None and prior['optical'] is not None
        prev = np.array(prior['optical']) if prior_valid else optical
        f = np.r_[f,optical[3:]/[.8,3.,1.5],(optical[3:]-prev[3:])/[.4,.5,.7],
                  enc/[.32,.25,.30,.37,.34],vel/[2.,2.,2.,2.,2.],lag/.18,float(prior_valid)]
    return f


def references(ready, actions, model):
    lo,hi=(np.array(model[k]) for k in ('joint_low_rad','joint_high_rad'))
    ref=[np.array(ready[:5])]
    # Archived issued actions are already clipped to +/-.8. The full-scale
    # command step is the installed rate divided by that factor and clock.
    delta=np.array(model['rate_rad_s'])*DT/.8
    for action in actions:
        ref.append(np.clip(ref[-1]+delta*action[:5],lo,hi))
    return np.array(ref)


def corpus(paths, *, observed):
    model=_read(JOINTS)['compiled_stock']
    out=[]; raw_counts=Counter(); sources={}
    for origin in paths:
        data=_read(origin); actual=Path(data['source']) if observed else origin
        play=_read(actual) if observed else data
        sources.update((str(p),_hash(p)) for p in (origin,actual,JOINTS))
        lookup={r['shot']['id']:r for r in play['rows']}
        whole=data['rows']
        for item in whole:
            identity=(item['card'] if observed else item['shot'])['id']
            row=lookup[identity]; actions=np.array(row['actions']); ref=references(play['ready'],actions,model)
            approved={p['leg']:p for p in item['arrivals']} if observed else None
            offers=row['placements']['delivered']; search=row['searches']; lastsearch={s['tick']:None if j==0 else search[j-1]
                        for j,s in enumerate(search)}
            for j,offer in enumerate(offers):
                leg=offer['leg']
                if observed and leg not in approved:
                    continue
                raw_counts['legal_arrivals']+=1
                paid=bool(offer['near_landed']); raw_counts['paid_legal_arrivals']+=paid
                pub={p['tick']:p for p in approved[leg]['public']} if observed else {}
                # The physical referee and touch timestamp only mark evaluator
                # denominators and right-censor a future-action label.
                start=offer['far_contact']['time']; touch=offer['near_contact']
                stop=touch['time'] if touch is not None else (offers[j+1]['far_contact']['time']
                     if j+1<len(offers) else min(len(actions)*DT,row['events'][-1]['time']))
                for s in search:
                    t=s['tick']
                    if not start<=t*DT<stop-1e-8:
                        continue
                    raw_counts['search_valid_arrival']+=1
                    if (t+H-1)*DT>=stop-1e-8 or t+H>len(actions):
                        raw_counts['right_censored_before_4']+=1
                        continue
                    p=pub.get(t)
                    if observed and (p is None or p['optical'] is None):
                        raw_counts['missing_coherent_public_packet']+=1
                        continue
                    if observed:
                        # Reject a schema or reference clock mismatch rather than
                        # reconstructing a subtly different held state.
                        if not np.allclose(ref[t],p['reference'][:5],rtol=0,atol=1e-12):
                            raise ValueError('Archived issued-reference arithmetic differs')
                    prev=lastsearch[t]
                    remain=prev.get('contact_delay_s',-1)-(t-prev['tick'])*DT if prev else -1
                    eligible=(prev is not None and t-prev['tick']==5 and prev['bounced']==s['bounced']
                              and bool(prev.get('chosen')) and prev.get('robust')==2 and .080<=remain<=.250)
                    out.append(dict(release=identity,source=str(origin),leg=leg,tick=t,paid=paid,
                                    bounced=s['bounced'],raw_clock_gate=eligible,
                                    x=features(s,prev,actions,ref,t,p, pub),target=actions[t:t+H,:5],last=actions[t-1,:5]))
    return out,dict(raw_counts),sources


def errors(y,p):
    d=p-y
    return np.sqrt(np.mean(d[:,0,:]**2,axis=1)),np.sqrt(np.mean(d.mean(axis=1)**2,axis=1))


def fit(rows, *, mode, paid_donors=False):
    if not rows:
        raise ValueError('No actual observed windows')
    x=np.stack([r['x'] for r in rows]); y=np.stack([r['target'] for r in rows]);
    release=np.array([r['release'] for r in rows]); group=np.array([r['bounced'] for r in rows]);
    paid=np.array([r['paid'] for r in rows]); existing=np.array([r['raw_clock_gate'] for r in rows]);
    prev=np.broadcast_to(np.stack([r['last'] for r in rows])[:,None,:],y.shape).copy(); target=y-prev
    pred={key:prev.copy() for key in ('hold_rate','held_reference','release_balanced_ridge','distinct_local','gated_local')}
    pred['held_reference'][:]=0
    certainty=np.zeros(len(rows),bool); neighbor_log=[]; measured=[]
    for held in sorted(set(release)):
        other=release!=held
        allowable=other & paid if paid_donors else other
        for phase in (False,True):
            train=np.flatnonzero(allowable&(group==phase)); test=np.flatnonzero(~other&(group==phase))
            if not len(train) or not len(test):
                continue
            by_release=Counter(release[train]); w=np.array([1/by_release[release[j]] for j in train]); w/=w.sum()
            center=np.sum(w[:,None]*x[train],axis=0)
            xt=np.c_[np.ones(len(train)),x[train]-center]
            coef=np.linalg.solve((xt.T*w)@xt + .15*np.eye(xt.shape[1]),(xt.T*w)@target[train].reshape(-1,H*5))
            pred['release_balanced_ridge'][test]+= (np.c_[np.ones(len(test)),x[test]-center]@coef).reshape(-1,H,5)
            for i in test:
                started=perf_counter()
                distance=np.sqrt(np.mean((x[train]-x[i])**2,axis=1)); order=np.argsort(distance,kind='stable')
                picks=[]; histories=set()
                for q in order:
                    if release[train[q]] in histories:
                        continue
                    picks.append(q);histories.add(release[train[q]])
                    if len(histories)==DISTINCT_DONORS:
                        break
                d=distance[picks]; paths=target[train[picks]]
                ww=np.exp(-.5*(d/max(.15,d[0]))**2); ww/=ww.sum()
                local=np.einsum('i,ijk->jk',ww,paths)
                pred['distinct_local'][i]+=local
                disagreement=np.sqrt(np.sum(ww*np.mean((paths-local)**2,axis=(1,2))))
                accepted=len(histories)==DISTINCT_DONORS and d[-1]<=DISTANCE_LIMIT and disagreement<=SPREAD_LIMIT
                certainty[i]=accepted
                if accepted:
                    pred['gated_local'][i]+=local
                measured.append(perf_counter()-started)
                neighbor_log.append(dict(index=int(i),closest=float(d[0]),farthest=float(d[-1]),
                                         disagreement=float(disagreement),donors=len(histories),accepted=bool(accepted)))
    if not measured:
        raise ValueError('No release-disjoint comparisons')
    e={name:errors(y,np.clip(value,-.8,.8)) for name,value in pred.items()}

    def aggregate(gate):
        ids=sorted(set(map(int,release[gate]))); arrivals={(rows[i]['release'],rows[i]['source'],rows[i]['leg']) for i in np.flatnonzero(gate)}
        out=dict(n=int(gate.sum()),releases=len(ids),arrivals=len(arrivals), methods={})
        if not ids:
            return out
        for key,(tick,terminal) in e.items():
            # The release—not one heavily repeated or lengthy point—is the unit
            # for average errors. Report means over each release's windows.
            by={r:[float(tick[gate&(release==r)].mean()),float(terminal[gate&(release==r)].mean())] for r in ids}
            out['methods'][key]=dict(per_release_mean_first_and_mean4_rmse=np.mean(list(by.values()),axis=0).tolist(),
                                     by_release=by, first_and_mean4_within_point1=int(np.sum((tick[gate]<=.1)&(terminal[gate]<=.1))),
                                     beat_hold_on_releases=int(sum(by[r][1]<e['hold_rate'][1][gate&(release==r)].mean() for r in ids)))
        return out
    threshold=.15
    by=dict(paid=aggregate(paid),missed=aggregate(~paid),
            narrower_active_lease_paid=aggregate(paid&existing),confidence_paid=aggregate(paid&certainty),
            confidence_missed=aggregate(~paid&certainty),confidence_and_clock_paid=aggregate(paid&certainty&existing))
    b=by['paid']['methods']
    h=min(b[m]['per_release_mean_first_and_mean4_rmse'][1] for m in ('hold_rate','held_reference'))
    val=b['gated_local']['per_release_mean_first_and_mean4_rmse'][1]
    advance= bool(val<(1-threshold)*h and by['confidence_paid']['releases']>=6 and
                  b['gated_local']['beat_hold_on_releases']>=.6*by['paid']['releases'])
    # Ticks already past the five-tick stop are expired, not a free stock
    # continuation. The 'clock' count is opportunity under an explicit extension.
    return dict(mode=mode,training='paid_donors' if paid_donors else 'all_donors',total_windows=len(rows),delta_gate=threshold,
                per_query_nearest_readout_wall_ms_p50_p95_max=(1000*np.quantile(measured,[.5,.95,1])).tolist(),
                per_query_wall_is_only_offline_readout=True,advanced_to_live=advance,
                metrics=by, confidence_diagnostics=neighbor_log)


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    sets=[]
    for observed,paths,label in ((False,FULL,'wide_search_packets'),(True,LOW,'actual_rgb_encoder_short_low_search_packets')):
        rows,n,s=corpus(paths,observed=observed)
        for paid in (False,True):
            result=fit(rows,mode=label,paid_donors=paid)
            sets.append(dict(raw_counts=n,inputs=s,**result))
            print(label,result['training'],{k:(v['n'],v['releases'],{m:round(d['per_release_mean_first_and_mean4_rmse'][1],4)
                     for m,d in v['methods'].items()}) for k,v in result['metrics'].items()},flush=True)
    _write(ROOT/'results.json',dict(experiment='Offline only, no actions issued', windows=H,
        distinct_donors=DISTINCT_DONORS, distance_gate=DISTANCE_LIMIT, disagreement_gate=SPREAD_LIMIT, results=sets))


if __name__=='__main__':
    main()
