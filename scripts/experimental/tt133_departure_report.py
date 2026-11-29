"""Release-blocked departure calibration and paired future check for TT133."""

from argparse import ArgumentParser

import numpy as np

from . import tt82_partner_model as physician
from . import tt133_departure_calibration as trial
from .tt4_transfer_trial import _hash, _read, _write

ROOT = trial.ROOT
REPORT = ROOT / 'forecast-report.json'
CHECKPOINT = ROOT / 'calibration.npz'
METRICS = trial.NAMES
TOL = trial.MATERIAL
FEATURES = ('flight-only', 'contact-kinematics')
PENALTIES = (1., 4., 16., 64., 256.)


def as_num(x):
    return np.asarray(x, dtype=float)


def pair_matrix(row, key='raw'):
    options = row[key]
    if options is None:
        return np.full((2,5),np.nan)
    return as_num([p['departure'] for p in options])


def candidate_feature(p, sensed, model):
    y = as_num(p['departure'])
    if model == 'flight-only':
        return y
    t = as_num(p['near_face']); w = as_num(p['near_joint_rate']); f = as_num(sensed)
    n = t[7:10] * (-1 if t[8] < 0. else 1)
    gap = t[1:4] - t[4:7]; normal_gap = gap@n
    contact = np.r_[t[0],t[1:4],n,normal_gap,np.linalg.norm(gap-normal_gap*n),
                    t[15:18]@n, f[3:6], w]
    radius = p['virtual_contact_radius_m']
    return np.r_[y,contact,np.nan if radius is None else radius]


def jointly_known(row):
    return np.isfinite(pair_matrix(row)).all() and row['sensed']['flight'] is not None


def calibrator(rows, model, penalty):
    rows = [r for r in rows if jointly_known(r)]
    x = np.stack([[candidate_feature(p,r['sensed']['flight'],model) for p in r['raw']] for r in rows])
    y = as_num([r['actual'] for r in rows])
    z = y - x[:,:,:5]
    x = np.where(np.isfinite(x),x,0.)
    mu = x.mean((0,1)); std = x.std((0,1)); std = np.maximum(std,.012)
    x = np.clip((x-mu)/std,-4.5,4.5)
    bias = z.mean((0,1))
    # Equal weight to the directional contrast and both absolute endpoints
    # after accounting for the variance of differencing two arms.
    pairs = (x[:,1]-x[:,0])/np.sqrt(2)
    targets = (z[:,1]-z[:,0])/np.sqrt(2)
    inp = np.concatenate([x.reshape(-1,x.shape[-1]),pairs],axis=0)
    tar = np.concatenate([(z-bias).reshape(-1,z.shape[-1]),targets],axis=0)
    weight = np.linalg.solve(inp.T@inp + penalty*np.eye(inp.shape[1]),inp.T@tar)
    return mu,std,bias,weight


def predict(row, model, params, key='raw'):
    if row[key] is None:
        return np.full((2,5),np.nan)
    return predict_options(row[key],row['sensed']['flight'],model,params)


def predict_options(options, sensed, model, params):
    if sensed is None:
        return np.full((2,5),np.nan)
    mu,std,bias,w = params
    x = np.stack([candidate_feature(p,sensed,model) for p in options]); raw = x[:,:5].copy()
    x = np.where(np.isfinite(x),x,0.)
    return raw + bias + np.clip((x-mu)/std,-4.5,4.5)@w


def mean_where_valid(x):
    x = np.asarray(x, dtype=float)
    den = np.isfinite(x).sum(0)
    return np.divide(np.nansum(x,axis=0),den,out=np.full(den.shape,np.nan),where=den>0)


def select(rows):
    accepted = [r for r in rows if jointly_known(r)]
    if len(accepted) < 6:
        raise ValueError('Not enough paired optical outcomes to calibrate')
    actual = as_num([r['actual'] for r in accepted]); delta = actual[:,1]-actual[:,0]
    tab = []
    for model in FEATURES:
        for penalty in PENALTIES:
            forecasts = np.stack([predict(held,model,calibrator(accepted[:i]+accepted[i+1:],model,penalty))
                                  for i,held in enumerate(accepted)])
            change = forecasts[:,1]-forecasts[:,0]
            abs_score = np.mean(np.abs(actual-forecasts)/TOL)
            diff_score = np.mean(np.abs(delta-change)/TOL)
            tab.append(dict(model=model,penalty=penalty,absolute=float(abs_score), contrast=float(diff_score),
                            aggregate=float(.65*diff_score+.35*abs_score)))
    winner = min(tab,key=lambda s:s['aggregate'])
    probe=np.stack([pair_matrix(r) for r in accepted])
    aa=float(np.mean(np.abs(actual-probe)/TOL)); dd=float(np.mean(np.abs(delta-(probe[:,1]-probe[:,0]))/TOL))
    tab.append(dict(model='no fit',penalty=None,absolute=aa,contrast=dd,aggregate=.65*dd+.35*aa))
    return winner,tab,calibrator(accepted,winner['model'],winner['penalty'])


def stats(y, q, *, paired):
    p = (q[:,1]-q[:,0]) if paired else q.reshape(-1,q.shape[-1])
    a = (y[:,1]-y[:,0]) if paired else y.reshape(-1,y.shape[-1])
    err = np.abs(a-p)
    med = [None if not np.isfinite(e).any() else float(np.nanmedian(e)) for e in err.T]
    counts = np.isfinite(p).sum(0).tolist()
    out = dict(observable=counts,median_absolute_error=med,mean_absolute_error=trial.finite_list(mean_where_valid(err)))
    if paired:
        big = np.abs(a)>=TOL
        b = big & np.isfinite(p)
        s = (np.sign(a)==np.sign(p))
        qbig = np.abs(p)>=TOL
        out.update(actual_material=big.sum(0).tolist(),material_comparable=b.sum(0).tolist(),
                   correct_sign_on_material=(s&b).sum(0).tolist(), eligible_claim=(qbig&np.isfinite(p)).sum(0).tolist(),
                   correct_material_claim=(s&b&qbig).sum(0).tolist(),
                   any_sign=(s&np.isfinite(p)).sum(0).tolist())
    return out


def CI(x, *, key):
    x = as_num(x)
    if not len(x):
        return dict(n=0,mean=None,interval95=[None,None])
    rng=np.random.default_rng(key)
    means = x[rng.integers(len(x),size=(16000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),interval95=np.quantile(means,[.025,.975]).tolist())


def compare_error(y, raw, learned):
    gain = np.abs((y[:,1]-y[:,0])-(raw[:,1]-raw[:,0])) - np.abs((y[:,1]-y[:,0])-(learned[:,1]-learned[:,0]))
    complete = np.isfinite(gain).all(axis=1)
    return dict(by_coordinate=[CI(v[np.isfinite(v)],key=13301+i) for i,v in enumerate(gain.T)],
                normalized_joint=CI((gain[complete]/TOL).mean(1),key=13311))


def partner_label(s):
    return np.array([np.mean([f[0] for f in o['forecasts'] if f is not None]) for o in s['branches']])


def partner_fit(train):
    # Match the already-achieved TT82 partner readout, not a sequence of
    # later score labels. The untouched TT55 held rows do not train either fit.
    truth = {p['id']:p for p in _read(physician.ROOT/'forecast-train.json')['rows']}
    x = as_num([r['actual'] for r in train]); y = as_num([partner_label(truth[r['id']]) for r in train]);
    mu=np.median(x,axis=(0,1)); std=np.maximum(x.std((0,1)), TOL); mean=y.mean()
    z=np.clip((x-mu)/std,-5,5); both=z.reshape(-1,5)
    z=np.vstack([both,(z[:,1]-z[:,0])/np.sqrt(2)])
    y=np.r_[(y-mean).flatten(),(y[:,1]-y[:,0])/np.sqrt(2)]
    w=np.linalg.solve(z.T@z + 12.*np.eye(5),z.T@y)
    return mu,std,mean,w


def partner_predict(params,out):
    mu,std,mean,w = params
    return np.clip((out-mu)/std,-5,5)@w + mean


def choice_delta(value, gap):
    return np.where(np.abs(value[:,1]-value[:,0])>=gap,np.sign(value[:,1]-value[:,0]),0)


def future(rows, versions, params, calibrated):
    ids=[r['id'] for r in rows]
    physical = {r['id']:r for r in _read(trial.paired.OUT['held'])['rows']}
    oracle = {r['id']:r for r in _read(physician.ROOT/'forecast-held.json')['rows']}
    p=[]
    h=[]
    ordinary=[]
    for k in ids:
        arms=physical[k]['branches']
        if (len(arms[0]) != 6 or [r['goal'] for r in arms[0]] != [r['goal'] for r in arms[1]]
                or not all(r['prior_landing_verified'] for rr in arms for r in rr)):
            raise ValueError('Physical branches lost a paid current stroke or a common assigned goal')
        p.append([[int(v['landed']) for v in rr] for rr in arms]); h.append(partner_label(oracle[k]))
        ordinary.append([[int(v['answered'] and v['geometry'] is not None and v['geometry'][0]>=1.047)
                          for v in rr] for rr in arms])
    p=as_num(p); h=as_num(h)
    delta=p[:,1].mean(1)-p[:,0].mean(1)
    dh=h[:,1]-h[:,0]
    # Baseline called at the same shared decision and on the same future tapes.
    cost=-as_num([[p['planned_cost'] for p in r['raw']] if r['raw'] else [None,None] for r in rows])
    ordinary=as_num(ordinary); d_ordinary=ordinary[:,1].mean(1)-ordinary[:,0].mean(1)
    decisive=(delta!=0)
    out={}
    allvalue={k:partner_predict(params,u) for k,u in versions.items()}
    allvalue.update(TT82_actual_departure_ceiling=h,stock_tactical_cost=cost)
    baseline=choice_delta(cost,1.e-6)
    for k,pred in allvalue.items():
        q=choice_delta(pred,.015 if k!='stock_tactical_cost' else 1.e-6)
        n=(q!=0)
        switches=n & (q!=baseline)
        fallback=np.where(switches,q-baseline,0.)
        out[k]=dict(switchable=int(n.sum()),detects_TT82_height_sign=int((n&(q==np.sign(dh))).sum()),
                    switches_on_decisive=int((n&decisive).sum()), correct_decisive=int(((q*delta)>0).sum()),
                    next_over_coin=CI(.5*q*delta,key=13342),
                    next_over_tactical=CI(.5*(q-baseline)*delta,key=13343),
                    ordinary_over_coin=CI(.5*q*d_ordinary,key=13344),
                    changed_choices_over_tactical=np.asarray(ids)[switches].tolist(),
                    next_over_tactical_if_abstain_keeps_it=CI(.5*fallback*delta,key=13347),
                    predicted_height_m=None if k=='stock_tactical_cost' else [trial.finite_list(r) for r in pred],
                    choices=q.tolist())
    # Don’t turn uncertain contrast into a change. Only a pair retaining both
    # branches' native legality and the incumbent cost guard can be switched.
    # The action must move the direction consistently across RGB hypotheses.
    model,predictor=calibrated
    variants={
        'uncalibrated': [[pair_matrix({'raw':q}) for q in [r['raw'],*r['jitters']]] for r in rows],
        'calibrated': [[predict_options(q,r['sensed']['flight'],model,predictor) if q is not None else np.full((2,5),np.nan)
                         for q in [r['raw'],*r['jitters']]] for r in rows],
    }
    safe=as_num([bool(r['raw']) and all(q is not None and all(a['legal'] for a in q) for q in [r['raw'],*r['jitters']]) for r in rows]).astype(bool)
    out['guarded_contest']={}
    for key,hypotheses in variants.items():
        preds=partner_predict(params,as_num(hypotheses)); diff=preds[:,:,1]-preds[:,:,0]
        nominal=choice_delta(preds[:,0],.015)
        consistent=np.all(nominal[:,None]*diff>=.005,axis=1)
        improve=safe & consistent & (nominal!=baseline) & (np.abs(cost[:,1]-cost[:,0])<=.88)
        change=np.where(improve,nominal-baseline,0)
        out['guarded_contest'][key]=dict(switch_ids=np.asarray(ids)[improve].tolist(),
                                          actual_next_over_tactical=CI(.5*change*delta,key=13345),
                                          actual_ordinary_over_tactical=CI(.5*change*d_ordinary,key=13346))
    out.update(case_ids=ids,actual_six_draws=p.tolist(),TT82_height_contrast_m=dh.tolist(),
               hindsight_best_fixed_action_over_coin=CI(.5*np.abs(delta),key=13348),
               material_gap_m=.015,meaning='Recorded alternatives were both known to pay, unlike live generated candidates. Abstention uses a coin midpoint for estimation and is not an actor. TT82 and exact-state baselines have no deployable access to their private snapshots.')
    return out


def report(require_held=True):
    train_path=ROOT/'train-forecasts.json.gz'; held_path=ROOT/'held-forecasts.json.gz'
    train=_read(train_path); held=_read(held_path) if held_path.exists() and require_held else None
    if not train['complete'] or require_held and (held is None or not held['complete']):
        raise ValueError('Do not judge a partial frozen docket')
    winner,dev,params=select(train['rows'])
    if not require_held:
        _write(ROOT/'development-fit.json',dict(selection=winner,candidates=dev,
            train=_hash(train_path),schema='phase-frozen-optical-residual-1'))
        np.savez_compressed(CHECKPOINT,model=winner['model'],penalty=winner['penalty'],
                            center=params[0],scale=params[1],bias=params[2],weight=params[3])
        print('development selected',winner,flush=True)
        return
    prior=_read(ROOT/'development-fit.json')
    if prior['train']!=_hash(train_path) or prior['selection']!=winner:
        raise ValueError('Blind evaluation requires the frozen training fit')
    rows=held['rows']; y=as_num([r['actual'] for r in rows]); raw=as_num([pair_matrix(r) for r in rows]);
    exact=as_num([pair_matrix(r,'exact_ceiling') for r in rows])
    corrected=as_num([predict(r,winner['model'],params) for r in rows])
    jitter=as_num([mean_where_valid([pair_matrix(r)]+[pair_matrix({'raw':p}) for p in r['jitters']]) for r in rows])
    forecasts=dict(raw=raw,optical_ensemble=jitter,learned=corrected,exact_state=exact)
    pp=partner_fit(train['rows'])
    scope=dict(count=len(rows),raw_both_separate=sum(all(p['separated'] for p in r['raw'] or []) and r['raw'] is not None for r in rows),
               raw_both_legal=sum(all(p['legal'] for p in r['raw'] or []) and r['raw'] is not None for r in rows),
               all_hypotheses_both_legal=sum(r['raw'] is not None and all(p['legal'] for legs in [r['raw'],*r['jitters']] for p in legs) for r in rows),
               median_raw_ball_xyz_error_mm=np.median([np.linalg.norm(r['evaluator_optical_error']['dp_mm']) for r in rows if r['evaluator_optical_error'] is not None]).item(),
               median_raw_spin_error_rad_s=np.median([np.linalg.norm(r['evaluator_optical_error']['dw_rad_s']) for r in rows if r['evaluator_optical_error'] is not None]).item(),
               maximum_nominal_rate_error_when_valid=max(p['rate_error'] for r in rows for p in r['raw'] or [] if p['legal']))
    s=dict(schema='tt133-physical-departure-1',train=_hash(train_path),held_sha256=_hash(held_path),
           fit=_hash(CHECKPOINT),development=winner,physical_coverage=scope,
           absolute={k:stats(y,p,paired=False) for k,p in forecasts.items()},
           contrast={k:stats(y,p,paired=True) for k,p in forecasts.items()},
           learned_error_reduction=compare_error(y,raw,corrected),
           future_source_sha256={str(p):_hash(p) for p in [trial.paired.OUT['held'],physician.ROOT/'forecast-train.json',physician.ROOT/'forecast-held.json']},
           paired_future=future(rows,dict(**forecasts,achieved_state_readout=y),pp,(winner['model'],params)))
    _write(REPORT,s)
    print('coverage',scope,'contrast',s['contrast'],'error reduction',s['learned_error_reduction'],flush=True)
    for k,g in s['paired_future'].items():
        if isinstance(g,dict) and 'switchable' in g:
            print(k,{za:g[za] for za in ('switchable','correct_decisive','next_over_tactical')},flush=True)
    print('guarded',s['paired_future']['guarded_contest'],flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('fit','held'))
    report(require_held=p.parse_args().phase=='held')
