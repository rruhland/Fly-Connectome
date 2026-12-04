"""Can a public contact-response model identify an earned action direction?"""
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.special import expit

from . import tt495_contact_corpus as corpus
from .tt4_transfer_trial import _hash, _read, _write


RULE = corpus.ROOT / 'identification-protocol.json'
RESULT = corpus.ROOT / 'identification.json'
AXES = ('lateral', 'forward', 'upward')
MATERIAL = np.array([.30, .40, .40])
SOURCES = ('p1', 'early', 'observed')


def seal():
    plan = dict(schema='tt495-released-grouped-identification', source_sha256=_hash(Path(__file__)),
                parent_sha256=_hash(corpus.PLAN), public_sha256=_hash(corpus.OUT),
                population='All raw ordinary controls and actual signed alternatives. Never fit or choose on TT493 held/reserve.',
                fitting='Leave complete measured release out, all points, phases and signed branches. Use optical pose proxy, not native impact. '
                        'Factual absolute and matched same-receipt departure differences fitted jointly. Generic post-state ridge sees same data.',
                first_gate='Primary TT493 observed-stage actual correction minus unchanged control. For forward and upward m/s separately require '
                           'at least 8 material observed contrasts in at least 4 different releases, >=2/3 correct signs, better than the '
                           'training majority by option, and absolute RMS <= .90 times predicting zero change. Lateral and opposing signed arms '
                           'are descriptive; report visibility exclusions and actual rewards. Opposing actions are not independent receipts.',
                second_gate='Across eligible primary releases, winner including zero action must actually add >=2 new legally answered receipts '
                            'and never turn a previously legal receipt into a fault. Reaching the plane or a far reply is not required for legal reward.',
                prospective='Post-action achieved pose is an intentionally favorable diagnostic only. Build current-action-to-achieved-pose bridge '
                            'and validate frozen action selection only if both primary gates pass. No allocation before either. Replicate the '
                            'contrast/rank protections with strictly pre-action predictions before any new native assessment.',
                broad='Keep actual complete physical scores on every branch, including extension after the targeted ball and any shortened repeat.')
    if RULE.exists():
        old = _read(RULE)
        if old != plan:
            raise ValueError('Identification rule or public source changed after sealing')
    else:
        _write(RULE, plan)


def impact_features(r):
    """Favorable achieved optical body proxy, not a causal deployment feature."""
    p = r['impact_proxy']
    if p is None:
        return None
    h = np.asarray(r['shared_frame'])
    v, n, s, k, b, w = map(np.asarray, (p['vin'], p['normal'], p['slip'], p['offset'], p['body_speed'], p['spin_proxy_face']))
    radius, plane = p['radial'], p['plane_gap']
    e = np.clip((radius-.055)/.080, 0., 1.)
    comp = max(0., p['compression'])
    cf = comp*n
    impulse = h@np.column_stack((cf*(1-e), cf*e, s*(1-e), s*e, np.cross(w,k)*e, [0., 0., 1.]))
    x = np.r_[1., h@v, h@n, h@s, h@b, 10.*(h@k), h@np.cross(w,k), e, 10.*abs(plane), comp,
              10.*radius, p['uncertainty']*3., e*(h@n), e*(h@s), e*comp]
    merge = np.r_[1., 10.*radius, 10.*abs(plane), e, 10.*p['uncertainty'], comp, h@n, h@b]
    return dict(incoming=h@v, impulse=impulse, generic=x, reversal=merge,
                cue=h@np.asarray(r['start']['x'][3:]))


def measure(r):
    v = r['optics']['observed_velocity']
    return None if v is None else np.asarray(r['shared_frame'])@np.asarray(v)


def make(r):
    return dict(row=r, X=impact_features(r), V=measure(r))


def whole_group(corpus_rows):
    nominal = [(q['id'], make(q)) for q in corpus_rows['factual']]
    paired = [dict(id=q['id'], source=q['source'], leg=q['leg'], control=make(q['control']),
                   options=[make(x) for x in q['options']]) for q in corpus_rows['signed']]
    return nominal, paired


def observation_rows(nominal, groups, exclude):
    ordinary = [(i,m) for i,m in nominal if i != exclude]
    pairs = [m for m in groups if m['id'] != exclude]
    # Physical trajectories, not frame counts or the number of generated branches,
    # get similar total weights. Nonzero alternatives never enter factual fitting.
    frequencies = Counter(i for i,m in ordinary)
    contrasts = []
    for g in pairs:
        z = g['control']
        for a in g['options']:
            if any(m['X'] is None or m['V'] is None for m in (z,a)):
                continue
            contrasts.append((g['id'], z, a))
    count = Counter(i for i,_,_ in contrasts)
    return ordinary, [(z,a,1./count[i]) for i,z,a in contrasts], frequencies


def norm_columns(matrix):
    scale = np.sqrt(np.mean(matrix**2, axis=0))
    return np.maximum(scale, .10)


def response_model(nominal, groups, exclude, model):
    ordinary, contrast, freq = observation_rows(nominal, groups, exclude)
    X, Y = [], []
    for i,m in ordinary:
        if m['V'] is None or m['X'] is None:
            continue
        t = np.sqrt(1./freq[i]);f = m['X'];d = f['incoming'] if model == 'impulse' else 0.
        X.append(t*f[model]);Y.append(t*(m['V']-d))
    for z,a,t in contrast:
        dz = a['X']['incoming']-z['X']['incoming'] if model == 'impulse' else 0.
        w = np.sqrt(2.*t)
        X.append(w*(a['X'][model]-z['X'][model]));Y.append(w*(a['V']-z['V']-dz))
    if model == 'impulse':
        x = np.vstack(X); y = np.concatenate(Y);scale = norm_columns(x)
        bounds = (np.array([0.,0.,0.,0.,-.5,-4.]), np.array([2.5,2.5,1.5,1.5,.5,0.]))
        A = np.vstack((x/scale, np.eye(x.shape[1])*.16)); B = np.r_[y, np.zeros(x.shape[1])]
        return lsq_linear(A, B, bounds=(scale*bounds[0],scale*bounds[1])).x/scale
    x = np.asarray(X);y = np.asarray(Y);scale = norm_columns(x)
    x = x/scale
    return np.linalg.solve(x.T@x+np.eye(x.shape[1])*.65,x.T@y)/scale[:,None]


def estimate(m, coefficient, model):
    x = m['X']
    if x is None:
        return None
    return x[model]@coefficient+(x['incoming'] if model=='impulse' else 0.)


def logistic_fit(X, y, W):
    X, y, W = np.asarray(X), np.asarray(y), np.asarray(W)
    scale = norm_columns(X);x = X/scale
    ridge = np.r_[.12, np.full(x.shape[1]-1,.7)]

    def loss(w):
        s = x@w
        return np.sum(W*(np.logaddexp(0.,s)-y*s)) + .5*(w*ridge)@w, x.T@(W*(expit(s)-y))+ridge*w

    return minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':160}).x/scale


def pay_input(m, v):
    # A successful flight model uses outcomes to grade observed departures. It
    # fixes neither an intercept, desired lane, nor a forced more-up-is-better rule.
    cue = m['X']['cue']; vv = np.asarray(v)
    return np.r_[1., vv, vv**2*.2, cue, m['row']['start']['x'][0], m['row']['start']['x'][2]]


def outcome_model(nominal, groups, exclude):
    ordinary, _, freq = observation_rows(nominal, groups, exclude)
    signed = [(q['id'],a,len(q['options'])) for q in groups if q['id']!=exclude for a in q['options']]
    x,y,w,A,B,R = [],[],[],[],[],[]
    for m, wt in ([(m, 1./freq[i]) for i,m in ordinary]+[(m, 1./max(c,1)/2.) for _,m,c in signed]):
        if m['X'] is None:
            continue
        row = m['row']; optics = row['optics']
        if optics['status']!='insufficient_visibility':
            x.append(m['X']['reversal']);y.append(optics['confirm']);w.append(wt)
        if m['V'] is not None:
            A.append(pay_input(m,m['V']));B.append(row['legal']);R.append(wt)
    return logistic_fit(x,y,w),logistic_fit(A,B,R)


def legal_probability(m, v, grade):
    if v is None:
        return None
    reversal, pays = grade
    return float(expit(m['X']['reversal']@reversal)*expit(pay_input(m,v)@pays))


def cross_fit(nominal, groups):
    predicted = {g['id']:{} for g in groups}
    factual = []
    for i in sorted({q for q,_ in nominal}|set(predicted)):
        H = {k:response_model(nominal,groups,i,k) for k in ('impulse','generic')}
        grade = outcome_model(nominal,groups,i)
        for j,m in nominal:
            if j!=i:
                continue
            prediction = {k:estimate(m,v,k) for k,v in H.items()}
            factual.append(dict(id=i, source=m['row']['source'], leg=m['row']['leg'], legal=m['row']['legal'],
                                optics_status=m['row']['optics']['status'], V=m['V'], pred=prediction,
                                p={k:legal_probability(m,v,grade) for k,v in prediction.items()},
                                p_given_outcome=legal_probability(m,m['V'],grade)))
        for g in (q for q in groups if q['id']==i):
            result = []
            for m in [g['control'],*g['options']]:
                prediction = {k:estimate(m,v,k) for k,v in H.items()}
                r = m['row']
                result.append(dict(action=r.get('option',-1), setpoint=r.get('setpoint'), legal=r['legal'], powered=r['powered'],
                                   winner=r['winner'], point_legal=r['point_legal'], point_seconds=r['native_point_seconds'],
                                   V=m['V'], optics=r['optics'], pred=prediction,
                                   p={k:legal_probability(m,v,grade) for k,v in prediction.items()},
                                   p_given_outcome=legal_probability(m,m['V'],grade)))
            predicted[i][g['source']] = dict(id=i,leg=g['leg'], source=g['source'], branches=result,
                                            fit_impulse=H['impulse'], training_releases=len({j for j,_ in nominal if j!=i}))
    return factual,[g for q in predicted.values() for g in q.values()]


def paired_rows(groups, all_pairs=False):
    rows = []
    for g in groups:
        z,*a = g['branches']
        for k,b in (combinations([z,*a],2) if all_pairs else ((z,b) for b in a)):
            if any(s['V'] is None or s['pred']['impulse'] is None for s in (k,b)):
                continue
            rows.append(dict(id=g['id'], source=g['source'], a=k['action'], b=b['action'],
                             actual=b['V']-k['V'], impulse=b['pred']['impulse']-k['pred']['impulse'],
                             generic=b['pred']['generic']-k['pred']['generic']))
    return rows


def majority(r, rows, component):
    q = [a for a in rows if a['id']!=r['id'] and abs(a['actual'][component])>=MATERIAL[component]]
    exact = [a for a in q if (a['source'],a['a'],a['b'])==(r['source'],r['a'],r['b'])]
    direction = [a for a in q if a['source']==r['source']]
    return np.sign(sum(np.sign(a['actual'][component]) for a in (exact or direction or q)))


def metrics(rows, eligible):
    available = [r for r in rows if r['source'] in eligible]
    result = {}
    for k,ax in enumerate(AXES):
        direct = [r for r in available if abs(r['actual'][k])>=MATERIAL[k]]
        baseline = np.array([r['actual'][k] for r in available]);material_actual = np.array([r['actual'][k] for r in direct])
        bins = dict(pairs=len(available), unique_pairs_releases=len({r['id'] for r in available}),
                    material=len(direct), material_releases=len({r['id'] for r in direct}),
                    nochange_rmse=float(np.sqrt(np.mean(baseline**2))) if len(baseline) else None,
                    majority=int(sum(np.sign(r['actual'][k])==majority(r,rows,k) for r in direct)))
        for m in ('impulse','generic'):
            effect = np.array([r[m][k] for r in available]);signed = np.array([r[m][k] for r in direct]);
            bins[m] = dict(rmse=float(np.sqrt(np.mean((effect-baseline)**2))) if len(baseline) else None,
                           sign_correct=int(sum(np.sign(signed)==np.sign(material_actual))))
        result[ax]=bins
    return result


def rank(groups, model):
    result = []
    for g in groups:
        z = g['branches'][0]
        available = [a for a in g['branches'][1:] if a['p'][model] is not None]
        others = len(g['branches'])-1-len(available)
        forced = max(available,key=lambda a:a['p'][model],default=None)
        choice = forced if z['p'][model] is not None and forced and forced['p'][model]>z['p'][model] else z
        result.append(dict(id=g['id'], leg=g['leg'], source=g['source'], omitted=others,
                           raw_legal=z['legal'], raw_powered=z['powered'], raw_complete=z['point_legal'], choice=choice['action'],
                           legal=choice['legal'], powered=choice['powered'], complete=choice['point_legal'],
                           chosen_payment_probability=choice['p'][model], forced=forced['action'] if forced else None,
                           forced_legal=forced['legal'] if forced else None, any_earned=any(a['legal'] for a in g['branches'][1:]),
                           any_powered=any(a['powered'] for a in g['branches'][1:])))
    return result


def sums(R):
    return dict(receipts=len(R), interventions=sum(r['choice']!=-1 for r in R),
                new_legal=sum(not r['raw_legal'] and r['legal'] for r in R),
                new_powered=sum(not r['raw_legal'] and r['powered'] for r in R), lost_legal=sum(r['raw_legal'] and not r['legal'] for r in R),
                possible_legal=sum(not r['raw_legal'] and r['any_earned'] for r in R),
                possible_powered=sum(not r['raw_legal'] and r['any_powered'] for r in R),
                forced_when_possible=sum(not r['raw_legal'] and r['any_earned'] and r['forced_legal'] is True for r in R),
                full_raw=sum(r['raw_complete'] for r in R), full_selected=sum(r['complete'] for r in R))


def interpretation(metrics, utility):
    stop = []
    for ax in ('forward','upward'):
        m = metrics[ax]; q=m['impulse'];n=m['material']
        if n<8 or m['material_releases']<4:
            stop.append(f'{ax}: insufficient measurable signed opportunity')
        if 3*q['sign_correct']<2*n or q['sign_correct']<=m['majority']:
            stop.append(f'{ax}: earned action signs did not beat threshold and option-majority')
        if q['rmse'] is None or q['rmse']>.90*m['nochange_rmse']:
            stop.append(f'{ax}: magnitude forecast did not beat zero change')
    if utility['new_powered']<2 or utility['lost_legal']:
        stop.append('ranked actions did not add two distinct powered rescues with no lost paid control')
    return dict(advance=not stop, stopped=stop)


def normalize(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:normalize(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [normalize(v) for v in x]
    return x


def run():
    c = corpus.run();seal();nominal, paired = whole_group(c)
    fact, matched = cross_fit(nominal,paired);effects=paired_rows(matched);opposing=paired_rows(matched,True)
    versions = dict(whole=metrics(effects,SOURCES), **{k:metrics(effects,(k,)) for k in SOURCES})
    all_signed = dict(whole=metrics(opposing,SOURCES), **{k:metrics(opposing,(k,)) for k in SOURCES})
    picked = {k:rank(matched,k) for k in ('impulse','generic')}
    summary = {m:{k:sums([r for r in rows if r['source']==k]) for k in SOURCES} for m,rows in picked.items()}
    physical = {g['source']:Counter() for g in matched}
    for g in matched:
        for b in g['branches']:
            c0 = physical[g['source']]; c0['rows']+=1;c0['visible_velocity']+=b['V'] is not None
            c0['visible_blade']+=b['pred']['impulse'] is not None;c0[b['optics']['status']]+=1
            c0['paid']+=b['legal'];c0['powered']+=b['powered'];c0['no_far_answer_win']+=b['winner'];
            c0['outer_plane']+=b['optics']['far_plane'] is not None
    D=normalize(dict(protocol=_hash(RULE), factual=fact, matched=matched, contrasts=versions, all_signed=all_signed,
                     physical_coverage=physical, decisions=picked, decision_totals=summary,
                     gate=interpretation(versions['observed'],summary['impulse']['observed'])))
    _write(RESULT,D);print('TT495',D['gate'],summary,flush=True);return D


if __name__=='__main__':run()
