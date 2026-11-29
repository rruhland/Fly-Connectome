"""Check whether TT82 has decision value beyond the incumbent with favorable full departures."""

import argparse
from pathlib import Path
from time import process_time

import numpy as np

from . import tt82_partner_model as partner
from . import tt133_departure_calibration as departure
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt190_full_departure_risk')
PLAN = ROOT / 'protocol.json'
OUT = ROOT / 'favorable-departures.json'
MODEL = partner.MODEL
NAMES = ('mean_height', 'mean_learned', 'bad_geometry', 'low_tail_learned')
MARGINS = dict(mean_height=.015, mean_learned=.035, bad_geometry=.19, low_tail_learned=.055)
GUARD = .88
NOT_ARRIVED = .74     # Relative penalty used only to rank unconditional mean height.
ORDINARY = 1.047


def sources():
    return [MODEL, partner.PLAN, partner.pairs.PLAN, *partner.pairs.OUT.values(), *(
        p for k in ('train','held') for p in (partner.ROOT/f'forecast-{k}.json',departure.ROOT/f'{k}-forecasts.json.gz'))]


def seal():
    all_cases = _read(partner.pairs.PLAN)
    public = _read(partner.PLAN)
    physical = {int(s) for k in ('train','held') for r in all_cases[k] for s in r['goals']}
    synthetic = {int(s) for k in ('train','held') for r in public[k] for s in r['seeds']}
    if physical & synthetic or {r['id'] for r in all_cases['train']} & {r['id'] for r in all_cases['held']}:
        raise ValueError('Random stream or release separation failed')
    p = dict(files={str(f):_hash(f) for f in sources()}, margins=MARGINS, tactical_cost_limit=GUARD,
        train=[r['id'] for r in all_cases['train']], held=[r['id'] for r in all_cases['held']],
        paired_reply_rule='One ordinary attained incoming state, two already paid direct joint tapes, six pre-existing independently drawn common real opponent responses per pair, and TT82 cached10 distinct common synthetic goals per pair. A missing physical next legal reply counts as unpaid; no filtering revealed deliveries. No true global replay input is actor eligible and nothing is fitted on held outcomes.',
        rank='Compare mean projected height, unconditioned expected score from the frozen TT82 geometry-based own receiver, probability of not arriving or of a central below1.00m, and the average success estimate of the worst ceil(25%) of the same full receiver predictions. Candidate and incumbent share draws. Require the fixed metric-specific paired margin and both nominal and both perturbed current legal tapes within stock .88 tactical cost guard. Unprotected results shown separately, never used to enter live games.',
        advance='Only if the same fixed risk metric makes at least 3 protected held switches, at least 2 actual improving switches, mean +.03 true held returns/offer with a release-bootstrap lower bound above -.02, AND mean development not worse. A weak result with a full measured departure and stable defined bias is a reason not to spend a large speculative native or live budget. This screen is not a formal information upper bound; a different response model or candidate repertoire could improve.')
    if PLAN.exists() and _read(PLAN) != p:
        raise ValueError('Changed favorable-state upper-tier diagnostic')
    _write(PLAN,p)


def values(draws, receiver):
    result=[]; risk=[]; z=[]
    for d in draws:
        z.append(NOT_ARRIVED if d is None else d[0])
        risk.append(d is None or (d[0] < 1.0 and abs(d[1]) < .10))
        result.append(0. if d is None else float(np.clip(partner.response.predict(
            receiver,partner.response.recv_feature(np.asarray(d,dtype=float)[None]))[0],0,1)))
    t=max(1,int(np.ceil(.25*len(draws))))
    return dict(mean_height=float(np.mean(z)),mean_learned=float(np.mean(result)),
                bad_geometry=-float(np.mean(risk)),low_tail_learned=float(np.mean(np.sort(result)[:t])))


def material_choice(table, name, incumbent):
    delta = table[1][name]-table[0][name]
    return int(delta>0) if abs(delta)+1e-12>=MARGINS[name] else incumbent


def all_contexts(cohort):
    d = _read(partner.pairs.PLAN)[cohort]
    a = _read(partner.pairs.OUT[cohort]); t = _read(departure.ROOT/f'{cohort}-forecasts.json.gz')
    s = _read(partner.ROOT/f'forecast-{cohort}.json')
    if not a['complete'] or not t['complete']:
        raise ValueError('Need complete physical and forecast rosters')
    if not len(d)==len(a['rows'])==len(t['rows'])==len(s['rows']):
        raise ValueError('Missing paired outcomes')
    for plan,live,twin,shadow in zip(d,a['rows'],t['rows'],s['rows'],strict=True):
        if any(v['id']!=plan['id'] for v in (live,twin,shadow)):
            raise ValueError('Mismatched initialized arm or independent physical goal group')
        real=live['branches']
        if ([x['seed'] for x in real[0]] != plan['goals'] or [x['seed'] for x in real[1]] != plan['goals']
            or not all(x['goal']==y['goal'] and x['prior_landing_verified'] and y['prior_landing_verified'] for x,y in zip(*real,strict=True))):
            raise ValueError('Actual prior paid stroke or common physical goals changed')
        yield plan,live,twin,shadow


def cases(cohort,receiver):
    out=[]
    for plan,live,twin,shadow in all_contexts(cohort):
        arms=live['branches']; vals=[values(b['forecasts'],receiver) for b in shadow['branches']]
        scores=np.asarray([[v['landed'] for v in arm] for arm in arms],dtype=float)
        risk=np.asarray([[not v['answered'] or v['geometry'] is None or bool(v['central_low']) for v in arm] for arm in arms],dtype=float)
        ordinary=np.asarray([[bool(v['answered'] and v['geometry'] and v['geometry'][0]>=ORDINARY)
                              for v in arm] for arm in arms],dtype=float)
        raw=twin['raw']
        stock=0 if not raw else int(np.argmin([q['planned_cost'] for q in raw]))
        safe=bool(raw and all(x is not None and all(v['legal'] for v in x) for x in [raw,*twin['jitters']])
                  and abs(raw[1]['planned_cost']-raw[0]['planned_cost'])<=GUARD)
        r=dict(id=plan['id'],stock=stock,eligible=safe,scores=scores.tolist(),risk=risk.tolist(),ordinary=ordinary.tolist(),values=vals,
               stock_nominal_cost=None if not raw else [v['planned_cost'] for v in raw],
               all_actual_current_paid=True, synthetic_rows=[len(b['forecasts']) for b in shadow['branches']])
        r['choices']={k:material_choice(vals,k,stock) for k in NAMES}
        out.append(r)
    return out


def aggregate(rows,k,guarded):
    delta=[]; risk=[]; reach=[]; switches=[]; improved=[]; worsened=[]; side=[]
    for a in rows:
        baseline=a['stock']
        choice=a['choices'][k] if a['eligible'] or not guarded else baseline
        diff=lambda t: float(np.mean(np.asarray(a[t][choice])-a[t][baseline]))
        s=diff('scores')
        delta.append(s); risk.append(diff('risk')); reach.append(diff('ordinary'))
        if choice!=baseline:
            switches.append(a['id']); side.append(dict(id=a['id'],chosen=choice,stock=baseline,difference=s))
            if s>0: improved.append(a['id'])
            if s<0: worsened.append(a['id'])
    avg=partner.effects.robust_average
    return dict(switches=switches,improved=improved,worsened=worsened,decision=side,
                real_paid_change=avg(delta),real_high_risk_change=avg(risk),real_ordinary_change=avg(reach))


def screen():
    started=process_time()
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['files'].items()):raise ValueError('A sealed prior file changed')
    with np.load(MODEL) as w:
        receiver=[w[k] for k in ('mu','sigma','mean','weight')]
    out={}
    for group in ('train','held'):
        rows=cases(group,receiver)
        if [r['id'] for r in rows]!=p[group]:raise ValueError('Changed sealed release order')
        summaries={k:{'guarded':aggregate(rows,k,True),'unprotected':aggregate(rows,k,False)} for k in NAMES}
        gain=[float(np.mean(r['scores'][1-r['stock']])-np.mean(r['scores'][r['stock']])) if r['eligible'] else 0. for r in rows]
        out[group]=dict(n=len(rows),both_legal_and_tactical_gap=sum(r['eligible'] for r in rows),all=rows,metrics=summaries,
                        hindsight_same_guard_best_over_tactical=partner.effects.robust_average(np.maximum(gain,0.)),
                        hindsight_guarded_improvements=sum(v>0. for v in gain),
                        hindsight_guarded_harms=sum(v<0. for v in gain),
                        physical_common_draws=sum(len(r['scores'][0]) for r in rows),
                        synthetic_cached_rollouts=sum(sum(r['synthetic_rows']) for r in rows))
    allowed=[]
    for k in NAMES:
        tr=out['train']['metrics'][k]['guarded']; ex=out['held']['metrics'][k]['guarded']
        if (len(ex['switches'])>=3 and len(ex['improved'])>=2 and ex['real_paid_change']['mean']>=.03
                and ex['real_paid_change']['ci95'][0]>-.02 and tr['real_paid_change']['mean']>=0.):
            allowed.append(k)
    _write(OUT,dict(protocol=_hash(PLAN),comparisons=out,worth_bounded_predicted=allowed,
                    current_offline_cpu_s=process_time()-started,new_native_simulations=0,new_live_games=0))
    for g,d in out.items():
        print(g,d['n'],d['both_legal_and_tactical_gap'],[(k,len(v['guarded']['switches']),v['guarded']['real_paid_change']) for k,v in d['metrics'].items()],flush=True)
    print('worth bounded predicted native',allowed,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('mode',choices=('seal','screen'))
    globals()[cli.parse_args().mode]()
