"""Physical, same-input report for the live versus nonwriting direct value learner."""

from collections import Counter

import numpy as np

from . import tt393_reward_direct as d
from .tt356_surprise_report import first_diff
from .tt4_transfer_trial import _hash, _write


def physical_pairs(a, b):
    rows = []
    if a['cards'] != b['cards']:
        raise ValueError('Control and treatment lost their exact roster pairing')
    for c, x, y in zip(a['cards'], a['rows'], b['rows'], strict=True):
        if x['shot'] != y['shot']:
            raise ValueError('Different unretouched initial release')
        offers = [{v['leg']: v for v in r['placements']['delivered']} for r in (x,y)]
        fingerprints = [{v['leg']: v['tt381']['actual_arrival_sha256'] for v in r['tt278']} for r in (x,y)]
        matched = []
        for j, receipt in fingerprints[0].items():
            if receipt != fingerprints[1].get(j):
                continue
            contact = [v[j]['near_contact'] is not None for v in offers]
            paid = [bool(v[j]['near_landed']) for v in offers]
            answered = [ok and j+1 in v for ok,v in zip(paid,offers,strict=True)]
            matched.append(dict(leg=j, arrival_sha256=receipt, touched=contact, paid=paid, answered=answered))
        ra, rb = [r['tt393']['decisions'] for r in (x,y)]
        tick = first_diff(x,y)
        if tick is not None:
            route = next((pair for pair in zip(ra,rb) if pair[0]['action'] != pair[1]['action']), None)
            if route is None or route[0]['tick'] != route[1]['tick'] or route[0]['tick'] > tick or route[0]['draw'] != route[1]['draw']:
                raise ValueError('First real motor change does not follow a shared-draw routing change')
        else:
            route = None
            if x['events'] != y['events']:
                raise ValueError('Equal issued actions changed the physical event stream')
        rows.append(dict(id=c['id'], first_control_difference=tick, first_routing_difference=route,
                         scores=[[r['score'][k] for k in ('learner','opponent')] for r in (x,y)],
                         real_receipt_matches=matched, actual_receipt_count=[len(v) for v in offers],
                         all_route_counts=[r['tt393']['counts'] for r in (x,y)],
                         normal_end=[r['tt287']['physical_terminal'] for r in (x,y)],
                         native_rollout_count=[r['tt386']['candidate_rollouts'] for r in (x,y)]))
    return rows


def summarize(rows):
    vals = np.asarray([v['scores'] for v in rows])
    own = vals[:,:,0]
    deltas = own[:,1]-own[:,0]
    exact = [v for r in rows for v in r['real_receipt_matches']]
    pay = Counter(tuple(v['paid']) for v in exact)
    route = [Counter(), Counter()]
    for r in rows:
        for i,k in enumerate(r['all_route_counts']):
            route[i].update(k)
    return dict(totals=vals.sum(0).tolist(), medians=np.median(own, axis=0).tolist(),
                at_least_five=(own>=5).sum(0).tolist(), own_by_launch=own.T.tolist(),
                wins_losses_ties=[int(sum(deltas>0)),int(sum(deltas<0)),int(sum(deltas==0))],
                delta_excluding_largest=int(deltas.sum() - deltas[np.argmax(abs(deltas))]),
                exact_same_ball_batches=len(exact), exact_same_ball_paid_held=pay[True,True],
                exact_same_ball_miss_held=pay[False,False], exact_same_ball_new=pay[False,True],
                exact_same_ball_lost=pay[True,False],
                new_same_ball_answered=sum(not v['paid'][0] and v['answered'][1] for v in exact),
                lost_same_ball_answered=sum(v['answered'][0] and not v['paid'][1] for v in exact),
                route_counts=route)


def report():
    p = d.seal()
    loaded = {k: d.law.h.finished(d.tape(k), len(p['assignments'][k.split('-')[0]])) for k in d.ROLES}
    learned = d.validate_course('practice-live', loaded['practice-live'], p['assignments']['practice'], [])
    for role in ('practice-blank','held-blank','held-learned'):
        d.validate_course(role, loaded[role], p['assignments'][role.split('-')[0]], learned if role=='held-learned' else [])
    panels = {}
    for block, current in [('practice','live'),('held','learned')]:
        rows = physical_pairs(loaded[block+'-blank'], loaded[block+'-'+current]); s = summarize(rows)
        panels[block] = dict(summary=s, rows=rows)
        print('TT393', block, s, flush=True)
    h = panels['held']['summary']
    promote = bool(h['medians'][1]>=h['medians'][0] and h['at_least_five'][1]>=h['at_least_five'][0] and
                   h['delta_excluding_largest']>0 and h['new_same_ball_answered'] and not h['lost_same_ball_answered'])
    out = dict(protocol_sha256=_hash(d.PLAN), tapes={k:_hash(d.tape(k)) for k in d.ROLES},
               acquired_values=learned, panels=panels, gate_passed=promote)
    _write(d.ROOT/'results.json', out)
    return out


if __name__=='__main__':
    report()
