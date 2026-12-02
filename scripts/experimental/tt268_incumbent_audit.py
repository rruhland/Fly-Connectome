"""Decompose frozen confirmation outcomes from already recorded physics and banks only."""

from collections import Counter

import numpy as np

from . import tt268_wing_confirmation as test
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


def bank_overlap():
    a, b = [test.previous.trial.inner.stock.weights(v) for v in test.BANKS.values()]
    counts = []
    for f in (a,b):
        with np.load(f,allow_pickle=False) as m:
            counts.append(Counter((s.tobytes(),g.tobytes(),t)
                          for s,g,t in zip(m['states'],m['goals'],m['tags'],strict=True)))
    x,y = counts
    old,new = [int(c.total()) for c in (x,y)]
    shared = int((x&y).total())
    return dict(entry=old,carried=new,retained_old=shared,dropped_old=old-shared,new=new-shared,
                source_sha256=[_hash(f) for f in (a,b)])


def actual_departure(row, offer):
    touch = offer['near_contact']
    if not touch:
        return None
    sep = next((q for q in row['events'] if q['time'] >= touch['time']
               and q.get('collider')=='learner_racket'),None)
    return (dict(time_s=sep['time'], ball=sep['ball'], velocity=sep['velocity'], spin=sep['spin'])
            if sep is not None else None)


def receive(o):
    if not o:
        return None
    line = o['receive_line']
    return dict(selected_sector=o['selected_sector'], arrival_hash=test.previous.arrival_identity(o),
                paid=bool(o['near_landed']), touch=bool(o['near_contact']), evaluated_y_minus_1_1=line)


def candidates(row,o):
    begin = o['far_contact']['time']
    end = (o['near_contact'] or row['events'][-1])['time']
    return [dict(tick=p['tick'], source_family=p['chosen'], legal_nominal=p['legal_trials'],
                 robust=p.get('robust'), best_nominal_separation_m=p['best_separation_m'])
            for p in row['searches'] if begin < p['tick']/60 <= end]


def decompose(a,b):
    old,new = [r['placements']['delivered'] for r in (a,b)]
    common = []
    flips = []
    first = None
    for j in range(max(len(old),len(new))):
        x = old[j] if j<len(old) else None
        y = new[j] if j<len(new) else None
        same = bool(x and y and test.previous.arrival_identity(x)==test.previous.arrival_identity(y))
        if not same:
            if first is None:
                previous_outgoing = ([actual_departure(a,old[j-1]),actual_departure(b,new[j-1])]
                                     if j and len(old)>=j and len(new)>=j else None)
                same_paid_predecessor = bool(j and j-1 in common and old[j-1]['near_landed'] and new[j-1]['near_landed'])
                kind = ('changed_legal_return_then_new_ball' if same_paid_predecessor and
                         previous_outgoing[0]!=previous_outgoing[1] else 'unmatched_ball_or_delivery')
                first = dict(kind=kind,leg=j,previous_same_ball_paid_both=same_paid_predecessor,
                             previous_outgoing=previous_outgoing,old_new=[receive(x), receive(y)])
            continue
        common.append(j)
        if bool(x['near_landed']) != bool(y['near_landed']):
            change = dict(kind='changed_result_on_same_physical_ball',leg=j,
                          sector=x['selected_sector'],before_after=[receive(x),receive(y)],
                          stock_search=candidates(a,x),carried_search=candidates(b,y))
            flips.append(change)
            if first is None:
                first = change
    begin = next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
    return dict(id=a['shot']['id'],near=[a['score']['learner'],b['score']['learner']],
                far=[a['score']['opponent'],b['score']['opponent']],first_changed_command_tick=begin,
                exact_shared_leg_indices=common, first_response_difference=first, exact_same_ball_flips=flips)


def run():
    a,b = [_read(test.ROOT/(k+'.json.gz')) for k in test.BANKS]
    p = test.checked()
    if a['cards']!=b['cards'] or len(a['rows'])!=len(p['assessment']) or len(b['rows'])!=len(p['assessment']):
        raise ValueError('Need complete frozen comparison')
    items = [decompose(r,s) for r,s in zip(a['rows'],b['rows'],strict=True)]
    result = dict(banks=bank_overlap(), pairs=items,
                  limitation='The nominal logs identify proposal family, not the selected old fragment ID, and the final bank changes both retention and competition. A changed outcome on one exact ball is not caused by a different physical incoming ball, but these traces do not identify whether old fragment eviction or different ranking caused it. Different later balls can follow changed but successful near returns.')
    _write(test.ROOT/'incumbent-audit.json',result)
    print(result['banks'], flush=True)
    for r in items:
        evt = r['first_response_difference']
        print(r['id'], r['near'], evt and (evt['kind'],evt['leg']),
              [(m['sector'],[x['paid'] for x in m['before_after']]) for m in r['exact_same_ball_flips']],flush=True)


if __name__ == '__main__':
    run()
