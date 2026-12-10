"""Separate physical motor capacity, observed optical grading, and prospective control."""
from collections import Counter, defaultdict

import numpy as np

from . import tt579_effect_servo as S
from .tt4_transfer_trial import _hash, _read, _write


def authority(fit, held):
    if not fit['final'] or held['model'] != _hash(S.FIT) or fit['design'] != _hash(S.DESIGN):
        raise ValueError('Use only settled expanded practice evidence')
    source = fit['fit_rows']
    result = []
    by_root = {r['root']: r for r in held['rows']}
    for i, q in enumerate(source):
        model = S.Regressor(source[:i] + source[i + 1:])
        ready = model.state(np.asarray(q['x']))
        alt = q['options']
        stock = alt[0]['result']
        opt = [a for a in alt if a['result'] is not None]
        v = [a for a in opt if a['v'] is not None]
        q0 = by_root[q['id']]
        # Explicitly impossible future-information control. This is neither the same
        # decision time nor a measured new policy. The source branch really was acted.
        after = alt[0]
        if ready is not None and v and alt[0]['v'] is not None:
            B = model.inverse
            after = min(v, key=lambda w: (np.asarray(w['v']) - ready['goal']) @ B @
                        (np.asarray(w['v']) - ready['goal']))
        poss = [a['k'] for a in opt if a['k'] and a['result']['legal'] and not stock['legal']]
        powered = [a['k'] for a in opt if a['k'] and a['result']['powered'] and not stock['legal']]
        follow = [a['k'] for a in opt if a['k'] and S.credit(stock, a['result']) > 0]
        loss = [a['k'] for a in opt if a['k'] and stock['legal'] and not a['result']['legal']]
        result.append(dict(id=q['id'], group=q['source_group'], score=stock,
             actually_paid_after_own_camera_choice=after['result']['legal'], retrospective_vertex=after['k'],
             possible_current=poss, possible_powered=powered, possible_advantage=follow, unsafe_paid=loss,
             zero_has_vision=alt[0]['v'] is not None, departures_visible=len(v),
             pure_available=q0['settled_pure'], compound_available=q0['settled_compound'],
             signed_span=q0.get('signed_span'), visible_effect_span=q0.get('visible_effect_span'),
             local_selected=q0['roles']['local'], pooled_selected=q0['roles']['pooled'],
             untried_continuum=q0['continuum']))
    return result


def summarize(rows):
    score=Counter()
    for r in rows:
        p=r['score']['legal']
        score.update(dict(n=1, stock_paid=int(p), stock_camera=int(r['zero_has_vision']),
             actual_pure_rescuable=int(any(k in S.PURE for k in r['possible_current'])),
             actual_pure_powered_rescuable=int(any(k in S.PURE for k in r['possible_powered'])),
             actual_any_rescuable=int(bool(r['possible_current'])),
             actual_any_powered_rescuable=int(bool(r['possible_powered'])),
             unsafe_any_paid=int(bool(r['unsafe_paid'])), stock_visible=int(r['zero_has_vision']),
             retrospective_optical_paid=int(r['actually_paid_after_own_camera_choice']),
             retrospective_optical_rescue=int(r['actually_paid_after_own_camera_choice'] and not p),
             retrospective_optical_loss=int(p and not r['actually_paid_after_own_camera_choice']),
             proposed_untried_fraction=int(.12 <= r['untried_continuum']['alpha'] < .999),
             prospective_local_action=int(bool(r['local_selected']['k'])),
             prospective_pooled_action=int(bool(r['pooled_selected']['k']))))
        for k in ('local', 'pooled'):
            z = r[k+'_selected']['score']
            if z is not None:
                score[k+'_paid'] += int(z['legal'])
                score[k+'_rescued'] += int(z['legal'] and not p)
                score[k+'_lost'] += int(not z['legal'] and p)
    return dict(score)


def report():
    fit=_read(S.FIT);held=_read(S.REPORT)
    actual=authority(fit,held)
    groups = defaultdict(list)
    for r in actual:
        groups[r['group']].append(r)
    by={k:summarize(v) for k,v in groups.items()}
    _write(S.ROOT/'authority-and-missingness.json',dict(model=_hash(S.FIT),held=_hash(S.REPORT),
           factual_rows=actual,summary=summarize(actual),by_acquisition_enrollment=by,
           after_camera_is_diagnostic=True,continuous_proposals_are_not_physical_rewards=True))
    print('TT579 authority',summarize(actual),by,flush=True)


if __name__=='__main__':
    report()
