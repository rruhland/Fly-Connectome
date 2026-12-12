"""Compare the first earned reply on historical TT957 and TT969 prefixes."""
from collections import Counter
from math import ceil
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1180_switch_partner as switch, tt1185_switch_audit as audit
from . import tt462_streak_witness as native, tt994_mixed_reflex as trial
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1181_switch_replay')
HISTORY = ('tt957_mixed_practice/early', 'tt969_mixed_offset/prior')
G = trial.G


def inputs():
    files = {}
    cases = []
    for group in HISTORY:
        base = ROOT.parent / group
        report = base.with_suffix('.json')
        files[str(report)] = _hash(report)
        recorded = _read(report)['files']
        if len(recorded) != 24:
            raise ValueError('Expected two complete 24-start practice cohorts')
        for i, h in enumerate(recorded):
            path = base.with_name(f'{base.name}-{i:02}.json.gz')
            if _hash(path) != h:
                raise ValueError('Historical practice tape changed')
            files[str(path)] = h
            for j, pt in enumerate(_read(path)['points']):
                if pt['counted_times']:
                    cases.append((str(path), j, pt))
    return files, cases


def at_depth(path, depth):
    """Actual flight only. Keep absent or interrupted crossings missing."""
    k = np.flatnonzero((path[:-1, 2] >= depth) & (path[1:, 2] < depth))
    if not len(k):
        return None
    j = k[0]
    frac = (path[j, 2]-depth)/(path[j, 2]-path[j+1, 2])
    return (path[j] + frac*(path[j+1]-path[j])).tolist()


def replay(a, source):
    """Execute the original issued controls through the earned legal bounce."""
    card = source['card']
    a.launch(source['shot'], card=card)
    a.partner.reset(seed=card['seed'])
    stamp = source['counted_times'][0]
    steps = ceil(stamp/a.control_dt-1e-8)
    original = a._contacts
    history = []

    def measure(incoming):
        original(incoming)
        if a._last_hitter == -1 and a.rival_returns == 2 and a._received_bounce:
            history.append([float(a.data.time), *a.ball, *a.velocity])

    with patch.object(a, '_contacts', measure):
        for t in range(steps + 360):
            action = source['actions'][t] if t < steps else np.zeros(len(a.joints))
            _, _, done, cap, _ = a.exchange(action, native.motor.MP.FAR_COMMAND)
            if cap:
                raise ValueError('Native timeout')
            if done or history and (a._last_hitter == 1 or a.ball[1] < -1.90):
                break
        else:
            raise ValueError('Unresolved second physical delivery')
    placements = a.point_placements()
    switch.check_game(dict(points=[dict(card=card, placements=placements)]))
    prefix = [e for e in source['events'] if e['time'] <= stamp]
    if digest_json(a.events[:len(prefix)]) != digest_json(prefix):
        raise ValueError('Historical prefix changed')
    old = source['placements']
    if digest_json(placements['delivered'][0]) != digest_json(old['delivered'][0]):
        raise ValueError('Changed opening')
    original_req, request = (p['requested'][1] for p in (old, placements))
    for key in ('time_s', 'carriage', 'observed_ball', 'observed_incoming', 'observed_spin'):
        if original_req[key] != request[key]:
            raise ValueError('Unmatched arrival at far player')
    result = dict(id=card['id'], prefix=digest_json(prefix), steps=steps, request=request,
                  baseline=next(iter(list(audit.offers(source))[1:2]), None),
                  switch=None, actual_proof=None, actual_at_target=None, error=None,
                  after_bounce_to_140=None, events=list(a.events[len(prefix):]))
    if len(placements['delivered']) < 2:
        return result
    received = placements['delivered'][1]
    result['switch'] = list(audit.offers(dict(placements=placements)))[1]
    far = received['far_contact']['time']
    bounce = received['near_bounce']['time']
    sep = next(e['time'] for e in a.events if e['kind'] == 'separation'
               and e.get('collider') == 'rival_racket' and far < e['time'] < bounce)
    release = next((e['time'] for e in a.events if e['kind'] == 'separation'
                    and e.get('collider') == 'table' and e['time'] >= bounce), None)
    if release is None:
        return result
    stop = next((e['time'] for e in a.events if e['kind'] in ('contact', 'point')
                 and e['time'] > bounce), np.inf)
    path = np.asarray([s for s in history if release <= s[0] < stop], dtype=float).reshape(-1, 7)
    path[:, 0] -= sep
    proof = switch.certificate(a.partner, path)
    target = request['target']
    actual = at_depth(path, target[1])
    timed = at_depth(path, -1.4)
    if timed:
        result['after_bounce_to_140'] = timed[0] + sep - bounce
    if actual:
        result['error'] = [actual[1]-target[0], actual[3]-target[2], -actual[5]-target[3]]
    result.update(actual_proof=proof, actual_at_target=actual, contact=received['near_contact'],
                  bounce=received['near_bounce'])
    return result


def summary(rows):
    def summarize(key):
        replies = [r[key] for r in rows if r[key] is not None]
        known = [r for r in replies if r['delta'] is not None]
        return dict(answers=len(replies), missing_line=len(replies)-len(known),
                    multiple=sum(r['n'] >= 2 for r in known), cross=sum(r['cross'] for r in known),
                    changes={k: sum(r['delta'][k] >= s for r in known) for k, s in audit.SCALES.items()},
                    deltas={k: audit.quant(r['delta'][k] for r in known) for k in audit.SCALES},
                    values={k: audit.quant(r['v'][k] for r in known) for k in audit.SCALES},
                    gap=audit.quant(r['dt'] for r in replies))
    errors = [r['error'] for r in rows if r['error']]
    return dict(eligible=len(rows), baseline=summarize('baseline'), switch=summarize('switch'),
                selections=dict(Counter(r['request']['selected_sector'] for r in rows)),
                observed_depth=len(errors), absolute_error={name:audit.quant(abs(r[i]) for r in errors)
                   for i, name in enumerate(('x', 'z', 'pace'))},
                actual_support=dict(Counter(r['actual_proof']['atlas'] if r['actual_proof']
                   else 'touch' if r.get('contact') else 'missing' for r in rows if r['switch'])),
                bounce_to_140=audit.quant(r['after_bounce_to_140'] for r in rows))


def run(a):
    ROOT.mkdir(exist_ok=True)
    files, cases = inputs()
    for module in (switch, audit, native, trial, G.S.C.NEAR.local.partner):
        f = Path(module.__file__).resolve().relative_to(Path.cwd())
        files[str(f)] = _hash(f)
    plan = dict(files=files, cases=[[f, j] for f, j, _ in cases],
                method='First paid arm return in every eligible TT957/TT969 prior point. '
                'Native control replay through the exact first award. No new learner. '
                'Hold the existing arm references after the award. Score second physical '
                'offer only. Compare TT1185 at y=-1.10 m and actual minus requested at '
                'the requested depth. Missing crossings excluded from deltas only.')
    protocol = ROOT/'protocol.json'
    if protocol.exists() and _read(protocol) != plan:
        raise ValueError('Changed commissioning inputs')
    _write(protocol, plan)
    rows = []
    start = process_time()
    for path, j, pt in cases:
        rows.append(dict(source=path, point_index=j, **replay(a, pt)))
        if len(rows)%10 == 0:
            print(len(rows), round(process_time()-start, 2), flush=True)
    tape = ROOT/'replies.json.gz'
    _write(tape, rows)
    result = summary(rows)
    _write(ROOT/'summary.json', dict(protocol=_hash(protocol), script=_hash(Path(__file__)),
           replies=_hash(tape), **result))
    print(result, round(process_time()-start, 2), flush=True)


if __name__ == '__main__':
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), native.court(ready) as (court, _), trial.course(court),
          switch.enabled(court), G.S.C.NEAR.local.partner.enabled([])):
        run(court)
