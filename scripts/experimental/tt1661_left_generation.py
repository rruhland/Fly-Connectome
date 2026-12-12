"""Probe sector-targeted generation on the exact TT1366 launch 12319 prefix."""

from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import tt1660_left_wing as pilot
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1661_left_generation')


def augment(ordinary, sector, leg, counts):
    def choose(p, target, position, velocity, now, short_ball):
        stroke, preview = ordinary(p, target, position, velocity, now, short_ball)
        request = p.requests[-1]
        if request['leg'] != leg or target[0] > -pilot.audit.WIDE:
            return stroke, preview
        counts['attempted'] += 1
        alternative, note = sector(p, target, position, velocity, now, short_ball)
        counts['sector_candidates'] += note.get('extreme_candidates', 0)
        proof = note.get('reach_certificate') or {}
        if alternative is None or not note.get('extreme') or proof['state'][1] > -pilot.audit.WIDE:
            return stroke, preview
        counts['selected'] += 1
        return alternative, dict(note, left_wing_certificate=proof, previous_brush_preview=preview)
    return choose


def run():
    start = process_time()
    report = _read(pilot.ROOT / 'summary.json')
    pairs = pilot.ROOT / 'paired.json.gz'
    if _hash(pairs) != report['pairs'] or not report['complete']:
        raise ValueError('Need completed TT1660 paired archive')
    case = next(r for r in _read(pairs)['rows'] if r['case']['launch'] == 12319 and r['case']['leg'] == 2)
    source = Path(case['case']['source'])
    if case['selected_left'] or _hash(source) != case['case']['sha256']:
        raise ValueError('Need the original matched request without a signed brush candidate')
    pt = _read(source)['points'][case['case']['point']]
    counts = Counter()
    spin, paired, W = pilot.spin, pilot.paired, pilot.W
    choose = augment(spin.choose, pilot.wings.choose, case['case']['leg'], counts)
    ready = _read(paired.G.S.C.NEAR.source.PLAN)['ready']
    with (paired.G.S.C.speed.fast_court(), W.court(ready) as (a, clearance),
          paired.R.N.T.course(a), paired.G.S.C.NEAR.local.partner.enabled([]),
          patch.object(spin, 'choose', choose), spin.enabled(a)):
        a.max_steps = 1000000
        current = pilot.reissue(a, clearance, pt, case['case']['leg'], spin.evaluate)
    base = case['roles']['ordinary']
    if any(base[k] != current[k] for k in ('prefix', 'actions', 'prefix_controls')):
        raise ValueError('Changed physical prefix')
    selected = bool(current['request'].get('preview', {}).get('left_wing_certificate'))
    if not selected and any(digest_json(base[k]) != digest_json(current[k])
                            for k in ('request', 'events', 'native', 'reply')):
        raise ValueError('Unselected fallback changed')
    ROOT.mkdir(exist_ok=True)
    f = ROOT / 'receipt.json.gz'
    paths = [Path(__file__), Path(pilot.__file__), Path(pilot.wings.__file__), source, pairs,
             pilot.PLAN, pilot.ROOT / 'summary.json']
    _write(f, dict(case=case['case'], baseline=base, targeted=current, selected=selected, counts=dict(counts),
                   pins={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in paths},
                   cpu_s=process_time()-start))
    reply = current['reply']
    print(dict(counts), selected, bool(reply), reply and reply['timed_left'], flush=True)


if __name__ == '__main__':
    run()
