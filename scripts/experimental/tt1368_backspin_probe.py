"""Physical backspin feasibility on first earned TT1366 replies, separate from live games."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1181_switch_replay as replay, tt1366_spin_games as panel
from .tt4_transfer_trial import _hash, _read, _write

S = panel.S
ROOT = Path('artifacts/tt1368_backspin_probe')
base_proposals, base_evaluate = S.B.proposals, S.evaluate


def chop(p, windows, target, request):
    """Trade some forward speed for downward blade velocity inside the same limits."""
    goal = np.array(target)
    goal[3] = min(goal[3], 2.67)
    rows, drive, (_, _, _, _, quat) = base_proposals(p, windows, goal, request)
    w, x, y, z = quat.T
    normal = np.c_[2*(w*y+x*z), 2*(y*z-w*x), 1.-2*(x*x+y*y)]
    speed = (drive * normal).sum(axis=1, keepdims=True)
    tangent = S.B.unit(drive - speed*normal)
    spare = np.sqrt(np.maximum(0., (.937*S.plant.LINEAR_SPEED)**2 - speed**2))
    drive = speed*normal + spare*tangent
    return rows, drive, p.impact.solve(rows, normal, drive)


def favor_backspin(*args):
    assessed = base_evaluate(*args)
    if assessed is None:
        return None
    cost, forecast = assessed
    return cost-5.*forecast['post_component'], forecast


def summarize(rows):
    replies = [r for r in rows if 'after' in r]
    errors = np.array([r['error'] for r in replies if r['error']])
    return dict(attempts=len(rows), answers=len(replies), selected=sum(
        'post_component' in r['request']['preview'] for r in replies),
        supported=sum(bool(r['actual_proof'] or r['contact']) for r in replies),
        after_20=sum(r['after'] <= -20. for r in replies),
        before_20=sum(r['before'] <= -20. for r in replies),
        far=replay.audit.quant(r['before'] for r in replies),
        table=replay.audit.quant(r['after'] for r in replies),
        reached=len(errors), median_error=np.median(abs(errors), axis=0).tolist() if len(errors) else [])


def run(a):
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    receipt = panel.ROOT/'prior.json'
    manifest = _read(receipt)
    assert manifest['protocol'] == _hash(panel.PLAN)
    cases, pins = [], {str(receipt):_hash(receipt), str(panel.PLAN):_hash(panel.PLAN)}
    for m in (panel, S, replay, S.B, S.B.search.guard):
        f = Path(m.__file__).resolve().relative_to(Path.cwd())
        pins[str(f)] = _hash(f)
    for i, h in enumerate(manifest['files']):
        f = panel.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f) == h
        pins[str(f)] = h
        pt = next(p for p in _read(f)['points'] if len(p['placements']['delivered']) > 1)
        cases.append(pt)
    rows = {}
    for label, generator, score in [('back', base_proposals, base_evaluate), ('chop', chop, favor_backspin)]:
        with (S.enabled(a), patch.object(S, 'direction', lambda *args:'back'),
              patch.object(S.B, 'proposals', generator), patch.object(S, 'evaluate', score)):
            rows[label] = []
            for i, pt in enumerate(cases):
                row = replay.replay(a, pt)
                if row['request']['target'] != pt['placements']['requested'][1]['target']:
                    raise ValueError('Changed nominal target')
                if row['switch'] and row.get('bounce'):
                    bounce = row['bounce']['time']
                    far = next(e for e in row['events'] if e.get('collider') == 'rival_racket'
                               and e['kind'] == 'separation' and e['time'] < bounce)
                    table = next(e for e in row['events'] if e.get('collider') == 'table'
                                 and e['kind'] == 'separation' and e['time'] > bounce)
                    row.update(before=float((S.audit.frame(far['velocity']) @ far['spin'])[0]),
                               after=float((S.audit.frame(table['velocity']) @ table['spin'])[0]))
                rows[label].append(dict(game=i, **row))
        print(label, summarize(rows[label]), round(process_time()-start, 1), flush=True)
    f = ROOT/'paired.json.gz'
    _write(f, dict(pins=pins, rows=rows))
    _write(ROOT/'summary.json', dict(pairs=_hash(f), script=_hash(Path(__file__)),
        results={k:summarize(v) for k, v in rows.items()}))


if __name__ == '__main__':
    G = replay.G
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), replay.native.court(ready) as (court, _),
          replay.trial.course(court), G.S.C.NEAR.local.partner.enabled([])):
        run(court)
