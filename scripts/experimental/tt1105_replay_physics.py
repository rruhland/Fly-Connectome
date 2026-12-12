"""A scoped TT951 training referee with rate saturation and contact continuity."""
from argparse import ArgumentParser
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1049_joint_limits as J, tt1021_unusual_referee as X
from .tt4_transfer_trial import _hash, _read, _write

P, T, C, H = J.P, J.T, J.C, J.H
ROOT = Path('artifacts/tt1105_replay_physics')
PLAN = ROOT/'protocol.json'


def table_contact(events, step):
    """For historical training only. Read events through the completed prefix."""
    current = False
    for e in events:
        if e['step'] > step:
            break
        if e['kind'] == 'bounce':
            current = (e['side'] == 1)
        elif e['kind'] == 'separation' and e['collider'] == 'table':
            current = False
    return current


@lru_cache(maxsize=2)
def compiled(touching):
    if not touching:
        return J.compiled()
    base = C.B.inject

    def inject(src):
        code = base(src)
        marker = 'bool table_contact = false, net_crossed = false, fault = false;'
        assert code.count(marker) == 1
        return code.replace(marker, 'bool table_contact = received, net_crossed = false, fault = false;')

    with patch.object(C.B, 'inject', inject):
        return J.compiled.__wrapped__()


@contextmanager
def referee(touching):
    """Run the existing TT951 or TT1035 evaluator with the supplied contact latch."""
    trial = compiled(bool(touching))
    with patch.object(C, 'compiled', lambda: trial):
        yield


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__), Path(J.__file__), Path(C.__file__), Path(C.L.F.__file__), C.L.F.CPP,
             Path(C.B.__file__), Path(P.T.__file__), Path(P.__file__), Path(T.__file__),
             Path(X.__file__), Path(X.R.__file__), T.PLAN, T.ROOT/'summary.json', J.ROOT/'limits.json',
             P.PLAN, P.OBS, P.REF, P.ROOT/'summary.json', H.PLAN, P.F.PLAN, P.F.TEST, P.F.FIXTURE,
             P.F.ROOT/'summary.json', X.PLAN, X.SUMMARY, X.PUBLIC, X.FIXTURE]
    files += [Path(b['file']) for b in _read(P.PLAN)['jobs']]
    files += [Path(b['f']) for plan in (H.PLAN, X.PLAN) for b in _read(plan)['jobs']]
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files},
        method='Test TT951, TT1049 rate saturation only, and rate saturation plus the '
        'ongoing table contact flag. Set it from prior evaluator events through the '
        'last completed prefix step. Run the original TT957 and TT969 onset drives, '
        'TT957, TT969 and TT994 +6 drives. Compare legal awards, public encoder '
        'histories up to first contact, and native separation velocity. Old discrepancy '
        'indices known. The three TT969 onset disagreements occurred while the '
        'incoming ball was still touching the table. No changes to the public player. '
        'Sensor histories after an intervention remain an independent concern.',
        gate='Require fewer label disagreements with no newly incorrect anchors, '
        'and fewer through-contact joint errors over 1e-7 rad. Report all errors. '
        'No claims about new interventions or subsequent shots.'))


def jobs():
    for b in _read(P.PLAN)['jobs']:
        pt = _read(Path(b['file']))['points'][b['point']]
        for k in b['legs']:
            yield pt, k


def origins():
    for source in _read(T.PLAN)['sources']:
        for pt in _read(Path(source))['points']:
            for k in range(len(pt['windows'])):
                yield pt, k


def from_plan(path):
    for b in _read(path)['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        for c in b['cases']:
            yield pt, c['k']


def cases(arena):
    with np.load(P.REF) as f, np.load(P.OBS) as g:
        ref, public = dict(f), dict(g)
    for k, off in enumerate((0, 6)):
        for i, (pt, leg) in enumerate(jobs()):
            args = P.restore(arena, i, k, public, ref)
            yield f'TT957+{off}', i, pt, leg, off, args
    s = _read(T.ROOT/'summary.json')
    for i, ((cut, *_), (pt, leg)) in enumerate(zip(J.contexts(s), origins(), strict=True)):
        cut.restore(arena)
        yield 'TT969+0', i, pt, leg, 0, cut.args
    for tag, cuts, path in [('TT969+6', X.R._tt991_cuts(), H.PLAN),
                            ('TT994+6', X._load_cuts(X._plan()), X.PLAN)]:
        for i, (cut, (pt, leg)) in enumerate(zip(cuts, from_plan(path), strict=True)):
            cut.restore(arena)
            yield tag, i, pt, leg, 6, cut.args


def assess(sim, args, drive, op, q, exit_velocity):
    trace = np.full((1, 120, 17), np.nan)
    call = sim.trajectories

    def logged(*a, **kwargs):
        return call(*a, traces=trace, **kwargs)

    with patch.object(sim, 'trajectories', logged), patch.object(C, 'compiled', lambda: op):
        trial = P.T.measure(sim, args, drive[None])
    pred = trace[0, :len(q), 6:11]
    joint = float(abs(pred-q).max()) if np.isfinite(pred).all() else None
    sep = trial['exit'][0]
    exit_error = None
    if exit_velocity is not None and sep[1]:
        exit_error = float(np.linalg.norm(sep[2:5]-exit_velocity))
    return dict(legal=bool(trial['legal'][0]), joint=joint, velocity=exit_error)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    t = process_time()
    a = P.F.referee()
    old, rates, both = C.compiled(), compiled(False), compiled(True)
    rows = {}
    with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(a, 1)
        for tag, i, pt, leg, off, args in cases(a):
            w = pt['windows'][leg]
            tick = w['t']+off
            h = w['ticks'][off:]
            delta = w['ticks'][off-1] if off else w['pre'][-1]
            drive = J.direct(args[0], delta, h, pt['actions'][tick:])
            touch = table_contact(pt['events'], tick)
            assert not touch or a._received_bounce
            hit = pt['placements']['delivered'][leg]['near_contact']
            n = min(len(h), 32, hit['step']-tick if hit else 32)
            assert n > 0
            q = np.array([r['q'][:5] for r in h[:n]])
            exit_velocity = next((e['velocity'] for e in pt['events'] if e['step'] >= tick and
                                  e['kind'] == 'separation' and e['collider'] == 'learner_racket'), None)
            if not hit:
                exit_velocity = None
            actual = pt['credit'][leg]['legal']
            baseline = assess(sim, args, drive, old, q, exit_velocity)
            rate = assess(sim, args, drive, rates, q, exit_velocity)
            revised = assess(sim, args, drive, both, q, exit_velocity) if touch else rate
            rows.setdefault(tag, []).append(dict(i=i, launch=pt['card']['id'], leg=leg, tick=tick,
                        native=actual, n=n, separated=exit_velocity is not None, contact=touch,
                        old=baseline, rate=rate, revised=revised))
    stats = {}
    for tag, data in rows.items():
        item = dict(n=len(data), contacts=[r['i'] for r in data if r['contact']])
        for k in ('old', 'rate', 'revised'):
            item[k] = dict(disagree=[r['i'] for r in data if r['native'] != r[k]['legal']],
                 incomplete=[r['i'] for r in data if r[k]['joint'] is None],
                 joint=[r['i'] for r in data if (r[k]['joint'] or 0.) > 1e-7],
                 velocity=[r['i'] for r in data if r['separated'] and
                           (r[k]['velocity'] is None or r[k]['velocity'] > 1e-7)])
        stats[tag] = item
        print(tag, item, flush=True)
    old_error = sum(len(v['old']['disagree']) for v in stats.values())
    new_error = sum(len(v['revised']['disagree']) for v in stats.values())
    introduced = any(set(v['revised']['disagree'])-set(v['old']['disagree']) for v in stats.values())
    fewer = sum(len(v['revised']['joint'])-len(v['old']['joint']) for v in stats.values()) < 0
    _write(ROOT/'rows.json.gz', rows)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), stats=stats, rows=_hash(ROOT/'rows.json.gz'),
             advance=new_error < old_error and not introduced and fewer, cpu=process_time()-t))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions', nargs='+', choices=('design', 'run'))
    for action in parser.parse_args().actions:
        globals()[action]()
