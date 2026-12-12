"""Transfer the TT1047 public preparation to full TT969 histories at onset."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import tt1047_early_posture as E, tt1046_clock_support as F
from . import tt1020_referee_cache as cache, tt969_mixed_offset as B
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1048_preparation_transfer')
PLAN = ROOT/'protocol.json'
POLICY = E.ROOT/'summary.json'
SUPPORT = F.ROOT/'summary.json'
DATA = F.source.ROOT/'observations.json.gz'
H = E.H


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    assert _read(POLICY)['stats']['advance']
    p = _read(E.PLAN)
    files = [Path(__file__), Path(F.__file__), Path(cache.__file__), Path(B.__file__),
             E.PLAN, POLICY, SUPPORT, DATA, B.ROOT/'prior.json']
    sources = []
    for i, h in enumerate(_read(B.ROOT/'prior.json')['files']):
        path = B.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(path) == h
        sources.append(str(path))
        files.append(path)
    pins = dict(p['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    _write(PLAN, dict(pins=pins, sources=sources, roles=['original', *E.DIRECT],
        method='TT1047 selected position and velocity on the earlier TT957 +6 unusual '
        'cohort. Keep the identical bank and inverse. Restore native court prefixes '
        'for all 142 TT969 prior responses. Use TT1046 position novelty at onset as '
        'the public trigger. Score a separate unconditional intervention on all '
        'approaches, and report the earlier +6 novelty subset only for diagnosis. '
        'Reissue the same historical drive after +6 with encoder feedback, leaving '
        'changed camera observations and subsequent offers for an actual live test.',
        gate='Require >=97 percent agreement on unchanged drives. Count changes on '
        'agreements only. For live use require >=3 net gains and <=2 losses with '
        'the public trigger, no lost opening and more legal than position only. '
        'All historical camera and award logs previously inspected. No fitting.'))


def trigger():
    bank = np.array([v['0'][1:3] for v in _read(DATA)['base']])
    threshold = _read(SUPPORT)['thresholds']['position_at_onset']
    tree = cKDTree(bank)

    def active(x):
        sight = H.U.H.view(x)
        if sight is None:
            return False
        d = tree.query(sight[1:3]/H.U.R.SCALE[1:3], k=5)[0][-1]
        return bool(d > threshold)
    return active


def controller():
    with np.load(E.P.OBS) as public:
        held = set(public['launch'])
    agent = E.Preparation(E.Bank(held))
    assert len(agent.bank.keys) == _read(POLICY)['training']
    return agent


def make_cuts(i, src, a):
    """Capture every original beginning with its own current and previous encoders."""
    path = ROOT/f'cuts-{i:02}.npz'
    if path.exists():
        with np.load(path) as f:
            assert f['protocol'].item() == _hash(PLAN)
        return
    start = process_time()
    states, flags = [], []
    for pt in _read(Path(src))['points']:
        tick = 0
        for w in pt['windows']:
            cache._replay(a, pt, tick, w['t'], H.A.O.advance)
            tick = w['t']
            np.testing.assert_array_equal(a.joints, w['ticks'][0]['q'])
            c = cache._Cut.capture(a, ())
            states.append(c.state)
            flags.append(c.received)
    np.savez_compressed(path, protocol=_hash(PLAN), state=states, bounce=flags, cpu=process_time()-start)
    print('game', i, len(states), round(process_time()-start, 1), flush=True)


def offers(agent, s):
    return agent.offers(s[1, :6], s[1, 6:12], s[0, 6:12], s[1, 12:])[:len(E.DIRECT)]


def assemble(p):
    active = trigger()
    agent = controller()
    with np.load(E.P.F.TRAIN) as training:
        train = set(training['launch'])
    rows, changes, windows = [], [], []
    logged = iter(_read(DATA)['mixed'])
    cutoff = _read(SUPPORT)['thresholds']['all']
    for i, src in enumerate(p['sources']):
        for j, pt in enumerate(_read(Path(src))['points']):
            assert pt['card']['id'] not in train
            for k, w in enumerate(pt['windows']):
                old = next(logged)
                assert [old['launch'], old['leg']] == [pt['card']['id'], k]
                r, prev = w['ticks'][0], w['pre'][-1]
                s = np.stack([np.r_[v['x'] if v['x'] is not None else np.full(6, np.nan),
                                    v['q'], v['ref']] for v in (prev, r)])
                changes.append(offers(agent, s))
                windows.append((s, w, pt['actions']))
                rows.append(dict(i=i, j=j, k=k, launch=old['launch'], paid=old['paid'],
                                 opening=not (k+pt['opening_count']), trigger=active(r['x']),
                                 unusual=old['6-6'] > cutoff))
    assert len(rows) == 142 and next(logged, None) is None
    assert sum(r['trigger'] for r in rows) == 44 and sum(r['unusual'] for r in rows) == 53
    return rows, windows, changes, agent.m


def evaluate(a, p, rows, windows, edits, m):
    cuts, cpu, hashes = [], 0., {}
    for i in range(len(p['sources'])):
        src = ROOT/f'cuts-{i:02}.npz'
        hashes[src.name] = _hash(src)
        with np.load(src) as f:
            assert f['protocol'].item() == _hash(PLAN)
            cpu += float(f['cpu'])
            cuts.extend(zip(f['state'], f['bounce'], strict=True))
    env = cache._env(a)
    for (state, bounce), (s, w, tape), edit, r in zip(cuts, windows, edits, rows, strict=True):
        args = (m.actor.gain, s[1, 6:12], s[0, 6:12], s[1, 12:], m.limits[0])
        cut = cache._Cut(state, bounce, args)
        drive = H.drive(m, w['pre'][-1:]+w['ticks'], 1, tape[w['t']:])
        y = cache._score(a, env, cut, E.apply(drive, edit))[0]
        r['awards'] = y.tolist()
    return cpu, hashes


def report(rows):
    y = np.array([r['awards'] for r in rows], bool)
    fields = {k: np.array([r[k] for r in rows]) for k in ('paid','trigger','unusual','opening')}
    paid = fields['paid']
    match = paid == y[:, 0]
    stats = {}
    for tag, subset in [('all', match), ('trigger', match & fields['trigger']),
                        ('unusual', match & fields['unusual'])]:
        a = y[subset]
        won = paid[subset, None]
        stats[tag] = dict(n=len(a), legal=a.sum(0).tolist(), saved=(a & ~won).sum(0).tolist(),
                          lost=(~a & won).sum(0).tolist(),
                          opening=(~a & won & fields['opening'][subset, None]).sum(0).tolist())
    r = stats['trigger']
    stats['disagree'] = np.flatnonzero(~match).tolist()
    stats['advance'] = bool(match.mean() >= .97 and r['saved'][2]-r['lost'][2] >= 3 and
                            r['lost'][2] <= 2 and not r['opening'][2] and r['legal'][2] > r['legal'][1])
    return stats


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    a = E.P.F.referee()
    with H.U.Y.course(a), H.S.C.NEAR.local.partner.enabled([]):
        for i, src in enumerate(p['sources']):
            make_cuts(i, src, a)
        t = process_time()
        rows, windows, changes, m = assemble(p)
        cpu, hashes = evaluate(a, p, rows, windows, changes, m)
    stats = report(rows)
    print(stats, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), files=hashes,
                rows=rows, stats=stats, prefix_cpu=cpu, score_cpu=process_time()-t))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions', nargs='+', choices=('design', 'run'))
    for action in parser.parse_args().actions:
        globals()[action]()
