"""Verify the four changes of TT1048's selected public rule with camera feedback."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1048_preparation_transfer as T
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

B, H, Y = T.B, T.H, T.H.U.Y
A, O, S = H.A.J.K.B.W.A, H.A.O, H.S
ROOT = Path('artifacts/tt1049_live_preparation')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert not s['stats']['advance'] and s['protocol'] == _hash(T.PLAN)
    rows = []
    for n, r in enumerate(s['rows']):
        prior, _, pred, _ = r['awards']
        if r['trigger'] and prior == r['paid'] and pred != prior:
            rows.append(dict(file=p['sources'][r['i']], row=n, j=r['j'], k=r['k'],
                             original=prior, predicted=pred))
    assert len(rows) == 4
    files = [Path(__file__), Path(T.__file__), Path(Y.__file__), Path(O.__file__),
             Path(Y.J.G.__file__), T.PLAN, T.ROOT/'summary.json']
    pins = dict(p['pins'])
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    _write(PLAN, dict(pins=pins, rows=rows,
        method='All four TT969 TT1048 prior-agreement triggered changes for the '
        'selected position and velocity rule. Recompute public controller from '
        'launch, make exactly one intervention on the scheduled arrival, then '
        'finish with the live prior controller. Reissue signed tape separately '
        'in native physics from the saved onset. Require exact arrival, events, '
        'duration and legal status. This is a check of changed cases only. '
        'Do not estimate net effect, promote the intervention or claim streaks.'))


def correction(agent, x, q, prev, ref):
    """Produce the one selected position and velocity intervention."""
    body = T.E.Body.body(q, prev, ref)
    target = agent.bank.predict(x, body)
    prior, rates = agent.base(x, body)
    return agent.edit((target-prior)[:10], rates)


def live(m, agent, active, case):
    game = _read(Path(case['file']))
    pt = game['points'][case['j']]
    k = case['k']
    w = pt['windows'][k]
    mem = Y.G.Memory('carry', game['start'])
    for p in game['points'][:case['j']]:
        for c in p['credit']:
            mem.update(c['eligibility'], c['legal'])
    player = Y.Player(m, mem)
    a, (wide, rig, stride, lo, hi) = S.M.WORLD[0]
    a.launch(pt['shot'], card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig, a.control_dt, False, wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    history, tape = [], []
    for t in range(w['t']+170):
        j = t-w['t']
        q = a.joints.copy()
        _, x, _, _, _ = eye.step(t, wide, q)
        if j == 0:
            assert player.active is None and active(x)
            assert list(player.history) == w['pre'] and digest_json(mem.state()) == w['memory']
            assert x.tolist() == w['ticks'][0]['x'] and q.tolist() == w['ticks'][0]['q']
            assert ref.tolist() == w['ticks'][0]['ref']
            state = O.save(a)
            delta = correction(agent, x, q, player.past, ref)
        u = player.command(x, q, ref, stride, lo, hi)
        if j <= 0:
            assert u.tolist() == pt['actions'][t], (t, j)
        if 0 <= j < len(delta):
            assert player.active['start'] == w['t']
            u = u.copy()
            u[:5] = np.clip(u[:5]+delta[j], -.8, .8)
        if j >= 0:
            history.append(dict(x=x.tolist() if x is not None else None, q=q.tolist(), ref=ref.tolist()))
            tape.append(u.tolist())
        end, cap, info = O.advance(a, u)
        assert not cap
        ref = np.clip(ref+stride*u, lo, hi)
        sides = [int(e['side']) for e in info['events'] if e['kind'] == 'legal_return']
        player.hear(sides)
        if end or (j >= 0 and 1 in sides):
            break
    offer = O.rally_outcomes(a.events)[k]
    assert offer['reward'] is not None and len(tape) > 6
    expected = (offer['legal'], len(tape), digest_json(a.events))
    receipt = A.receipts.arrival(pt['events'], pt['placements']['delivered'][k])
    verified = O.branch(dict(leg=k, arrival=receipt), state, np.asarray(tape))
    assert (verified['legal'], verified['ticks'], verified['events']) == expected
    return dict(history=history, tape=tape, verified=verified, delta=delta.tolist())


def run():
    plan = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in plan['pins'].items())
    S.C.worker([1])
    arena = S.M.WORLD[0][0]
    arena.max_steps = 1000000
    prior, agent, active = B.motor('prior'), T.controller(), T.trigger()
    rows = []
    for case in plan['rows']:
        f = ROOT/f"case-{case['row']:03}.json.gz"
        if not f.exists():
            start = process_time()
            with B.course(arena), S.C.NEAR.local.partner.enabled([]):
                result = live(prior, agent, active, case)
            _write(f, dict(protocol=_hash(PLAN), case=case, cpu=process_time()-start, **result))
        data = _read(f)
        assert data['protocol'] == _hash(PLAN) and data['case'] == case
        assert digest_json(data['tape']) == data['verified']['commands']
        row = dict(**case, live=data['verified']['legal'], cpu=data['cpu'], digest=_hash(f))
        rows.append(row)
        print(row, flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), rows=rows,
        confirmed=sum(r['predicted'] == r['live'] for r in rows), cpu=sum(r['cpu'] for r in rows)))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('actions', nargs='+', choices=('design', 'run'))
    for action in parser.parse_args().actions:
        globals()[action]()
