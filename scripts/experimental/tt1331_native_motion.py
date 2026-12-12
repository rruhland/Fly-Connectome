"""Verify TT1330 from the same public prefix with native body feedback and reissued rates."""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1330_left_motion as motion
from .tt4_transfer_trial import _read, _write, _hash

L, P = motion.left, motion.old
R, T, S = P.R, P.T, P.S
O = R.O
ROOT = Path('artifacts/tt1331_native_motion')
PLAN = ROOT/'protocol.json'


def cases():
    data = _read(L.ROOT/'summary.json')['rows']
    other = _read(P.ROOT/'summary.json')['rows']
    report = _read(motion.ROOT/'summary.json')
    assert report['model'] == _hash(motion.MODEL)
    groups = dict(train=data[:motion.TRAIN], held=data[motion.TRAIN:], transfer=other)
    for group, rows in groups.items():
        for r, v in zip(rows, report['records'][group], strict=True):
            assert r['launch'] == v['launch'] and v['legal'][0] == r['paid']
            if v['probed']:
                yield r, v


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    motion.check()
    files = [Path(__file__), Path(motion.__file__), Path(R.__file__), Path(O.__file__),
             motion.PLAN, motion.MODEL, motion.ROOT/'summary.json']
    files += [Path(r['f']) for r, _ in cases()]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN, dict(pins=pins, method='Replay all 25 TT1330 probes in historical order, '
        'including training, unchanged faults and stress tests with the protection disabled. '
        'Reissue original commands to +6, regenerate vision through that control, and require '
        'the optical and body inputs to match. Only live joint feedback after the +6 decision. '
        'Compare original and new movements with independent reissue of signed tapes. '
        'Verify identical awards, incoming deliveries, contact separation velocity when '
        'available, and all events on reissue. No streaks or subsequent partner claims.'))


def native(a, m, r, result, params):
    pt = _read(Path(r['f']))['points'][r['j']]
    k = r['k']
    w = pt['windows'][k]
    first = w['t'] + 6
    partner = L.audit.pilot.S if r['panel'] == 1301 else (
        P.F.N.S if r['panel'] == 1255 else P.PANELS[r['panel']].S)
    wide, rig, stride, lo, hi = S.M.WORLD[0][1]
    d = pt['placements']['delivered'][k]
    case = dict(leg=k, arrival=O.A.receipts.arrival(pt['events'], d))
    with (T.course(a), partner.enabled(a), P.F.guard.enabled(a) if r['panel'] == 1255 else nullcontext(),
          S.C.NEAR.local.partner.enabled([])):
        saved, vision, cam, ref, pre = R.setup(a, pt, w, 6)
        eye = O.A.roi.observer(rig, a.control_dt, False, wide)
        eye.base, eye.camera.prior = vision, cam
        prev = np.array(pre[-1]['q'])
        _, x, *_ = eye.step(first, wide, a.joints.copy())
        assert pre[-6:] == w['ticks'][:6] and r['onset'] == pre[-6]['x']
        assert r['x'] == x.tolist() and r['q'] == a.joints.tolist() and r['ref'] == ref.tolist()
        sight = motion.cue(x)
        assert motion.eligible(r['onset'], sight, False)
        assert motion.eligible(r['onset'], sight) == result['active']
        drive = motion.readout(params, sight)
        prior = O.branch(case, saved, np.array(pt['actions'][first:first+170]))
        assert prior['legal'] == r['paid']
        O.load(a, saved)
        packets, tape = [], []
        for j in range(170):
            u = np.zeros(6)
            if j < len(drive):
                q = a.joints.copy()
                packets.append(dict(q=q.tolist(), ref=ref.tolist()))
                u = m.actor.act('optical', drive[j], q, prev, ref, m.limits)
                prev = q
            tape.append(u.tolist())
            end, cap, info = O.advance(a, u)
            assert not cap
            ref = np.clip(ref + stride*u, lo, hi)
            if end or any(e['kind'] == 'legal_return' and e['side'] == 1 for e in info['events']):
                break
        expected = R.digest_json(a.events)
        reissued = O.branch(case, saved, np.array(tape))
        assert reissued['ticks'] == len(tape) and reissued['events'] == expected
        assert reissued['commands'] == R.digest_json(tape)
        assert reissued['legal'] == result['legal'][-1]
        exit_velocity = next((e['velocity'] for e in a.events if e['step'] >= first
                              and e['kind'] == 'separation' and e.get('collider') == 'learner_racket'), None)
        if result['velocity'] is not None:
            np.testing.assert_allclose(exit_velocity, result['velocity'], rtol=0., atol=1.e-7)
        else:
            assert exit_velocity is None
        return dict(prior=prior, reissued=reissued, prev=r['prev'], sight=x.tolist(),
                    packets=packets, tape=tape, velocity=exit_velocity)


def run():
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    motion.check()
    S.C.worker([3])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    model = _read(motion.MODEL)['params']
    reports = []
    for i, (r, result) in enumerate(cases()):
        f = ROOT/f'case-{i:02}.json.gz'
        if not f.exists():
            t = process_time()
            trial = native(a, m, r, result, model)
            _write(f, dict(protocol=_hash(PLAN), index=i, cpu=process_time()-t, **trial))
        v = _read(f)
        assert v['protocol'] == _hash(PLAN) and v['index'] == i
        reports.append(dict(i=i, digest=_hash(f), launch=r['launch'], panel=r['panel'],
                            active=result['active'], group=result['group'], prior=v['prior']['legal'],
                            movement=v['reissued']['legal'], steps=len(v['tape'])))
        print(i, r['launch'], result['active'], r['paid'], v['reissued']['legal'],
              round(process_time(), 1), flush=True)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), rows=reports, cpu=process_time()))


if __name__ == '__main__':
    for action in sys.argv[1:]:
        globals()[action]()
