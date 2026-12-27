"""CL1829. Reconstruct the exact paired next offers from the historical archives."""
import json
from pathlib import Path
import sys

from . import rally_advance_native as study
from .rally_advance_native import digest, pins, read, cpu

ROOT = Path('artifacts/cl1829_reply_effect')
PLAN = ROOT/'PROTOCOL.md'
DETAIL = study.ROOT/'placement.json'
CUTS = ROOT/'cuts.npz'
REPORT = ROOT/'cuts.json'
KEYS = ('fixed', 'raw')


def pairs(files):
    data = json.loads(DETAIL.read_bytes())
    files.update((PLAN, DETAIL, Path(__file__), *map(Path, data['pins'])))
    assert all(digest(k) == v for k, v in data['pins'].items())
    for r in data['rows']:
        if r['role'] != 'raw' or 'next_won' not in r:
            continue
        i, j = r['i'], r['leg']+1
        inputs = (study.reference.path('fixed', i), study.ROOT/f'raw-{i}.json.gz')
        files.update(inputs)
        for role, game in zip(KEYS, (read(inputs[0])['game'], read(inputs[1]))):
            point, = game['points']
            request = game['requests'][j]
            rev = request['revision']
            assert rev['length'] > 4 and not rev.get('advance') and not rev['changed']
            assert point['placements']['delivered'][j]['near_landed'] == r['next_won'][role == 'fixed']
            at = request['tick']-rev['effort']['lead']
            assert rev['effort']['packet'] == point['obs'][at][1]
            yield i, j, role, r['cause'], at, point, request


def capture():
    import numpy as np
    from unittest.mock import patch
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from . import intercept_games as motor

    assert not CUTS.exists() and not REPORT.exists()
    files = {Path(m.__file__) for m in (w, w.W, far, long, long.P.cache, long.P.V, w.G.S.C.speed)}
    records = read(study.OUT)
    stock = motor.game.game.cap.opening
    rows = []
    with (stock.live.base.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(records['ready']) as (a, _), patch.object(w.N, 'S', far),
          w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        body = long.P.T.motor('prior')
        for i, j, role, cause, at, point, request in pairs(files):
            a.launch(point['shot'], card=point['card'])
            a.partner.reset(seed=point['card']['seed'])
            with w.W.contact_observer(a, []):
                for k, u in enumerate(np.array(point['actions'][:at])):
                    prev = a.joints.copy()
                    np.testing.assert_array_equal(prev[:5], point['obs'][k][2])
                    _, _, end, cap, _ = a.exchange(u, w.W.motor.MP.FAR_COMMAND)
                    assert not cap and not end
            q = a.joints.copy()
            ref = a.data.ctrl[a._arm_ids[1][2]].copy()
            np.testing.assert_array_equal(q[:5], point['obs'][at][2])
            np.testing.assert_allclose(ref[:5], point['obs'][at][3], atol=1e-10, rtol=0)
            args = (np.zeros_like(body.actor.gain), q, prev, ref, body.limits[0])
            cut = long.P.cache._Cut.capture(a, args)
            assert not cut.received and not long.P.V.table_contact(point['events'], at)
            assert w.digest_json(a.events) == w.digest_json(point["events"][:len(a.events)]), (a.events[-1],point["events"][len(a.events)-1])
            rows.append(dict(i=i, j=j, role=role, at=at, state=cut.state, q=q, prev=prev, ref=ref))
            print(i, role, at, round(cpu(), 2), flush=True)
    assert len(rows) == 18
    np.savez_compressed(CUTS, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(CUTS)
    REPORT.write_text(json.dumps(dict(pins=pins(files), cpu=cpu()))+'\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    capture()
