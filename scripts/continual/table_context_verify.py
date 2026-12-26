"""CL1623. Independent native reissue of the crossed commands, without a camera or player."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import table_context_score as score
from .table_context import PANELS, ROOT, cpu, scoring


def check(a, witness, point, row, result):
    card = row['card']
    other = row['cross']
    a.launch(point['shot'], card=card)
    a.partner.reset(seed=card['seed'])
    assert other['zero_fill'] == max(0, len(other['q'])-len(other['actions']))
    steps = len(other['q'])
    contacts = []
    with witness.W.contact_observer(a, contacts):
        for t in range(steps):
            u = np.asarray(other['actions'][t]) if t<len(other['actions']) else np.zeros(6)
            assert max(abs(u))<=.8 and u[5]==0
            assert a.joints[:5].tolist() == other['q'][t]
            _, _, finished, limit, _ = a.exchange(u, witness.W.motor.MP.FAR_COMMAND)
            assert not limit and (not finished or t==steps-1)
    events = witness.digest_json(a.events)
    assert events == other['verified'] == witness.digest_json(other['events'])
    assert len(contacts) == sum(e['kind']=='contact' for e in a.events)
    assert all((c['side']==-1)==(c['player']==witness.W.CARRIAGE) for c in contacts)
    placements = a.point_placements()['delivered']
    assert len(placements)==2 and placements[0]['near_landed']
    assert placements[1]['near_landed']==result['new_legal']==(not finished)
    assert (placements[1]['near_contact'] is not None)==result['new_hit']
    return dict(id=card['id'], shift=row['shift'], steps=steps, contacts=len(contacts),
                events=events, near_landed=result['new_legal'], near_contact=result['new_hit'])


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as rival
    from scripts.experimental.tt4_transfer_trial import _read
    from . import offer_capture as capture

    stock = capture.game.cap.opening
    stand = stock.live.base.stand
    plan = w.G.S.C.NEAR.source.PLAN
    archive, report = ROOT/'trials.json.gz', ROOT/'results.json'
    files = {Path(__file__), plan, archive, report, *PANELS.values()}
    files.update(Path(m.__file__) for m in (w, w.W, w.N, rival, w.G.S.C.speed, stand, stock, capture))
    rows = score.load(archive)['rows']
    outcomes = [r for g in _read(report)['groups'] for r in g['cases']]
    games = {k:_read(f)['games'] for k,f in PANELS.items()}
    checked = []
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N, 'S', rival), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        for row, result in zip(rows, outcomes, strict=True):
            if 'cross' not in row:
                continue
            if cpu()>56:
                break
            point, = games[row['panel']][row['i']]['points']
            checked.append(check(a, w, point, row, result))
            print(len(checked), cpu(), flush=True)
    pins = {str(p.resolve().relative_to(Path.cwd())):scoring.digest(p) for p in files}
    data = dict(checked=checked, cpu=cpu(), pins=pins)
    (ROOT/'verification.json').write_text(json.dumps(data, indent=2)+'\n')


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run()
