"""Check paired physical replies on archived misses, keeping the near tape fixed."""
from contextlib import nullcontext
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1188_switch_witness as R, tt1365_reactive_spin as spin, tt1390_chop_change as chop
from . import tt1520_low_defense as fix, tt1185_switch_audit as changes
from . import tt478_short_footwork as old
from .tt4_transfer_trial import _read, _hash, _write
from .tt19_view_full_game import digest_json

G, W = R.G, R.W
ROOT = Path('artifacts/tt1521_replies')


def play(a, cad, pt):
    a.launch(pt['shot'], card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    W.guarded(a, cad)
    contacts = []
    with W.contact_observer(a, contacts):
        for i, u in enumerate(pt['actions'] + [[0.]*6]*90, 1):
            _, _, end, cap, _ = a.exchange(np.asarray(u), W.motor.MP.FAR_COMMAND)
            assert not cap
            if end:
                break
    assert end
    W.verify_clearance(a)
    assert not a.clearance_result()['penetration_samples']
    assert len(contacts) == sum(e['kind']=='contact' for e in a.events)
    assert all((v['side']==-1)==(v['player']==W.CARRIAGE) for v in contacts)
    events, placements = list(a.events), a.point_placements()
    stats = W.native_stats(events)
    return dict(events=events, placements=placements, controls=i, contacts=contacts,
                stats=stats, clearance=a.clearance_result())


def check(a, cad, pt):
    before = play(a, cad, pt)
    for key in ('events', 'placements'):
        assert digest_json(before[key]) == digest_json(pt[key])
    with fix.enabled():
        after = play(a, cad, pt)
    paid = [i for i,e in enumerate(pt['events']) if e['kind']=='legal_return' and e['side']==1]
    assert len(paid)>1
    k = paid[-1]+1
    assert digest_json(before['events'][:k]) == digest_json(after['events'][:k])
    same = all(digest_json(before[key]) == digest_json(after[key]) for key in ('events','placements'))
    assert before['controls'] == len(pt['actions']) <= after['controls']
    result = dict(launch=pt['card']['id'], before=before['stats'], after=after, exact=same,
                  through_award=k, transitions=list(changes.offers(after)))
    if after['stats']['answered'] > before['stats']['answered']:
        sep = next(e for e in after['events'][k:] if e.get('collider')=='rival_racket'
                   and e['kind']=='separation')
        path = a.partner.flight.outgoing(*(sep[s] for s in ('ball','velocity','spin')), -1.86)
        result['actual_patch'] = a.partner.atlas.screen(path, timing=True)
        assert result['actual_patch'] and after['stats']['near']==before['stats']['near']
    return result


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    rows = []
    files = [Path(__file__), Path(fix.__file__), Path(fix.D.__file__)]
    with G.S.C.speed.fast_court(), W.court(ready) as (a, cad):
        a.max_steps = 1000000
        for panel, index, partner in [('tt1451_sweep_games',1,spin), ('tt1391_chop_games',11,chop),
                                      ('tt1451_sweep_games',0,spin), ('tt1366_spin_games',11,spin),
                                      ('tt478_short_footwork',0,None)]:
            if partner:
                src = ROOT.parent/panel/f'prior-{index:02}.json.gz'
                pt = _read(src)['points'][0]
            else:
                src = ROOT.parent/panel/'development.json.gz'
                pt = _read(src)['rows'][index]['new_point']
            files.append(src)
            with (R.N.T.course(a) if partner else nullcontext(),
                  partner.enabled(a) if partner else nullcontext(),
                  G.S.C.NEAR.local.partner.enabled([]) if partner else old.enabled([])):
                row = check(a, cad, pt)
            rows.append(dict(source=str(src), **row))
            print(panel,row['launch'],row['exact'],row['before']['answered'],
                  row['after']['stats']['answered'],[r['n'] for r in row['transitions']],
                  round(process_time()-start,1), flush=True)
            _write(ROOT/'replay.json.gz', dict(rows=rows, pins={
                str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    run()
