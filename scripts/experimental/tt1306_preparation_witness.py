"""Independently reissue preparation tapes and measure paddle departures."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1305_preparation_transfer as prep


ROOT = Path('artifacts/tt1306_preparation_witness')
O, S, T = prep.O, prep.S, prep.T


def reissue(arena, pt, row, trials):
    """Use recorded commands only. No optical readout or learner during replay."""
    arena.launch(pt['shot'], card=pt['card'])
    arena.partner.reset(seed=pt['card']['seed'])
    first = trials['prior']['first']
    for u in pt['actions'][:first]:
        end, cap, _ = O.advance(arena, u)
        assert not end and not cap
    state = O.save(arena)
    d = pt['placements']['delivered'][row['leg']]
    arrival = O.A.receipts.arrival(pt['events'], d)
    result = {}
    for name, trial in trials.items():
        tape = np.asarray(trial['tape'])
        assert trial['first'] == first
        assert O.branch(dict(leg=row['leg'], arrival=arrival), state, tape) == trial['verified']
        played = arena.point_placements()['delivered'][row['leg']]
        contact = played['near_contact']
        outgoing = next((e for e in arena.events if contact and contact['time'] <= e['time'] and
                         e['kind'] == 'separation' and e.get('collider') == 'learner_racket'), None)
        terminal = next((e['reason'] for e in arena.events if e['kind'] == 'point'), None)
        result[name] = dict(legal=trial['verified']['legal'], steps=len(tape),
                            contact=contact['ball'] if contact else None,
                            velocity=outgoing['velocity'] if outgoing else None, reason=terminal,
                            onset_encoder=float(np.linalg.norm(np.subtract(
                                trial['onset']['q'][:5], trials['prior']['onset']['q'][:5]))),
                            onset_reference=float(np.linalg.norm(np.subtract(
                                trial['onset']['ref'][:5], trials['prior']['onset']['ref'][:5]))))
    return result


def run(core):
    start = process_time()
    summary = prep._read(prep.ROOT/'summary.json')
    pins = prep.audit.archive.pins([Path(__file__), Path(prep.__file__), prep.PLAN, prep.ROOT/'summary.json'])
    assert summary['protocol'] == prep._hash(prep.PLAN)
    S.C.worker([core])
    arena = S.M.WORLD[0][0]
    arena.max_steps = 1000000
    outputs = []
    for row in summary['rows']:
        if not row['active']:
            continue
        witness = Path(row['witness'])
        pins[row['witness']] = prep._hash(witness)
        assert pins[row['witness']] == row['digest']
        source = Path(row['source'])
        pins[row['source']] = prep._hash(source)
        trials = prep._read(witness)['trials']
        pt = prep._read(source)['points'][row['point']]
        with T.course(arena), prep.PARTNERS[row['panel']].enabled(arena), S.C.NEAR.local.partner.enabled([]):
            result = reissue(arena, pt, row, trials)
        outputs.append({k: row[k] for k in ('panel', 'start', 'point', 'leg', 'paid', 'launch',
                                           'fast_deep', 'projected_low')} | dict(arms=result))
    ROOT.mkdir(exist_ok=True)
    prep._write(ROOT/'summary.json', dict(pins=pins, rows=outputs, cpu=process_time()-start,
        reissued=sum(len(row['arms']) for row in outputs),
        steps=sum(r['steps'] for row in outputs for r in row['arms'].values())))
    print(len(outputs), round(process_time()-start, 1), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=int, default=2)
    run(parser.parse_args().core)
