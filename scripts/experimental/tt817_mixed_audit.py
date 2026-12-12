"""Reissue TT817's signed controls and measure its actual inbound native flights."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt286_expanded_flight_audit as flight
from . import tt462_streak_witness as witness
from . import tt817_mixed_practice as pilot
from .tt4_transfer_trial import _hash, _read, _write


def replay(court, cad, point):
    trace = None
    launch = court.launch

    def observe(*args, **kwargs):
        nonlocal trace
        launch(*args, **kwargs)
        trace = flight.active.Trace(court)
        court._contacts = trace.capture

    try:
        with (patch.object(court, '_contacts', court._contacts), patch.object(court, 'launch', observe),
              patch.object(witness.motor, 'draw', pilot.draw)):
            native = witness.replay_point(court, cad, point, 'TT817')
    finally:
        court._cad_reader = None
    if not native['clearance']['clear'] or native['clearance']['penetration_samples']:
        raise ValueError('A signed-control replay had a native CAD intrusion')

    receipts = []
    for delivery in point['placements']['delivered']:
        leg = delivery['leg']
        req = point['placements']['requested'][leg]
        if 'portfolio' in req and (req['selected_index'] is None or req['commit_time_s'] >= delivery['far_contact']['time']):
            raise ValueError('Broader reply lacked a valid precontact commitment')
        path = flight.timed_path(trace, delivery, point['events'])
        crossings = pilot.OP.atlas().scan(path)
        high = [r for r in crossings if r['state'][3] >= 1.25]
        first = min(high, key=lambda item: item['state'][0]) if high else None
        hit = delivery['near_contact']
        receipts.append(dict(leg=leg, choice=req.get('selected_sector'), legal=delivery['near_landed'],
                             contact=hit and hit['ball'], high_patch=first,
                             independent_cells=[r['cell'] for r in crossings],
                             max_z_before_touch_m=float(path[:, 3].max()) if len(path) else None))
    return dict(native=native, receipts=receipts)


def run(core):
    from os import sched_setaffinity

    plan = pilot.seal()
    sched_setaffinity(0, {core})
    S = pilot.learner.S
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    files = []
    with (S.C.speed.fast_court(), witness.court(ready) as (court, cad),
          S.C.NEAR.local.partner.enabled([]), pilot.broadened(court),
          patch.object(S.M.C.core, 'draw', pilot.draw)):
        court.max_steps = 1_000_000
        for i, assignment in enumerate(plan['cases']):
            source = pilot.record_path(i)
            if not source.exists():
                break
            out = pilot.ROOT/f'replay-{i:02}.json.gz'
            pins = dict(source=_hash(source), protocol=_hash(pilot.PLAN), auditor=_hash(Path(__file__)))
            if out.exists():
                if _read(out)['pins'] != pins:
                    raise ValueError('A saved signed-control replay has a different input')
            else:
                point = _read(source)['point']
                if point['card'] != assignment['card'] or point['shot'] != assignment['shot']:
                    raise ValueError('Replay does not use the historical assignment')
                result = replay(court, cad, point)
                _write(out, dict(result, pins=pins))
                print(i, point['card']['id'], result['native']['stats']['near'],
                      sum(r['high_patch'] is not None for r in result['receipts']), flush=True)
            files.append(out)
    records = [_read(f) for f in files]
    high = [dict(id=r['native']['id'], **q) for r in records for q in r['receipts'] if q['high_patch'] is not None]
    live = _read(pilot.ROOT/'summary.json')
    if len(records) == live['completed']:
        expected = live['practice']
        assert sum(r['native']['stats']['near'] for r in records) == expected['legal']
        assert sum(r['native']['stats']['far'] for r in records) == expected['deliveries']
        assert sum(r['native']['stats']['answered'] for r in records) == expected['answered']
    historical = _read(pilot.mixed.tape('frozen'))
    old_rows = [(r['shot']['id'], r, False) for r in historical['rows']]
    old = pilot.summarize(old_rows, pilot.coverage.calibration())
    penetration = sum(r['native']['clearance']['penetration_samples'] for r in records)
    grades = [r['native']['stats'] for r in records]
    _write(pilot.ROOT/'native-audit.json', dict(files={str(f): _hash(f) for f in files},
        tt352_frozen_source=_hash(pilot.mixed.tape('frozen')), tt352_frozen_contact_comparator=old,
        completed=len(records), high_patch=high, independent_depth_cells=len({tuple(cell) for d in records
            for r in d['receipts'] for cell in r['independent_cells']}),
        terminals=dict(Counter(r['reason'] for r in grades)), no_delivery=sum(not r['opening_delivered'] for r in grades),
        no_legal_serve=sum(not r['legal_serve'] for r in grades), paid=sum(r['near'] for r in grades),
        replies=sum(r['answered'] for r in grades), penetration=penetration,
        samples=sum(r['native']['clearance']['native_steps_and_final'] for r in records),
        replay_cpu_s=sum(r['native']['court_reissue_cpu_s'] for r in records)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=int, default=0)
    run(parser.parse_args().core)
