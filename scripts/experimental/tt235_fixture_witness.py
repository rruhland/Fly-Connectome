"""Independently replay any actual fixture fault in the complete paired course."""

from . import tt235_public_early_rallies as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt37_joint_report import replay_case


OUT = course.ROOT / 'fixture-witnesses.json'


def check():
    course.STATION.nice_required()
    d = _read(course.O)
    if not d['complete'] or d['protocol'] != _hash(course.P):
        raise ValueError('Use only the complete assigned actual game archive')
    physics = _read(course.STATION.PLAN)
    rows = []
    with course.STATION.station(physics, 'center', cameras=False):
        for g in d['pairs']:
            for arm, r in g['arms'].items():
                event = r['events'][-1]
                if event.get('reason') != 'fixture_contact':
                    continue
                proof = replay_case(physics['ready']['center'], 'random', g['card'], r)
                if proof['event_sha256'] != digest_json(r['events']):
                    raise ValueError('Actual fixture fault failed native reexecution')
                rows.append(dict(card=g['card'], arm=arm, recorded_fault=event, proof=proof))
    _write(OUT, dict(tape=_hash(course.O), fixtures=rows, no_new_points=True))
    print('TT235 exact full fixture losses', [(x['card']['id'], x['arm']) for x in rows], flush=True)


if __name__ == '__main__':
    check()
