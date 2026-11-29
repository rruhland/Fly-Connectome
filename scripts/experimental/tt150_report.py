"""Audit the saved TT150 receipts without taking a physical step.

The historical transfer recorder compared live tuple-valued event fields with
JSON lists. Preserve that receipt and recompute incoming equality on its saved,
canonical JSON values. This changes no action, outcome, or selected case.
"""
import argparse
from ast import literal_eval
import hashlib
from pathlib import Path
import shutil

import numpy as np

from .tt150_paid_center import ROOT, read, write


ALIASES = {
    Path('artifacts/tt42/learning.json.gz'): Path('artifacts/tt42/learning-48.json.gz'),
    Path('artifacts/tt111_fresh_continuation/live-192.json.gz'):
        Path('artifacts/tt111_fresh_continuation/live.json.gz'),
}


def restore_aliases():
    """Restore only exact archived-byte aliases used by the frozen protocols."""
    plan = read(ROOT/'corpus-expanded.protocol.json')[0]
    pins = {Path(r['source']): r['sha256'] for r in plan['sources']}
    for target, source in ALIASES.items():
        if hashlib.sha256(source.read_bytes()).hexdigest() != pins[target]:
            raise ValueError(f'Changed tracked source alias: {source}')
        if not target.exists():
            shutil.copyfile(source, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != pins[target]:
            raise ValueError(f'Changed historical source: {target}')


def report():
    plan = read(ROOT/'corpus-expanded.protocol.json')[0]
    inventory = read(ROOT/'inventory-expanded.json')[0]
    audit = read(ROOT/'native-audit-fixed.json')[0]
    scout = read(ROOT/'scout.json')[0]
    transfer = read(ROOT/'transfer.json')[0]
    lesson = read(ROOT/'transfer.protocol.json')[0]
    failure = read(ROOT/'recorder-failure.json')[0]
    for source in plan['sources']:
        if read(Path(source['source']))[1] != source['sha256']:
            raise ValueError(f"Changed corpus source: {source['source']}")
    for source, pin in lesson['sources'].items():
        if hashlib.sha256(Path(source).read_bytes()).hexdigest() != pin:
            raise ValueError(f'Changed lesson source: {source}')
    if not (audit['complete'] and scout['complete'] and transfer['complete']):
        raise ValueError('Incomplete declared experiment')
    if sum(inventory['consistent_counts'].values()) != inventory['measured_offer_receipts']:
        raise ValueError('Missing classification outcome')
    if not all(r['exact_native_prefix'] and r['target_return_paid']
               and r['original_search_pv_matches'] for r in audit['rows']):
        raise ValueError('Paid donor replay did not match')
    with np.load(ROOT/'cold.npz') as cold, np.load(ROOT/'warm.npz') as warm:
        for name in ('states', 'goals', 'tags'):
            if not np.array_equal(cold[name][4:], warm[name][:-4]):
                raise ValueError('More than the declared four-row practice update')
        if set(map(literal_eval, warm['tags'][-4:])) != {tuple(lesson['donor']['tag'])}:
            raise ValueError('Wrong actual single-reward provenance')
    cases = []
    for case in transfer['rows']:
        arms = case['arms']
        cold, warm = [arms[name]['row'] for name in ('cold', 'warm')]
        incoming = case['case']['first_offer']
        matches = {
            name: all(arm['row']['placements']['delivered'][0][key] == incoming[key]
                      for key in ('far_contact', 'near_bounce', 'receive_line'))
            for name, arm in arms.items()
        }
        if not all(matches.values()):
            raise ValueError('Actual arrivals differ from the preselected scout')
        if any(arm['row']['memory']['before'] != arm['row']['memory']['after']
               for arm in arms.values()):
            raise ValueError('Assessment memory changed')
        cases.append(dict(
            release=case['case']['card']['id'], candidate_index=case['case']['index'],
            actual_deep_crossing=case['case']['crossing'],
            exact_scout_matches=matches,
            exact_cold_warm_commands=cold['actions'] == warm['actions'],
            exact_cold_warm_events=cold['events'] == warm['events'],
            cold_legal_returns=cold['score']['learner'],
            warm_legal_returns=warm['score']['learner'],
            lesson_nominations={name: arm['new_lesson_nominated'] for name, arm in arms.items()},
            physical_contacts={name: dict(first=arm['face_contacts'], microsteps=arm['contact_microsteps'])
                               for name, arm in arms.items()}))
    physical = []
    for row in audit['rows']:
        physical.append(dict(
            release=row['case']['release'], leg=row['case']['leg'], role=row['case']['role'],
            actual_incoming_plane=row['actual_target_incoming_plane'],
            face=row['first_contact_face']['face'],
            force_weighted=row['force_weighted_face'],
            face_radius_m=row['contact_microsteps'][0]['geom_size'][0]))
    stages = dict(paid_prefix_audit=audit, neutral_scouts=scout, paired_transfer=transfer)
    result = dict(
        schema='tt150_final_receipt_audit_v1',
        source_sha256={str(ROOT/n): read(ROOT/n)[1] for n in (
            'corpus-expanded.protocol.json', 'inventory-expanded.json', 'native-audit-fixed.json',
            'scout.json', 'transfer.protocol.json', 'transfer.json', 'recorder-failure.json')},
        corpus=dict(games=inventory['actual_games'], measured_receipts=inventory['measured_offer_receipts'],
                    distinct_incoming=inventory['exact_distinct_incoming'],
                    old_counts=inventory['old_counts'], projected_consistent_counts=inventory['consistent_counts'],
                    actual_native_plane_scope='Only the six individually replayed payments below; broad counts use projections.',
                    reverse_paid_wing_low_to_center_low=sum(r['count'] for r in inventory['class_migrations']
                        if r['old']=='wing_low' and r['consistent']=='center_low' and r['outcome']=='returned')),
        physical_paid_audits=physical,
        single_reward=lesson['donor'],
        scout=dict(actual_candidates=len(scout['rows']), selected=len(scout['selected']),
                   selected_by_return_outcome=False),
        paired_cases=cases,
        cold_legal_returns=sum(r['cold_legal_returns'] for r in cases),
        warm_legal_returns=sum(r['warm_legal_returns'] for r in cases),
        same_incoming_gains=sum(r['warm_legal_returns']>r['cold_legal_returns'] for r in cases),
        equality_correction='All six saved far-contact, near-table-bounce and upstream receive-line records exactly match their scouts after JSON normalization. Original false booleans are retained. They arose from comparing live event tuples with already decoded JSON lists, not a physical incoming mismatch.',
        cost=dict(stages={name: {key: d[key] for key in ('actual_control_ticks','cpu_seconds','wall_seconds')}
                               for name,d in stages.items()},
                  failed_recorder=dict(actual_control_ticks=failure['actual_control_ticks'],
                                       cpu_seconds=None, wall_seconds=None),
                  total_actual_control_ticks=failure['actual_control_ticks']+sum(d['actual_control_ticks'] for d in stages.values()),
                  measured_cpu_seconds=sum(d['cpu_seconds'] for d in stages.values()),
                  measured_wall_seconds=sum(d['wall_seconds'] for d in stages.values()),
                  limitation='639 failed-recorder controls additionally count; their clocks were lost and are not estimated. Import startup is outside recorded stage clocks.'),
        decision='Stop: the single real near-threshold central reward adds no candidate or issued-action authority on three genuinely new lower central arrivals. No radius, duration, extra-lesson or selection sweep; no broad deployment claim.')
    write(ROOT/'summary.json', result)
    print('cold',result['cold_legal_returns'],'warm',result['warm_legal_returns'],
          'same-incoming gains',result['same_incoming_gains'],'controls',result['cost']['total_actual_control_ticks'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--restore-aliases', action='store_true')
    args=parser.parse_args()
    if args.restore_aliases:
        restore_aliases()
    report()
