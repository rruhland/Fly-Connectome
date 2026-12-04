"""Unactuated calibration of common-tail counterfactual motor-prefix labels."""
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

import numpy as np

from . import tt504_common_tail as effects
from . import tt488_shadow_course as court
from . import tt488_shadow_policy as policy
from . import tt487_teacher_residual as original
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = Path('artifacts/tt504_current_effects')
PLAN = ROOT/'calibration.protocol.json'
PlainPlayer = policy.Player


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(parents=True, exist_ok=True)
    source = _read(original.PLAN)
    cards = []
    for ident in (10151, 6039):
        card = next(c for c in source['held'] if c['id'] == ident)
        path = original.ROOT/f'held-{ident}-residual.json.gz'
        tape = _read(path)
        outcomes = rally_outcomes(tape['events'])
        paid = [i for i, r in enumerate(outcomes) if r['legal']]
        failed = [i for i, r in enumerate(outcomes) if not r['legal']]
        if len(paid) < 2 or not failed:raise ValueError('Require fixed paid/faulty public receipts')
        selected = paid[:2]+failed[-1:]
        delivered = tape['placements']['delivered']
        windows = [dict(index=i, after=int(delivered[i]['far_contact']['step']),
            before=int(delivered[i+1]['far_contact']['step']) if i+1<len(delivered) else len(tape['commands']),
            actual_stock_legal=bool(outcomes[i]['legal'])) for i in selected]
        cards.append(dict(card=card, shot=source['shots'][str(ident)], source=str(path), windows=windows))
    pins = [Path(__file__), Path(effects.__file__), Path(policy.__file__),
            court.ROOT/'bank-0.npz', original.PLAN, *[Path(c['source']) for c in cards],
            effects.continuation.CPP, Path(effects.continuation.__file__),
            Path(court.opponent.__file__), court.expert.PLAN]
    p = dict(schema='tt504_nominal_common_tail_calibration_v1', cards=cards,
        pins={str(f): _hash(f) for f in pins}, core=1, niceness=12,
        intervention='11 current direct choices: zero or ±.20 added normalized rate on one of5 joints for3 controls; same TT487 feedback on every later control. No independent suffix/path.',
        cue='First actual even-clock inward x with y<-.65,z>.77,vy<-.9 inside each administratively selected archived receipt window. Receipt/clock are not fitted features.',
        sensor_assumption='Current actual camera/encoders/reference. Future callback uses isolated nominal p/v and attained encoders, a perfect-tracking forecast only; no extra live sensor.',
        static_physics_parity='Every generated complete schedule re-evaluated by original reviewed kernel; require bitwise rates/scores/feedback/precommand traces.',
        positive_controls='Complete original TT487 points10151/6039; all issued commands, events and placements must match source despite unissued queries.',
        calibration_gate=dict(required_sites=6, baseline_correct_at_least=4,
            must_correctly_recognize_paid_and_fault=True, minimum_median_distinct_prefixes=6,
            minimum_median_attained_q_clusters_1e4=6,
            minimum_median_maximum_attained_joint_range_rad=.002,
            minimum_sites_cost_spread_above_05=3,
            decision='Stop/regroup before180-search collection if any criterion fails. Nominal legal trials are never earned rewards.'),
        prospective_collection='Only if calibration passes and parent review: <=180 searches,12 autonomous <=420-control practice starts, <=20 searches/start; same-data winner-only vs full relative-utility readouts. Six actual matched paid/faulty prefix interventions before a fresh game course.')
    _write(PLAN, p);return p


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f, h in p['pins'].items()):raise ValueError('Calibration pin changed')
    return p


def run():
    p = check()
    os.sched_setaffinity(0, {p['core']})
    if os.getpriority(os.PRIO_PROCESS, 0) < p['niceness']:
        os.nice(p['niceness']-os.getpriority(os.PRIO_PROCESS, 0))
    wall, cpu = monotonic(), process_time()
    court.expert.worker([p['core']], 'teacher')
    teacher = court.expert.TEACHER
    world, res = court.MOTOR.WORLD[0]
    _, _, stride, lo, hi = res
    roller = effects.CommonTail(teacher.engine.predict, stride, lo, hi)
    all_sites, controls = [], []
    seen = {}
    observed = court.MP.observed
    for case in p['cards']:
        teacher.begin()
        selected, sites = set(), []
        def camera(eye, tick, frames, q):
            x = observed(eye, tick, frames, q)
            seen.update(t=tick, tracker=eye.eye)
            return x
        class Instrumented(PlainPlayer):
            def command(self, x, q, ref, stride, lo, hi):
                t = seen['t']
                window = next((w for w in case['windows'] if w['index'] not in selected
                    and w['after'] <= t < w['before']), None)
                eligible = (window is not None and t%2 == 0 and x is not None and
                    x[4] < -.9 and -1.62 < x[1] < -.65 and x[2] > .77)
                before = effects.clone(self) if eligible else None
                output = super().command(x, q, ref, stride, lo, hi)
                teacher.engine.observe(t, seen['tracker'], q.copy(), ref.copy())
                if eligible and teacher.engine.sync():
                    clock = process_time();live_time = float(world.data.time)
                    result = roller.search(before, x.copy(), q.copy(), ref.copy(), audit=True)
                    if not np.array_equal(np.asarray(result['prefix_issued'])[0, 0], output):
                        raise ValueError('Nominal baseline first command differs from actual pupil')
                    if live_time != float(world.data.time) or not np.array_equal(world.joints, q):
                        raise ValueError('Counterfactual query advanced the actual plant')
                    result.update(id=case['card']['id'], tick=t, receipt=window['index'],
                        actual_stock_legal=window['actual_stock_legal'], cpu_s=process_time()-clock,
                        public_x=x.tolist(), public_q=q.tolist(), public_ref=ref.tolist(),
                        public_key=self.last_key.tolist(), query_ever_actuated=False)
                    selected.add(window['index']);sites.append(result)
                    _write(ROOT/f"site-{result['id']}-{window['index']}.json", result)
                    print('site', result['id'], t, window['actual_stock_legal'],
                        result['nominal_legal'][0], result['distinct_first_clipped_commands'],
                        result['distinct_prefix_command_sequences'], result['distinct_attained_q_1e4'],
                        round(max(result['loss'])-min(result['loss']), 3), flush=True)
                return output
        with patch.object(court.MP, 'observed', camera), patch.object(policy, 'Player', Instrumented):
            got = court.native(case['card'], case['shot'], court.ROOT/'bank-0.npz')
        old = _read(Path(case['source']))
        parity = dict(commands=got['actions'] == old['commands'],
            events=digest_json(got['events']) == digest_json(old['events']),
            placements=digest_json(got['placements']) == digest_json(old['placements']))
        _write(ROOT/f"native-{case['card']['id']}.json.gz", got)
        _write(ROOT/f"calibration-{case['card']['id']}.json.gz", dict(native=got, sites=sites, parity=parity))
        if not all(parity.values()):raise ValueError('Unissued calibration changed actual stock play')
        controls.append(dict(id=case['card']['id'], actual=got['summary'], parity=parity))
        all_sites.extend(sites)
        _write(ROOT/'calibration-progress.json', dict(controls=controls, sites=all_sites))
    g = p['calibration_gate']
    true = [r['actual_stock_legal'] for r in all_sites]
    predicted = [r['nominal_legal'][0] for r in all_sites]
    correct = sum(a == b for a, b in zip(true, predicted, strict=True))
    metrics = dict(sites=len(all_sites), baseline_correct=correct,
        correctly_detected_paid=sum(a and b for a, b in zip(true, predicted, strict=True)),
        correctly_detected_fault=sum(not a and not b for a, b in zip(true, predicted, strict=True)),
        median_distinct_first_commands=float(np.median([r['distinct_first_clipped_commands'] for r in all_sites])),
        median_distinct_prefixes=float(np.median([r['distinct_prefix_command_sequences'] for r in all_sites])),
        median_attained_q_clusters=float(np.median([r['distinct_attained_q_1e4'] for r in all_sites])),
        median_maximum_attained_joint_range_rad=float(np.median([r['maximum_attained_joint_range_rad'] for r in all_sites])),
        cost_spread_sites=sum(max(r['loss'])-min(r['loss']) > .05 for r in all_sites),
        nominal_choice_legal_flips=sum(any(r['nominal_legal']) and not all(r['nominal_legal']) for r in all_sites),
        query_cpu_s=sum(r['cpu_s'] for r in all_sites))
    gate = dict(complete=metrics['sites'] == g['required_sites'],
        recognition=correct >= g['baseline_correct_at_least'] and metrics['correctly_detected_paid'] > 0 and metrics['correctly_detected_fault'] > 0,
        prefix_authority=metrics['median_distinct_prefixes'] >= g['minimum_median_distinct_prefixes'],
        attained_authority=metrics['median_attained_q_clusters'] >= g['minimum_median_attained_q_clusters_1e4'] and
            metrics['median_maximum_attained_joint_range_rad'] >= g['minimum_median_maximum_attained_joint_range_rad'],
        score_authority=metrics['cost_spread_sites'] >= g['minimum_sites_cost_spread_above_05'])
    _write(ROOT/'calibration.json', dict(protocol_sha256=_hash(PLAN), metrics=metrics,
        gate=gate, pass_all=all(gate.values()), controls=controls, sites=all_sites,
        nominal_successes_are_not_rewards=True, cpu_s=process_time()-cpu, wall_s=monotonic()-wall))
    print('TT504 calibration', metrics, gate, flush=True)


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser();parser.add_argument('mode', choices=('seal', 'run'));a = parser.parse_args()
    seal() if a.mode == 'seal' else run()
