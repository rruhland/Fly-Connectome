"""Confirm the unchanged TT139 camera-duty actor against two complete native controls."""

import argparse
from collections import Counter
from inspect import getsourcefile
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt139_duty_game as prior
from . import tt139_exact_retina, tt139_public_duty, tt75_dense_fit, tt91_packed_retina
from . import tt139_live_wide as optics
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt42_feedback_verification import action_prefix, verify_row
from .tt75_report import totals

ROOT = Path('artifacts/tt155_camera_duty_confirmation')
PLAN, OUT, REPORT = (ROOT / name for name in ('protocol.json', 'duty.json.gz', 'comparison.json'))
TT75 = Path('artifacts/tt75/forward-only')
SOURCES = {'ordinary': TT75 / 'fresh-stock.json.gz', 'dense': TT75 / 'fresh-dense.json.gz'}
DESIGN = TT75 / 'fresh-dense.protocol.json'
TT139 = prior.ROOT
CALIBRATION = Path('artifacts/tt91_retina_budget/protocol.json')
mpc, school, course = prior.mpc, prior.school, prior.course
CARRY_NPZ = optics.CARRY.with_suffix('').with_suffix('.npz')
BLOCK = 8


def controls():
    a = {mode: _read(path) for mode, path in SOURCES.items()}
    dense, ordinary = a['dense'], a['ordinary']
    spec = _read(DESIGN)
    if (dense['cards'] != ordinary['cards'] or dense['cards'] != spec['practice']
            or len(dense['cards']) != 32 or len({c['id'] for c in dense['cards']}) != 32
            or any(len(d['rows']) != 32 or not d['complete_assigned_course'] for d in a.values())
            or spec['indices'] != list(range(32, 64))):
        raise ValueError('Need the two completed original fresh controls, in fixed order')
    for name in ('ready', 'carry_sha256', 'source_sha256', 'optical_sha256', 'budget', 'cap', 'mode'):
        if dense[name] != ordinary[name]:
            raise ValueError(f'Different original condition {name}')
    if dense['carry_sha256'] != _hash(optics.CARRY) or dense['mode'] != 'frozen':
        raise ValueError('Changed frozen parent')
    if not all(not r['forward_observer']['enabled'] for r in ordinary['rows']):
        raise ValueError('Ordinary control did not disable the forward substitution')
    return a, spec


def seal():
    a, spec = controls()
    pilot = _read(prior.OUT)
    if not pilot['complete']:
        raise ValueError('Need the completed qualification on separate releases')
    cards = a['dense']['cards']
    excluded = {
        'TT75 initial screen and TT139 offline profiling': [c['id'] for c in cards[:BLOCK]],
        'TT91 original held crops and TT139 physical calibration': [r['id'] for r in _read(CALIBRATION)['rows']],
        'TT139 exact physical prefixes': [r['id'] for r in _read(TT139 / 'prefix-parity.json')['rows']],
        'TT139 exact closed-loop scene': [_read(optics.OUT)['id']],
        'TT139 prospective duty points': [r['id'] for r in pilot['rows']],
    }
    skip = {x for ids in excluded.values() for x in ids}
    eligible = [i for i, c in enumerate(cards) if i >= BLOCK and c['id'] not in skip]
    if len(eligible) < 2 * BLOCK:
        raise ValueError('Not enough disjoint untreated releases')
    blocks = [eligible[:BLOCK], eligible[BLOCK:2 * BLOCK]]
    canonical = []
    for j, indices in enumerate(blocks):
        assignments = []
        for i in indices:
            c = cards[i]
            d, o = [a[k]['rows'][i] for k in ('dense', 'ordinary')]
            verify_row(c, d)
            verify_row(c, o)
            if d['shot'] != o['shot'] or d['memory'] != o['memory']:
                raise ValueError('Control assignment or initial motor memory differs')
            assignments.append(dict(control_slot=i, card=c, shot=d['shot'],
                control_row_sha256={k: digest_json(z['rows'][i]) for k, z in a.items()},
                control_returns={k: z['rows'][i]['score']['learner'] for k, z in a.items()}))
        scores = {k: sum(q['control_returns'][k] for q in assignments) for k in SOURCES}
        canonical.append(dict(block=j + 1, cards=assignments, control_returns=scores,
                              stronger_control_returns=max(scores.values())))
    components = [prior, prior.duty, prior.forward, optics, tt139_exact_retina, tt139_public_duty,
                  tt75_dense_fit, tt91_packed_retina]
    paths = [Path(getsourcefile(m)).resolve().relative_to(Path.cwd()) for m in components]
    paths.append(Path(__file__).resolve().relative_to(Path.cwd()))
    full_source = [*SOURCES.values(), DESIGN, optics.CARRY, CARRY_NPZ, mpc.BANK, course.PRACTICE,
                   course.OPTIC, optics.fresh.RISK, CALIBRATION, prior.OUT, optics.OUT, prior.PLAN,
                   TT139 / 'prefix-parity.json', TT139 / 'public-duty-held.protocol.json']
    packet = dict(schema='tt155-held-camera-duty-confirmation',
        files={str(p): _hash(p) for p in sorted({*full_source, *paths})},
        excluded=excluded, blocks=canonical,
        reserved_eligible_slots=eligible[2 * BLOCK:], original_held=[c['id'] for c in cards],
        ready=a['dense']['ready'], cap=a['dense']['cap'], budget=a['dense']['budget'],
        settings=spec['settings'],
        rule='From the later 24 TT75 fixed fresh assignments, remove all optical pilot release identities before selecting. Keep the first 16 eligible slots in original order, with one full ordinary physical advance on the unchanged TT139 coalesced outbound duty actor per condition. No new native controls. No changed seeds, threshold, camera aim, motion, replay or outcome selection. Original centered body, uniform opponent, frozen original CARRY and original source 32 release exclusions. Finish block 1 regardless of interim findings. Continue for exactly block 2 only if block 1 total own returns meet or exceed the stronger full-block original control. Use both controls separately and report all assignments, zeros, medians, long points, real shared arrivals and paid sensor/runtime costs.',
        arrivals='For first delivered offers require identical native far contact and own-side bounce, same request and matching receive-line fingerprint when both recorded. Also require exact action and referee prefix through the physical far contact for a first rescue/loss. Report unsupported/diverged offers separately. Look at the first changed-control offer separately using matched native arrival fingerprints. Never count later unshared arrivals as independent rescues.',
        cpu='The previous ordinary actor did not use the high-rate belief but its host passively captured and fitted full stereo, so raw whole CPU is instrumented. The separately shown arithmetic subtraction of measured passive dense sensor CPU is an estimate, not a new ordinary runtime measurement. Compare optimized CPU directly to old full-dense CPU, accounting for different path/offer counts.')
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError('Do not change a sealed camera-duty extension')
    _write(PLAN, packet)
    print([(b['block'], [q['control_slot'] for q in b['cards']], b['control_returns']) for b in canonical], flush=True)


def first_offer(row, control, tick, control_name):
    one, two = (r['placements']['delivered'] for r in (control, row))
    if not one or not two:
        return dict(control=control_name, matched=False, reason='at_least_one_opening_not_delivered',
                    old_paid=bool(one and one[0]['near_landed']), new_paid=bool(two and two[0]['near_landed']))
    x, y = one[0], two[0]
    fields = ('far_contact', 'near_bounce', 'receive_line', 'target')
    same = {k: digest_json(x[k]) == digest_json(y[k]) for k in fields}
    after = bool(x['far_contact'] is not None and (tick is None or x['far_contact']['time'] <= tick / 60 + 1e-8))
    lane = x['receive_line'] is None or y['receive_line'] is None or same['receive_line']
    matched = bool(after and lane and x['near_bounce'] is not None and same['near_bounce'] and same['far_contact'] and same['target'])
    return dict(control=control_name, matched=matched, shared_prefix_through_far_contact=after,
                same_arrival_parts=same, native_offer_sha256=[digest_json({k:r[k] for k in fields}) for r in (x,y)],
                old_touched=x['near_contact'] is not None, new_touched=y['near_contact'] is not None,
                old_paid=bool(x['near_landed']), new_paid=bool(y['near_landed']))


def compare(row, control, name):
    from .tt42_feedback_verification import offer_contrast

    tick, _ = action_prefix(control, row)
    branch = offer_contrast(control, row, tick)
    # The team's general helper reports matched four-field offers. Explicitly
    # reject a not-yet-arrived future offer as causal evidence at this fork.
    if branch is not None:
        old_i, new_i = branch['leg']
        one, two = (next(d for d in r['placements']['delivered'] if d['leg'] == i)
                    for r,i in ((control,old_i),(row,new_i)))
        attained = bool(tick is not None and all(d['far_contact'] and d['far_contact']['time'] <= tick / 60 + 1e-8
            and (d['near_contact'] is None or d['near_contact']['time'] > tick / 60) for d in (one,two)))
        branch['attained_before_control_change'] = attained
        branch['same_incoming'] &= attained
    return dict(control=name, returns_delta=row['score']['learner'] - control['score']['learner'],
                first_different_control=tick, opening=first_offer(row, control, tick, name), first_branch_offer=branch)


def metric(rows):
    s = totals(rows)
    returns = [r['score']['learner'] for r in rows]
    obs = [r['forward_observer'] for r in rows]
    measured = sum(o['camera_cpu_seconds'] + o['fit_cpu_seconds'] for o in obs)
    controls = s['actual_control_ticks']
    legal = s['actual_legal_offers']
    actions_cpu = s['actor_loop_cpu_seconds']
    std_camera = sum(o['ordinary_wide_cpu_s'] for o in obs) if all('ordinary_wide_cpu_s' in o for o in obs) else None
    return dict(s, returns=returns, median=median(returns), zeros=returns.count(0),
                at_least_15=sum(v >= 15 for v in returns), maximum=max(returns),
                camera_samples=sum(o['camera_calls'] for o in obs), valid_stereo=sum(o['valid_stereo'] for o in obs),
                omitted=sum(o.get('omitted', 0) for o in obs), cpu_ms_per_control=1000 * actions_cpu / controls,
                actor_cpu_s_per_legal_offer=None if not legal else actions_cpu / legal,
                dense_camera_fit_cpu_s=measured, dense_camera_fit_cpu_ms_per_control=1000 * measured / controls,
                dense_camera_fit_cpu_s_per_legal_offer=None if not legal else measured / legal,
                timed_ordinary_camera_cpu_s=std_camera,
                actor_cpu_ms_per_control_minus_measured_passive_dense=(1000*(actions_cpu-measured)/controls
                    if all(not o.get('enabled',True) for o in obs) else None))


def report(plan, data, old):
    reports = []
    start = 0
    for b in plan['blocks']:
        actual = data['rows'][start:start + BLOCK]
        start += BLOCK
        if not actual:
            continue
        old_rows = {k: [o['rows'][c['control_slot']] for c in b['cards'][:len(actual)]] for k,o in old.items()}
        notes = {}
        for name, rr in old_rows.items():
            differences = [compare(new, control, name) for new, control in zip(actual, rr, strict=True)]
            first, branch = Counter(), Counter()
            for v in differences:
                q = v['opening']
                key = f"{int(q['old_paid'])}_to_{int(q['new_paid'])}" if q['matched'] else 'unshared_or_undelivered'
                first[key] += 1
                a = v['first_branch_offer']
                if a and a['same_incoming']:
                    branch[f"{int(a['landed'][0])}_to_{int(a['landed'][1])}"] += 1
            notes[name] = dict(paired_comparisons=differences, shared_first_offer_counts=dict(first),
                               shared_first_changed_control_offer_counts=dict(branch))
        reports.append(dict(block=b['block'], completed=len(actual), assigned=BLOCK,
                            assigned_control_returns=b['control_returns'],
                            conditions={k: metric(v) for k,v in dict(old_rows, duty=actual).items()}, contrasts=notes))
    gate = None
    if len(data['rows']) >= BLOCK:
        gate = sum(r['score']['learner'] for r in data['rows'][:BLOCK]) >= plan['blocks'][0]['stronger_control_returns']
    result = dict(protocol=_hash(PLAN), actual=_hash(OUT), complete=data['complete'],
                  block_1_advances=gate, blocks=reports)
    _write(REPORT, result)
    return result


def run(limit=16):
    p = _read(PLAN)
    if any(_hash(Path(pth)) != h for pth,h in p['files'].items()):
        raise ValueError('Changed canonical control, policy or schedule')
    old,_ = controls()
    assignments = [q for b in p['blocks'] for q in b['cards']]
    data = _read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN), ready=p['ready'], cards=[q['card'] for q in assignments], rows=[], complete=False)
    if data['protocol'] != _hash(PLAN):
        raise ValueError('Wrong duty campaign receipt')
    if data['complete']:
        report(p, data, old)
        return
    if len(data['rows']) >= BLOCK and sum(r['score']['learner'] for r in data['rows'][:BLOCK]) < p['blocks'][0]['stronger_control_returns']:
        data['complete'] = True
        _write(OUT, data)
        report(p, data, old)
        return
    rank = optics.fresh.shot.Coverage(_read(optics.fresh.RISK))
    with np.load(mpc.BANK) as filed:
        raw = mpc.DeepField(filed, 'local')
    with school.enabled(), mpc.centered(p['ready']):
        with patch.object(mpc,'Fragments',lambda b,e: optics.Carried(b,e,practice=[course.PRACTICE],held=set(p['original_held']))):
            actor = optics.Player(mpc.BANK,raw,variant='elastic',budget=p['budget'],coverage=rank)
        try:
            course.resume(actor,CARRY_NPZ,_read(optics.CARRY))
            actor.serial += len(data['rows'])
            for i in range(len(data['rows']), min(len(assignments), limit)):
                q = assignments[i]
                c = q['card']
                a = mpc.arena()
                cam,rig,*lim = mpc.resources(a)
                shared = prior.SameExposureWide(cam,lambda:float(a.data.time))
                ordinary = prior.Wide(shared)
                session = prior.duty.Attention(a,rig,shared,p['settings'])
                step = actor.step
                def phase(tick,eye,x,j,ref,base):
                    session.public(x)
                    return step(tick,eye,x,j,ref,base)
                try:
                    print('start', i + 1, c['id'], flush=True)
                    start = perf_counter()
                    with prior.forward.attach(actor,session) as audit, patch.object(actor,'step',phase):
                        row = mpc.play(a,ordinary,rig,*lim,p['ready'],c,q['shot'],raw,actor,course.OPTIC,'frozen',p['cap'])
                    wall = perf_counter()-start
                    verify_row(c, row)
                    if any(row['memory'] != r['rows'][q['control_slot']]['memory'] for r in old.values()):
                        raise ValueError('Duty actor changed the frozen motor memory')
                    stats = session.stats()
                    row['forward_observer'] = dict(stats, enabled=True, omitted=session.omitted,
                        ordinary_wide_cpu_s=ordinary.cpu, actor_wide=ordinary.renders,
                        wide_coalesced=shared.hits, decisions=audit['decisions'], public_points=session.points,
                        wall_s=wall)
                    row['complete_natural'] = row['events'][-1]['kind'] == 'point'
                    data['rows'].append(row)
                    stop = i + 1 == BLOCK and sum(g['score']['learner'] for g in data['rows']) < p['blocks'][0]['stronger_control_returns']
                    data['complete'] = stop or i + 1 == len(assignments)
                    _write(OUT,data)
                    report(p,data,old)
                    print('completed',i+1,c['id'],row['score']['learner'], 'of',q['control_returns'],
                          'controls',len(row['actions']),'CPU',round(row['runtime_cpu_s'],3),
                          'samples',stats['camera_calls'],'omitted',session.omitted,
                          'natural',row['complete_natural'],flush=True)
                    if stop:
                        break
                finally:
                    session.close();cam.renderer._gl_context.make_current();cam.close();a.close()
        finally:
            actor.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('seal', 'run', 'report'))
    cli.add_argument('--limit', type=int, choices=(8,16), default=16,
                     help='Stop at a predetermined block boundary, without overriding the score gate')
    args = cli.parse_args()
    if args.mode == 'seal':
        seal()
    elif args.mode == 'run':
        run(args.limit)
    else:
        report(_read(PLAN), _read(OUT), controls()[0])
