"""Continue regulation-only search on the locked TT111 assignments 121–192."""

import argparse
from ast import literal_eval
from collections import Counter
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import numpy as np

from . import tt124_contact_curriculum as tt
from . import tt124_regulation_games as pilot
from .tt37_opponent_audit import contact_observer, guarded, verify_clearance

START = tt.FRESH_PLAN.with_name('live-120.json.gz')
WEIGHTS = START.with_suffix('').with_suffix('.npz')
CONTROL = tt.FRESH_PLAN.with_name('live.json.gz')
PLAN = tt.ROOT / 'sustain.protocol.json'
OUT = tt.ROOT / 'sustain.live.json.gz'
PORTABLE = tt.ROOT / 'sustain-final.json'
BEGIN, END = 120, 192


def seal(feeds):
    curriculum = tt.checked()
    ordinary = tt._read(tt.FRESH_PLAN)
    start = tt._read(START)
    if ordinary['practice'] != start['cards'] or len(start['rows']) != BEGIN or start['checkpoint_sha256'] != tt._hash(WEIGHTS):
        raise ValueError('Expected genuine TT111 live learning after exactly 120 completed ordinary points')
    bench = ordinary['practice'][BEGIN:END]
    used = {c['id'] for c in curriculum['cases']} | {c['id'] for c in tt._read(pilot.PLAN)['cards']}
    ids = {c['id'] for c in bench}
    with np.load(WEIGHTS) as w:
        serial = int(w['serial'])
    plan = dict(schema='tt124-live-regulation-continued-1', cards=bench, assignment=[BEGIN+1, END],
                ordinary_plan=tt._hash(tt.FRESH_PLAN), carry_source=tt._hash(START), carry_weights=tt._hash(WEIGHTS),
                carry_serial=serial, carry_digest=start['rows'][-1]['memory']['after'],
                pilot_schedule=tt._hash(pilot.PLAN), contact_schedule=tt._hash(tt.PLAN), release_overlap=sorted(ids & used),
                untouched_in_tt124=sorted(ids - used), feeds=tt._hash(feeds),
                advancement='Run after all six unfiltered pilot points are complete only if regulation search scores more summed own legal returns, same-incoming rescues >=1, and same-incoming losses <= rescues. Sequential TT111 #121–192, no selection by prospective ordinary results. No virtual geometry. Run a single additional live serial carry and compare to existing ordinary live TT111 trajectories, preserving any >67 return point for independent original-CAD replay and a frozen comparator from its identical point-start motor bank.')
    if PLAN.exists() and tt._read(PLAN) != plan:
        raise ValueError('Sustainability course is prospectively fixed')
    tt._write(PLAN, plan)
    print('sealed', plan['assignment'], 'starting serial', plan['carry_serial'], 'overlap', plan['release_overlap'], flush=True)


def validate(feeds):
    d = tt._read(PLAN)
    for field, path in (('ordinary_plan', tt.FRESH_PLAN), ('carry_source', START), ('carry_weights', WEIGHTS),
                        ('pilot_schedule', pilot.PLAN), ('contact_schedule', tt.PLAN), ('feeds', feeds)):
        if d[field] != tt._hash(path):
            raise ValueError('Unexpected source drift in ' + field)
    pilot_results = tt._read(pilot.OUT)
    t = pilot_results['summary']
    if not (pilot_results['complete'] and t['matched_rescues'] >= 1 and t['matched_losses'] <= t['matched_rescues']
            and t['modes']['regulation']['own'] > t['modes']['stock']['own']):
        raise ValueError('Pilot did not meet the sealed sustainability gate')
    return d


def audit_opponent(c, receipt):
    if any(x['target'] != list(tt.draw(c, k, 'random', None)[0]) for k, x in enumerate(receipt['placements']['requested'])):
        raise ValueError('Standard independently drawn TT37 target differs')


def weights_at(n):
    return OUT.with_name(f'sustain-rolling-{n % 2}.npz')


def initial(actor, plan, saved):
    tt.resume(actor, START)
    if actor.serial != plan['carry_serial'] or actor.priors.digest() != plan['carry_digest']:
        raise ValueError('Initial bank or serial differs from true TT111 prior')
    committed = len(saved['rows'])
    if committed:
        path = weights_at(committed)
        signature = saved['rows'][-1]['checkpoint_sha256']
        if tt._hash(path) != signature:
            raise ValueError('Most recent complete online checkpoint differs')
        tt.course.resume(actor, path, dict(checkpoint_sha256=signature, rows=[None] * actor.serial + saved['rows']))


def run(feeds, n):
    plan = validate(feeds)
    if not 0 < n <= len(plan['cards']):
        raise ValueError('Out of bounds for locked chronological roster')
    saved = tt._read(OUT) if OUT.exists() else dict(protocol=tt._hash(PLAN), rows=[])
    if saved['protocol'] != tt._hash(PLAN):
        raise ValueError('Existing continuation differs')
    limit = n
    if not len(saved['rows']) <= limit:
        raise ValueError('Cannot shorten a paid stream')
    if len(saved['rows']) == limit:
        print('already paid through assignment', BEGIN + limit, flush=True)
        return
    ready = np.asarray(tt._read(tt.mpc.BANK.with_suffix('.json'))['ready'])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, 'local')
    shots = tt.mpc.measured_launches(feeds)
    with tt.school.enabled(), tt.mpc.centered(ready), patch.object(tt.opt, 'RNG', tt.SALT), patch.object(tt, 'Population', pilot.TimedPopulation):
        arena = tt.mpc.arena()
        camera, rig, *limits = tt.mpc.resources(arena)
        actor = tt.actor_factory(raw, limits, 'regulation', held=[c['id'] for c in plan['cards']])
        try:
            initial(actor, plan, saved)
            for j, c in enumerate(plan['cards'][len(saved['rows']):limit], len(saved['rows'])):
                receipt = tt.mpc.play(arena, camera, rig, *limits, ready, c, shots[c['id']], raw,
                                      actor, tt.course.OPTIC, 'live', 240, 20)
                audit_opponent(c, receipt)
                if receipt['score']['learner'] > 67:
                    record = tt.ROOT / f'sustain-point-{BEGIN+j+1:03d}'
                    point_carry = record.with_suffix('.npz')
                    copyfile(weights_at(j) if j else WEIGHTS, point_carry)
                    tt._write(record.with_suffix('.json.gz'), dict(protocol=tt._hash(PLAN), card=c, live=receipt,
                        checkpoint_sha256=tt._hash(point_carry), serial_before=int(actor.serial-1)))
                    print('record_candidate', BEGIN+j+1, c['id'], receipt['score']['learner'], flush=True)
                saved['rows'].append(dict(receipt, assignment=BEGIN+j+1, expanded=actor.expanded,
                    checkpoint_sha256=tt.course.save(actor, weights_at(j+1))))
                saved['complete'] = len(saved['rows']) == len(plan['cards'])
                tt._write(OUT, saved)
                print(BEGIN+j+1, c['id'], receipt['score']['learner'], 'added', len(actor.expanded),
                      'cpu', round(receipt['runtime_cpu_s'], 2), flush=True)
        finally:
            actor.close()
            camera.renderer._gl_context.make_current()
            camera.close()
            arena.close()


def proof(assignment):
    plan = tt._read(PLAN)
    record = tt.ROOT / f'sustain-point-{assignment:03d}'
    snapshot, checkpoint = record.with_suffix('.json.gz'), record.with_suffix('.npz')
    source = tt._read(snapshot)
    c, live = source['card'], source['live']
    if (source['protocol'] != tt._hash(PLAN) or source['checkpoint_sha256'] != tt._hash(checkpoint)
            or c != plan['cards'][assignment-BEGIN-1] or live['score']['learner'] <= 67):
        raise ValueError('Expected a genuine live record candidate and exact point-start carry')
    ready = np.asarray(tt._read(tt.mpc.BANK.with_suffix('.json'))['ready'])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, 'local')
    digest = tt.school.digest_json
    with tt.mpc.centered(ready):
        a = tt.mpc.arena(width=64, height=48)
        cad = tt.mpc.arena(width=64, height=48, detail='cad')
        clear = tt.school.CourtClearance(cad.model, articulated=True)
        try:
            a.launch(live['shot'], card=c)
            a.partner.reset(seed=c['seed'])
            guarded(a, clear)
            contacts = []
            with contact_observer(a, contacts):
                for u in live['actions']:
                    a.exchange(np.asarray(u), tt.mpc.FAR_COMMAND)
            verify_clearance(a)
            checked = a.clearance_result()
            if (checked['penetration_samples'] or digest(a.events) != digest(live['events'])
                    or digest(a.point_placements()) != digest(live['placements'])):
                raise ValueError('Long live tape did not replay with full CAD and original physics')
        finally:
            a.close()
            cad.close()
    with tt.school.enabled(), tt.mpc.centered(ready), patch.object(tt.opt, 'RNG', tt.SALT), patch.object(tt, 'Population', pilot.TimedPopulation):
        a = tt.mpc.arena()
        cam, rig, *limits = tt.mpc.resources(a)
        actor = tt.actor_factory(raw, limits, 'regulation', held=[c['id']])
        try:
            tt.course.resume(actor, checkpoint, dict(checkpoint_sha256=source['checkpoint_sha256'],
                 rows=[None] * (source['serial_before'] - 1) + [dict(memory=dict(after=live['memory']['before']))]))
            frozen = tt.mpc.play(a, cam, rig, *limits, ready, c, live['shot'], raw, actor,
                                  tt.course.OPTIC, 'frozen', 240, 20)
            audit_opponent(c, frozen)
            if not frozen['memory']['before'] == live['memory']['before'] == frozen['memory']['after']:
                raise ValueError('Frozen comparator was not cloned from the live point-start memory')
        finally:
            actor.close()
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()
    first = next((i for i,(a,b) in enumerate(zip(live['actions'], frozen['actions'])) if a != b), None)
    tt._write(record.with_name(record.name + '-proof.json.gz'), dict(source=tt._hash(snapshot),
              controls=len(live['actions']), contacts=len(contacts), clearance=checked, first_action_difference=first,
              frozen=frozen, matched=pilot.compare(frozen, live)))
    print('replayed', c['id'], live['score']['learner'], 'frozen', frozen['score']['learner'], checked, flush=True)


def report():
    plan, treated, original = map(tt._read, (PLAN, OUT, CONTROL))
    if treated['protocol'] != tt._hash(PLAN) or original['cards'][BEGIN:END] != plan['cards']:
        raise ValueError('Paired ordinary schedule differs')
    control = original['rows'][BEGIN:END]
    if control and control[0]['memory']['before'] != plan['carry_digest']:
        raise ValueError('Ordinary comparison did not start from the exact checkpoint')
    pairs = [dict(card=c, arms=dict(stock=dict(a, extra_search=[]), regulation=dict(b, extra_search=b['expanded'])),
                  matching=pilot.compare(a, b)) for c,a,b in zip(plan['cards'], control, treated['rows'])]
    if any(a['shot'] != b['shot'] for a,b in (x['arms'].values() for x in pairs)):
        raise ValueError('A paired ordinary launch differs')
    untouched = set(plan['untouched_in_tt124'])
    basis = {r['id'] for r in tt._read(tt.opt.sensitivity.MODEL)['observations'] if 'entry' in r}
    with np.load(tt.opt.few.MODEL) as f:
        basis.update(f['ids'].tolist())
    basis_overlap = {c['id'] for c in plan['cards']} & basis
    summary = dict(protocol=tt._hash(PLAN), ordinary_source_sha256=tt._hash(CONTROL), added_source_sha256=tt._hash(OUT),
                   identical_initial_memory=plan['carry_digest'], starting_serial=plan['carry_serial'],
                   compared=len(pairs), paid=len(treated['rows']), ordinary_paid=len(control),
                   complete=treated['complete'] and len(pairs)==len(plan['cards']),
                   all=pilot.tally(pairs), untouched=pilot.tally([p for p in pairs if p['card']['id'] in untouched]),
                   old_motor_basis_overlap=sorted(basis_overlap),
                   untouched_and_not_old_motor_basis=pilot.tally([p for p in pairs if p['card']['id'] in untouched - basis_overlap]),
                   per_point=[dict(id=p['card']['id'], own=[p['arms'][m]['score']['learner'] for m in pilot.MODES],
                                   matching=p['matching']) for p in pairs])
    tt._write(tt.ROOT / 'sustain.summary.json', summary)
    print('matched', summary['compared'], 'treated', summary['paid'], summary['all'], flush=True)


def retained_credit(rows, tags, initial_serial):
    episodes, selected = set(), set()
    for i, row in enumerate(rows, 1):
        retained = 0
        issued = [x['tick'] for x in row['expanded'] if x['issued']]
        for offer in row['placements']['delivered']:
            if not offer['near_landed']:
                continue
            retained += 1
            tag = ('live', i + initial_serial, retained)
            episodes.add(tag)
            far, near = offer.get('far_contact'), offer.get('near_contact')
            if far and near and any(far['step'] <= tick <= near['step'] for tick in issued):
                selected.add(tag)
        if retained != row['score']['learner']:
            raise ValueError('Could not align achieved basic-course motor credit')
    actual = Counter(literal_eval(x) for x in tags)
    return dict(archive_slots=sum(actual.values()), earned_new_episodes=len(episodes),
                new_episodes_retained=sum(t in actual for t in episodes),
                new_fragment_slots=sum(actual[t] for t in episodes),
                issued_during_achieved_approach_episodes=len(selected),
                issued_during_achieved_approach_episodes_retained=sum(t in actual for t in selected),
                issued_during_achieved_approach_fragment_slots=sum(actual[t] for t in selected),
                scope='An added action was selected during the achieved approach. Later replanning may have superseded it. These are actual movement fragments and not virtual candidate templates.')


def export():
    """Materialize the exact completed bank without retaining the expanded planner."""
    plan, saved, ordinary = map(tt._read, (PLAN, OUT, tt.FRESH_PLAN))
    n = len(saved['rows'])
    if n != END - BEGIN or not saved['complete'] or saved['protocol'] != tt._hash(PLAN):
        raise ValueError('The final portable memory must include all 72 chronological points')
    if plan['cards'] != ordinary['practice'][BEGIN:END]:
        raise ValueError('Portable bank inputs differ from assigned training identities')
    seen = ordinary['practice'][:END]
    final = saved['rows'][-1]
    output = PORTABLE.with_suffix('.npz')
    path = weights_at(n)
    if not path.exists() and output.exists():
        path = output
    if final['checkpoint_sha256'] != tt._hash(path):
        raise ValueError('Final online bank and its achieved point differ')
    with np.load(path) as f:
        serial = int(f['serial'])
        credit = retained_credit(saved['rows'], f['tags'], plan['carry_serial'])
    if serial != plan['carry_serial'] + n:
        raise ValueError('The chronological update count was not preserved')
    temporary = output.with_suffix('.npz.tmp')
    copyfile(path, temporary)
    temporary.replace(output)
    if tt._hash(output) != final['checkpoint_sha256']:
        raise ValueError('Materializing portability changed the learned values')
    held = tt._read(Path('artifacts/tt123_continual_transfer/protocol.json'))['assessment']
    fork_ids = {x['id'] for x in tt._read(tt.PLAN)['cases']}
    pilot_ids = {x['id'] for x in tt._read(pilot.PLAN)['cards']}
    tags = [dict(position=j+1, release=c['id'], fork=c['id'] in fork_ids, pilot=c['id'] in pilot_ids)
            for j,c in enumerate(held) if c['id'] in (fork_ids | pilot_ids)]
    if {r['id'] for r in held} & {r['id'] for r in seen}:
        raise ValueError('TT123 independent transfer deck intersects the actual training stream')
    tt._write(PORTABLE, dict(ready=tt._read(tt.mpc.BANK.with_suffix('.json'))['ready'], cards=seen,
              rows=[None] * (len(seen)-1) + [dict(memory=dict(after=final['memory']['after']))],
              serial=serial, checkpoint_sha256=final['checkpoint_sha256'], starting_serial=plan['carry_serial'],
              starting_checkpoint_sha256=plan['carry_weights'], origin_receipt_sha256=plan['carry_source'],
              course=tt._hash(OUT), protocol=tt._hash(PLAN), ordinary_policy_expansion=False,
              retained_credit=credit, tt123_diagnostic_or_pilot_overlap=tags))
    print('portable', PORTABLE, 'serial', serial, 'sha256', final['checkpoint_sha256'], 'tt123_tags', tags, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('seal', 'run', 'report', 'proof', 'export'))
    p.add_argument('--feeds', type=Path, default=Path('/tmp/tt25-rallies.json'))
    p.add_argument('--n', type=int, default=END-BEGIN)
    p.add_argument('--assignment', type=int)
    args = p.parse_args()
    if args.mode == 'seal':
        seal(args.feeds)
    elif args.mode == 'run':
        run(args.feeds, args.n)
    elif args.mode == 'proof':
        if args.assignment is None:
            p.error('proof requires an assignment from 121 to 192')
        proof(args.assignment)
    elif args.mode == 'export':
        export()
    else:
        report()
