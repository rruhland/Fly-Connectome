"""Autonomous DAgger roll-ins; the shadow expert never drives their live arm."""
from argparse import ArgumentParser
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import ast
import hashlib
import os
import shutil

import numpy as np

from . import tt488_shadow_policy as policy
from . import tt487_teacher_residual as initial
from . import tt476_teacher_capacity as expert
from . import tt478_short_footwork as opponent
from . import tt462_streak_match as streak
from . import tt462_streak_witness as judge
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = policy.ROOT
PLAN = ROOT/'protocol.json'
SEED = 4881204
BLOCKS, PER_BLOCK, TRAIN_TICKS = 3, 8, 480
SOURCE_BANK = initial.ROOT/'residual.npz'
MOTOR, MP = expert.motor, expert.MP


def ast_hash(path, names):
    return {n.name: hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest()
            for n in ast.parse(Path(path).read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names}


def seal():
    if PLAN.exists():return _read(PLAN)
    ROOT.mkdir(parents=True, exist_ok=True)
    pool, raw = streak.measured()
    _, _, seeds, deny, limits, _ = pool.reference.candidate_pool()
    manifests = set(expert.G.manifests(before=1000))
    for folder in ROOT.parent.glob('tt[0-9][0-9][0-9]_*'):
        if folder == ROOT:continue
        for pattern in ('*protocol*.json', '*plan.json', '*starts.json', '*allocation.json', '**/protocol.json'):
            manifests.update(folder.glob(pattern))
    # Old completed programmes often list the entire eligible source pool as
    # potential continuations. Exclude actual issued continuation cards instead.
    for folder in ROOT.parent.glob('tt4[0-9][0-9]_*'):
        manifests.update(folder.rglob('streak-*.json.gz'))
        if folder.name.startswith(('tt462_', 'tt474_')):
            manifests.update(folder.rglob('*.json.gz'))
    for path in sorted(manifests):
        doc = _read(path)
        for c in expert.G.fresh.records(doc):
            i = c.get('id', c.get('release'))
            if isinstance(i, int):deny.add(i)
            seeds.update(c[k] for k in ('seed', 'reply_seed') if isinstance(c.get(k), int))
    def fingerprint(i):return digest_json({k: v for k, v in pool.rotate(raw[i]).items() if k != 'id'})
    known = {fingerprint(i) for i in deny if i in raw}
    available = []
    for i in sorted(pool.eligible(raw, deny, limits)):
        f = fingerprint(i)
        if i % 16 != 5 and f not in known:
            available.append(i);known.add(f)
    rng = np.random.default_rng(SEED)
    primary = [i for i in available if i % 16 == 8]
    rng.shuffle(primary)
    if len(primary) < 48:raise ValueError(f'Insufficient unused residue8 starts: {len(primary)}')
    def seed():
        while (s := int(rng.integers(1, 2**30))) in seeds:pass
        seeds.add(s);return s
    train, held = [], []
    for mode in ('compact', 'lateral'):
        candidates = [dict(pool.card(i, 'full', j, seed()), opening='random', profile='reach',
                           exposure=mode, reply_seed=seed()) for j, i in enumerate(primary[:24])]
        del primary[:24]
        candidates.sort(key=lambda c: MOTOR.draw(c, 0)[0])
        for q, group in enumerate(np.array_split(np.arange(24), 4)):
            order = rng.permutation(group)
            train.extend(candidates[int(j)] for j in order[:3])
            held.extend(candidates[int(j)] for j in order[3:3+(2 if q in (0, 3) else 1)])
    rng.shuffle(train);rng.shuffle(held)
    train = [dict(c, index=j) for j, c in enumerate(train)]
    held = [dict(c, index=j) for j, c in enumerate(held)]
    used = {c['id'] for c in train+held}
    continuation = [i for i in available if i not in used]
    rng.shuffle(continuation);continuation = continuation[:64]
    if len(continuation) < 32:raise ValueError('Insufficient disjoint continuation measurements')
    shutil.copyfile(SOURCE_BANK, ROOT/'bank-0.npz')
    retention = expert.direct.jobs('old')
    if len(retention) != 24:raise ValueError('Expected complete original24 retention panel')
    old = []
    for j, (c, shot, _, _) in enumerate(retention):
        original = Path('artifacts/tt489_direct_streaks/retention')
        paths = {role: original/f'{j:02d}-{role}.json.gz' for role in ('raw', 'residual')}
        if not all(p.exists() for p in paths.values()):raise ValueError('Original raw/cold retention not complete')
        old.append(dict(card=c, shot=shot, index=j,
                        baselines={role: dict(path=str(path), sha256=_hash(path)) for role, path in paths.items()}))
    pins = [Path(__file__), Path(policy.__file__), SOURCE_BANK, ROOT/'bank-0.npz', initial.PLAN,
            expert.PLAN, expert.BANK, expert.G.weights(expert.BANK), MP.BANK,
            expert.G.COURSE.OPTIC, Path(opponent.__file__),
            Path('artifacts/tt478_short_footwork/qualification-results.json')]
    p = dict(schema='tt488_autonomous_shadow_dagger_v1', seed=SEED, assessment=held,
        practice=train, retention=old, continuation_ids=continuation,
        reserved_continuation=[dict(id=i, mode='full', seed=0, reservation_only=True) for i in continuation],
        shots={str(c['id']): pool.rotate(raw[c['id']]) for c in train+held},
        pins={str(f): _hash(f) for f in pins},
        helper_ast={str(Path(initial.__file__)): ast_hash(initial.__file__, ('Observation', 'legacy')),
                    str(Path(initial.local.__file__)): ast_hash(initial.local.__file__, ('Sensor',)),
                    str(Path(expert.__file__)): ast_hash(expert.__file__, ('seal', 'worker'))},
        training=dict(blocks=BLOCKS, starts_per_block=PER_BLOCK, max_controls_per_start=TRAIN_TICKS,
                      maximum_shadow_queries_per_start=64, query_every_controls=2,
                      phase='Only actual valid public inward fit:-1.62<y<-.49,z>.77 at30Hz exposures. Fresh nominal plan from actual q/ref; no stale unissued action lease.'),
        method='Every training command is the autonomous pupil. Query expert targets are unissued and unvalidated, never rewards. Preserve original learned base exactly and append only instantaneous target residual labels after each8-point block. All initial rows retained, fixed local affine60-neighbor/.035 rule; no parameter/checkpoint selection.',
        assessment_rules='Final scheduled checkpoint vs initialTT487 and raw learned field, ALL12 new TT478 full win-carry streaks until own playable fault; winning points and unplayed feeds follow TT489 public counter. Original finite native point timeout is censored, never success. Separately final on all24 original-opponent retention points, using pinned actual original raw/cold baselines after native parity; never call those TT478 streaks.',
        validation='First two chronological training opening misses with nonzero shadow suggestion get separate6-control actually issued expert corrections on identical replayed prefix, pupil resumes. These are excluded from fitting and cannot be called autonomous; all failures retained.',
        core=0, niceness=5)
    _write(PLAN, p)
    print('TT488 sealed', _hash(PLAN), 'train', len(train), 'held', len(held), flush=True)
    return p


def check():
    p = _read(PLAN)
    if any(_hash(Path(f)) != h for f, h in p['pins'].items()):raise ValueError('Frozen TT488 source changed')
    for f, names in p['helper_ast'].items():
        if ast_hash(f, names) != names:raise ValueError('Inference/teacher helper changed')
    return p


def initialize(shadow):
    os.sched_setaffinity(0, {0})
    if os.getpriority(os.PRIO_PROCESS, 0) < 5:os.nice(5-os.getpriority(os.PRIO_PROCESS, 0))
    expert.worker([0], 'teacher' if shadow else 'direct')
    if not shadow and expert.TEACHER is not None:raise ValueError('Expert constructed for frozen assessment')


def native(card, shot, bank_path, *, shadow=False, max_ticks=None, original_opponent=False,
           counter=None, validate_at=None):
    a, resources = MOTOR.WORLD[0]
    cam, rig, stride, lo, hi = resources
    ready = np.asarray(_read(expert.PLAN)['ready'])
    pupil = policy.Player(bank_path)
    teacher = expert.TEACHER if shadow or validate_at is not None else None
    if (shadow or validate_at is not None) and teacher is None:raise ValueError('Missing shadow expert')
    base_check = initial.Observation()
    before_memory = None
    if teacher is not None:
        teacher.begin();before_memory = teacher.priors.digest()
    launches = a.launches
    a.launch(shot, card=card);a.partner.reset(seed=card['seed'])
    eye = MP.Vision(rig, a.control_dt, raw=True)
    eye.eye = MP.LearnedOptics(eye.eye, expert.G.COURSE.OPTIC)
    reference = ready.copy()
    observations, commands, queries, far_audit = [], [], [], []
    teacher_cpu, search_calls, camera_pairs, max_base_error = 0., 0, 0, 0.
    search = None if teacher is None else teacher.search
    def measured(*args, **kw):
        nonlocal search_calls
        search_calls += 1
        return search(*args, **kw)
    wall, cpu = monotonic(), process_time()
    with patch.object(MOTOR.C.core, 'draw', MOTOR.draw), (nullcontext() if original_opponent else opponent.enabled(far_audit)):
        if teacher is not None:teacher.search = measured
        try:
            for t in range(a.max_steps if max_ticks is None else min(max_ticks, a.max_steps)):
                q = a.joints.copy()
                frames = cam.capture() if t % 2 == 0 else None
                camera_pairs += frames is not None
                x = MP.observed(eye, t, frames, q)
                u = pupil.command(x, q, reference, stride, lo, hi)
                original_u = u.copy()
                applied_expert = validate_at is not None and validate_at <= t < validate_at+6
                request = (shadow and len(queries) < 64 and t % 2 == 0 and x is not None
                           and x[4] < -.9 and -1.62 < x[1] < -.49 and x[2] > .77)
                if teacher is not None:
                    base = base_check.base(x, q).copy()
                    max_base_error = max(max_base_error, float(np.max(abs(base-pupil.last_base))))
                    start = process_time()
                    if request or applied_expert:
                        teacher.best = None;teacher.next = t
                        live_time = float(a.data.time)
                        desired = teacher.step(t, eye.eye, None if x is None else x.copy(),
                                               q.copy(), reference.copy(), base.copy())
                        target = np.asarray(desired).copy()
                        suggestion = np.clip((np.clip(target, lo, hi)-reference)/stride, -.8, .8)
                        if float(a.data.time) != live_time or not np.array_equal(a.joints, q):
                            raise ValueError('Shadow advanced or altered the actual plant')
                        if request:
                            queries.append(dict(t=t, key=pupil.last_key.tolist(),
                                target_residual=(target[:5]-base[:5]).tolist(),
                                base_ref=base.tolist(), expert_desired_ref=target.tolist(),
                                expert_executable_u=suggestion.tolist(), student_u=original_u.tolist(),
                                cpu_s=process_time()-start, executed=False,
                                reward_label=False, validated_actual_return=False))
                        if applied_expert:u = suggestion
                    else:
                        teacher.engine.observe(t, eye.eye, q.copy(), reference.copy())
                    teacher_cpu += process_time()-start
                if not applied_expert and not np.array_equal(u, original_u):
                    raise ValueError('Unissued shadow suggestion changed the student command')
                observations.append(dict(t=t, x=None if x is None else x.tolist(),
                    q=q.tolist(), ref=reference.tolist(), u=u.tolist(), student_u=original_u.tolist(),
                    expert_actuated=bool(applied_expert)))
                _, _, done, capped, info = a.exchange(u, MP.FAR_COMMAND)
                if counter is not None:counter.observe(info['events'])
                commands.append(u.tolist())
                reference = np.clip(reference+u*stride, lo, hi)
                if done or capped:break
        finally:
            if teacher is not None:teacher.search = search
    if a.launches != launches+1:raise ValueError('Hidden relaunch')
    if teacher is not None and teacher.priors.digest() != before_memory:raise ValueError('Shadow teacher learned during query')
    if max_base_error > 1.e-12:raise ValueError('Shadow changed the exact learned base representation')
    events = list(a.events)
    terminal = next((e for e in reversed(events) if e['kind'] in ('point', 'let', 'timeout')), None)
    outcomes = rally_outcomes(events)
    actual_expert = sum(r['expert_actuated'] for r in observations)
    if shadow and validate_at is None and actual_expert:
        raise ValueError('Expert actuated in autonomous training')
    summary = dict(legal=sum(r['legal'] for r in outcomes), powered=sum(r['powered'] for r in outcomes),
        offers=len(outcomes), opening=outcomes[0]['reward'] if outcomes else None,
        terminal=terminal, censored=terminal is None or terminal['kind'] == 'timeout',
        ticks=len(commands), camera_pairs=int(camera_pairs), expert_actuated_controls=actual_expert,
        shadow_labels=len(queries), shadow_search_calls=search_calls,
        shadow_step_cpu_s=sum(r['cpu_s'] for r in queries), shadow_total_cpu_s=teacher_cpu,
        pupil_cpu_s=pupil.cpu, cpu_s=process_time()-cpu, wall_s=monotonic()-wall,
        maximum_base_ref_error=max_base_error)
    return dict(card=card, shot=shot, summary=summary, actions=commands, events=events,
        placements=a.point_placements(), public=observations, unissued_queries=queries,
        far_interventions=far_audit, checkpoint_sha256=None if bank_path is None else _hash(bank_path))


def parity():
    p = check();initialize(True)
    c = next(c for c in _read(initial.PLAN)['held'] if c['id'] == 10151)
    shot = _read(initial.PLAN)['shots'][str(c['id'])]
    off = native(c, shot, ROOT/'bank-0.npz')
    on = native(c, shot, ROOT/'bank-0.npz', shadow=True)
    old = _read(initial.ROOT/'held-10151-residual.json.gz')
    exact = dict(commands=off['actions'] == on['actions'] == old['commands'],
                 events=digest_json(off['events']) == digest_json(on['events']) == digest_json(old['events']),
                 placements=digest_json(off['placements']) == digest_json(on['placements']) == digest_json(old['placements']))
    r = p['retention'][0]
    old_ret = _read(Path(r['baselines']['residual']['path']))
    keep = native(r['card'], r['shot'], ROOT/'bank-0.npz', original_opponent=True)
    retention_exact = (keep['actions'] == old_ret['actions'] and
                       digest_json(keep['events']) == digest_json(old_ret['events']) and
                       digest_json(keep['placements']) == digest_json(old_ret['placements']))
    _write(ROOT/'parity-off.json.gz', off);_write(ROOT/'parity-on.json.gz', on)
    _write(ROOT/'retention-parity.json.gz', keep)
    _write(ROOT/'parity.json', dict(exact=exact, retention_exact=retention_exact,
        shadow_labels=on['summary']['shadow_labels'], actual_expert_controls=on['summary']['expert_actuated_controls'],
        source_scores=[off['summary']['legal'], on['summary']['legal']],
        native_cpu_s=sum(d['summary']['cpu_s'] for d in (off, on, keep))))
    if not all(exact.values()) or not retention_exact:raise ValueError('Shadow/base/court parity failed')
    print('TT488 parity exact', exact, retention_exact, on['summary']['shadow_labels'], flush=True)


def train():
    p = check()
    proof = _read(ROOT/'parity.json')
    if not all(proof['exact'].values()) or not proof['retention_exact']:raise ValueError('Require actual shadow parity')
    initialize(True)
    for block in range(BLOCKS):
        current = ROOT/f'bank-{block}.npz'
        for c in p['practice'][block*PER_BLOCK:(block+1)*PER_BLOCK]:
            dest = ROOT/f"train-{c['index']:02d}.json.gz"
            if not dest.exists():
                d = native(c, p['shots'][str(c['id'])], current, shadow=True, max_ticks=TRAIN_TICKS)
                _write(dest, d)
                print('rollin', block+1, c['id'], d['summary']['legal'], d['summary']['shadow_labels'],
                      round(d['summary']['cpu_s'], 2), flush=True)
            elif _read(dest)['checkpoint_sha256'] != _hash(current):raise ValueError('Wrong on-policy checkpoint')
        with np.load(ROOT/'bank-0.npz') as z:keys, targets = z['keys'].copy(), z['targets'].copy()
        original_count = len(keys)
        additions = []
        for c in p['practice'][:(block+1)*PER_BLOCK]:
            additions.extend(_read(ROOT/f"train-{c['index']:02d}.json.gz")['unissued_queries'])
        start = process_time()
        if additions:
            keys = np.vstack((keys, np.asarray([r['key'] for r in additions], dtype=np.float32)))
            targets = np.vstack((targets, np.asarray([r['target_residual'] for r in additions], dtype=np.float32)))
        out = ROOT/f'bank-{block+1}.npz'
        np.savez_compressed(out, keys=keys, targets=targets)
        _write(ROOT/f'update-{block+1}.json', dict(before=_hash(current), after=_hash(out),
            original_rows=original_count, unissued_label_rows=len(additions),
            actually_earned_labels_from_queries=0, original_prefix_retained=True,
            expert_ever_actuated=False, update_cpu_s=process_time()-start,
            endpoint_choice='chronological scheduled update; no selection by score'))
        print('TT488 update', block+1, len(additions), _hash(out), flush=True)


def evaluate():
    p = check();initialize(False)
    final = ROOT/'bank-3.npz'
    if not final.exists():raise ValueError('Finish all three chronological blocks')
    for i, c in enumerate(p['assessment']):
        for role, model in (('raw', None), ('initial', ROOT/'bank-0.npz'), ('final', final)):
            path = ROOT/f'fresh-{i:02d}-{role}.json.gz'
            data = _read(path) if path.exists() else dict(plan=_hash(PLAN), role=role, complete=False, points=[], returns=0)
            count = streak.verify_stream(data, p, i)
            while not data['complete']:
                j = len(data['points']);card, shot = streak.serve(p, i, j)
                live = streak.PointCounter(count)
                got = native(card, shot, model, counter=live)
                _write(ROOT/f'fresh-point-{i:02d}-{role}-{j:02d}.json.gz', got)
                if got['summary']['censored']:
                    data.update(censored=True, incomplete_reason='Original native point timeout; no fabricated continuation')
                    _write(path, data)
                    raise ValueError('Save actual censored streak; cannot label it complete')
                point = dict(point_index=j, card=card, shot=shot, actions=got['actions'], events=got['events'],
                             placements=got['placements'], summary=got['summary'],
                             checkpoint_sha256=got['checkpoint_sha256'], **live.finish())
                independent = judge.update_count(count, judge.native_stats(point['events']))
                if independent['closing'] != point['closing_count']:raise ValueError('Streak referee differs')
                count = point['closing_count'];data['points'].append(point)
                data.update(returns=count, complete=point['reason'] == 'arm_fault')
                streak.verify_stream(data, p, i);_write(path, data)
            print('held streak', c['id'], role, count, flush=True)
    for r in p['retention']:
        dest = ROOT/f"retention-{r['index']:02d}-final.json.gz"
        if not dest.exists():
            got = native(r['card'], r['shot'], final, original_opponent=True)
            _write(dest, got)
            print('retention', r['card']['id'], got['summary']['legal'], flush=True)
    _write(ROOT/'assessment-complete.json', dict(fresh_streaks_per_role=12, original_retention_points=24,
        final_checkpoint_sha256=_hash(final), checkpoint_selection=False, complete=True))


if __name__ == '__main__':
    p = ArgumentParser();p.add_argument('mode', choices=('seal', 'parity', 'train', 'eval'));a = p.parse_args()
    if a.mode == 'seal':seal()
    else:
        wall, cpu = monotonic(), process_time()
        try:dict(parity=parity, train=train, eval=evaluate)[a.mode]()
        finally:
            f = ROOT/f'{a.mode}-clock.json';old = _read(f) if f.exists() else dict(segments=[])
            old['segments'].append(dict(cpu_s=process_time()-cpu, wall_s=monotonic()-wall));_write(f, old)
