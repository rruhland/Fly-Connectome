"""Bounded native on-policy coaching and planner-free transition-actor tests."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import ast
import hashlib

import numpy as np

from . import tt480_transition_actor as actor
from . import tt480_coach_fit as fit
from . import tt476_teacher_capacity as source
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT = actor.ROOT
PLAN = ROOT/'native.protocol.json'
MOTOR, MP = source.motor, source.MP


class BudgetComplete(Exception):
    pass


def budget():
    paid = 0.
    for folder in ('source', 'practice', 'exam'):
        for f in (ROOT/folder).glob('*.json.gz'):
            paid += _read(f)['summary']['cpu_s']
    if (ROOT/'parity.json').exists():
        paid += _read(ROOT/'parity.json')['summary']['cpu_s']
    limit = _read(PLAN).get('maximum_campaign_cpu_s')
    if limit is not None and paid >= limit:
        _write(ROOT/'bounded-stop.json', dict(completed_native_cpu_s=paid,
            reason='Campaign bound checked between complete native points'))
        raise BudgetComplete()


def seal():
    if PLAN.exists():
        return _read(PLAN)
    allocation = ROOT/'allocation.json'
    p = source.direct.lesson.prior.seal(allocation, Path(__file__), 4801204, 0, 480)
    by = {k: [c for c in p['assessment'] if c['exposure'] == k] for k in ('compact', 'lateral')}
    practice = [*by['compact'][:2], *by['lateral'][:2]]
    fresh = [*by['compact'][2:6], *by['lateral'][2:6]]
    old = _read(source.direct.PLAN)
    retention = []
    used = {c['id'] for c in p['assessment']}
    taught = {v['release'] for v in _read(ROOT/'initial-fit.json')['source_points']}
    for mode in ('compact', 'lateral'):
        retention.extend([c for c in old['assessment'] if c['exposure'] == mode
                          and c['id'] not in used|taught][:2])
    if len(practice) != 4 or len(fresh) != 8 or len(retention) != 4:
        raise ValueError('Insufficient outcome-blind source-disjoint practice/held/retention starts')
    shots = dict(p['shots'])
    shots.update({str(c['id']): old['shots'][str(c['id'])] for c in retention})
    s = _read(source.PLAN)
    sources = [next(c for c in s['assessment'] if c['id'] == i) for i in (11820, 8524)]
    shots.update({str(c['id']): s['shots'][str(c['id'])] for c in sources})
    q = dict(schema='tt480_onpolicy_transition_coaching_v1', practice=practice, fresh=fresh,
        retention=retention, source_diagnostics=sources, shots=shots,
        pins={str(p): _hash(p) for p in [Path(__file__), Path(actor.__file__), fit.PLAN,
                    fit.MODEL, source.PLAN, Path(source.__file__), Path(source.far.__file__)]},
        native_core=0, niceness=5, maximum_campaign_cpu_s=800,
        practice_schedule='Four complete genuinely new physical points. First two use6 public inbound student controls before actual expert owns remaining incoming; next two use12. Student owns outward/recovery. All student-caused early failures count. Expert observes actual attained student q/ref; no fictional teacher target or unissued command is a motor label. Update readouts after each two points, keep all initial coaching. All actual transitions train inverse; actor updates only from6 consecutive actually expert-issued actions.',
        assessment='Initial and final frozen transition actor and unchanged TT458 each play all8 new points under same original native TT463 opponent law. At least first4 (two widths) run even if source weak; continue8 only with real source improvement after coaching. Four old TT458 release/draws are a newly paired retention panel under current TT463; do not reuse old opponent scores. No expert object or nominal near model is constructed for pupil assessment. All native points finish; CPU bound checked between points. Source11820/8524 are training diagnostics, not held evidence.',
        parity='First256 actual11820 teacher commands replayed from launch with exact event prefix and causal public q/ref/x checks. Verify rails equal fit stride. This instrumentation prefix is paid and not counted as a completed game.',
        final_choice='Last scheduled checkpoint only. No successful-checkpoint selection, gain/feature sweep, extra candidate budget, hidden observation or action-tape playback by student. Direct actor emits one continuous five-joint increment each60Hz control from ordinary30Hz stereo/60Hz encoders.')
    _write(PLAN, q)
    print('native sealed', _hash(PLAN), 'practice', [c['id'] for c in practice],
          'fresh', [c['id'] for c in fresh], flush=True)
    return q


def initialize(expert=False):
    import os
    os.sched_setaffinity(0, {0})
    if os.getpriority(os.PRIO_PROCESS, 0) < 5:
        os.nice(5-os.getpriority(os.PRIO_PROCESS, 0))
    source.worker([0], 'teacher' if expert else 'direct')
    p = _read(PLAN)
    a, res = MOTOR.WORLD[0]
    if not np.array_equal(res[2], fit.stride()):
        raise ValueError('Learned command units differ from real native rails')
    return p


def native(c, shot, model, *, delay=None, forced=None):
    """Each observed frame precedes the actual corresponding issued command."""
    a, res = MOTOR.WORLD[0]
    cam, rig, stride, lo, hi = res
    ready = np.asarray(_read(source.PLAN)['ready'])
    pupil = actor.Player(model) if forced is None else None
    teacher = source.TEACHER if delay is not None else None
    if delay is not None and teacher is None:
        raise ValueError('Actual expert not initialized')
    if teacher is not None:
        teacher.begin()
        teacher.serial = source.SERIAL+c['index']
    a.launch(shot, card=c)
    a.partner.reset(seed=c['seed'])
    eye = MP.Vision(rig, a.control_dt, raw=True)
    eye.eye = MP.LearnedOptics(eye.eye, source.G.COURSE.OPTIC)
    reference = ready.copy()
    rows, issued, owns, interventions = [], [], [], []
    inbound, count, was_expert, sensed = False, 0, False, False
    search_calls = 0
    wall, cpu = monotonic(), process_time()
    search = None if teacher is None else teacher.search

    def counted(*args, **kw):
        nonlocal search_calls
        search_calls += 1
        return search(*args, **kw)

    with patch.object(MOTOR.C.core, 'draw', MOTOR.draw), source.far.enabled(interventions):
        if teacher is not None:
            teacher.search = counted
        try:
            limit = len(forced) if forced is not None else a.max_steps
            for t in range(limit):
                q = a.joints.copy()
                x = MP.observed(eye, t, cam.capture() if t % 2 == 0 else None, q)
                if x is not None and x[4] > .9:
                    inbound, count = False, 0
                elif x is not None and x[4] < -.9:
                    if not inbound:
                        inbound, count = True, 0
                if inbound:
                    count += 1
                expert = teacher is not None and inbound and delay < count <= 70
                if forced is not None:
                    u = np.asarray(forced[t])
                    student = u.copy()
                else:
                    student = pupil.command(x, q, reference, stride, lo, hi)
                    u = student.copy()
                if teacher is not None:
                    if expert:
                        if not was_expert:
                            teacher.best = None
                            teacher.next = t
                        if x is not None and x[4] < -.9 and x[1] < -.90:
                            sensed = True
                        base = ready.copy()
                        if x is not None and (x[4] < -.9 or sensed and x[1] < .50):
                            target, confidence = source.RAW.get(x, q)
                            if target is not None:
                                base = ready+confidence*(target-ready)
                        desired = teacher.step(t, eye.eye, x, q, reference, base)
                        u = np.clip((np.clip(desired, lo, hi)-reference)/stride, -.8, .8)
                    else:
                        teacher.engine.observe(t, eye.eye, q, reference.copy())
                    was_expert = expert
                sent = np.clip(reference+u*stride, lo, hi)
                rows.append(dict(t=t, x=None if x is None else x.tolist(), q=q.tolist(),
                    ref=reference.tolist(), u=u.tolist(), expert=bool(expert), student_u=student.tolist()))
                owns.append(bool(expert))
                _, _, done, capped, _ = a.exchange(u, MP.FAR_COMMAND)
                issued.append(u.tolist())
                reference = sent
                if done or capped:
                    break
        finally:
            if teacher is not None:
                teacher.search = search
    record = dict(actions=issued, events=a.events, placements=a.point_placements(),
                  public_demonstration=rows, expert_owner=owns, motor_audit=a.motor_audit())
    terminal = next((e for e in reversed(a.events) if e['kind'] in ('point', 'let', 'timeout')), None)
    outcomes = rally_outcomes(a.events)
    if forced is None and terminal is None:
        raise ValueError('A required complete native point has no terminal')
    summary = dict(legal=sum(v['legal'] for v in outcomes), powered=sum(v['powered'] for v in outcomes),
        offers=len(outcomes), opening=outcomes[0]['reward'] if outcomes else None,
        wins=sum(v['won_on_return'] for v in outcomes), terminal=terminal,
        ticks=len(issued), expert_ticks=sum(owns), search_calls=search_calls,
        pupil_cpu_s=None if pupil is None else pupil.cpu,
        pupil_calls=0 if pupil is None else pupil.calls,
        cpu_s=process_time()-cpu, wall_s=monotonic()-wall,
        far_recovery_cpu_s=sum(r.get('cpu_s', 0.) for r in interventions))
    return dict(id=c['id'], field=c['exposure'], summary=summary, record=record,
                far_interventions=interventions)


def write_result(path, value):
    _write(path, dict(value, tt480_protocol_sha256=_hash(PLAN)))
    s = value['summary']
    print(path.name, value['id'], s['legal'], s['powered'], s['ticks'],
          'expert', s.get('expert_ticks', 0), 'CPU', round(s['cpu_s'], 3), flush=True)


def source_trials():
    p = initialize()
    root = ROOT/'source';root.mkdir(exist_ok=True)
    parity = ROOT/'parity.json'
    if not parity.exists():
        c = p['source_diagnostics'][0]
        original = _read(source.ROOT/'teacher/001.json.gz')['record']
        got = native(c, p['shots'][str(c['id'])], fit.MODEL, forced=original['actions'][:256])
        expected = original['public_demonstration'][:len(got['record']['actions'])]
        err = dict(q=0., ref=0., x=0.)
        for a, b in zip(got['record']['public_demonstration'], expected, strict=True):
            for key in err:
                if a[key] is None or b[key] is None:
                    if a[key] is not b[key]:raise ValueError('Public visibility parity differs')
                else:err[key] = max(err[key], float(np.max(abs(np.asarray(a[key])-b[key]))))
        until = len(expected)/60
        event_exact = digest_json(got['record']['events']) == digest_json([e for e in original['events'] if e['time'] <= until+1.e-8])
        _write(parity, dict(public_max_error=err, exact_event_prefix=event_exact,
                           actual_control_ticks=len(expected), summary=got['summary']))
        if max(err.values()) > 1.e-10 or not event_exact:
            raise ValueError('Native coaching replay differs from its actual source')
    for c in p['source_diagnostics']:
        dest = root/f"initial-{c['id']}.json.gz"
        if not dest.exists():
            write_result(dest, native(c, p['shots'][str(c['id'])], fit.MODEL))


def practice():
    p = initialize(True)
    home, original = fit.samples()
    samples = [s for i, s, summary in original]
    current = fit.MODEL
    initial = actor.load(fit.MODEL)
    root = ROOT/'practice';root.mkdir(exist_ok=True)
    for block in range(1):
        for j, c in enumerate(p['practice'][2*block:2*block+2]):
            dest = root/f'{block}-{j}.json.gz'
            if not dest.exists():
                budget()
                got = native(c, p['shots'][str(c['id'])], current, delay=6 if block == 0 else 12)
                write_result(dest, dict(got, student_model_sha256=_hash(current)))
            got = _read(dest)
            if got['student_model_sha256'] != _hash(current):
                raise ValueError('On-policy source model differs')
            sample = actor.pack(got['record']['public_demonstration'], home, fit.stride(),
                                got['record']['expert_owner'])
            if sample is not None:
                samples.append(sample)
        before = current
        current = ROOT/f'block-{block+1}.npz'
        start = process_time()
        package = actor.fit(samples, previous=initial)
        actor.save(current, package, home)
        _write(ROOT/f'block-{block+1}-update.json', dict(before=_hash(before), after=_hash(current),
            actor_rows=package['training_actor_rows'], inverse_rows=package['training_inverse_rows'],
            actual_coached_points=2*block+2, refit_cpu_s=process_time()-start,
            basis_unchanged=True, checkpoint_selection='scheduled final only'))
        print('updated', block+1, package['training_actor_rows'], package['training_inverse_rows'], flush=True)


def exam():
    p = initialize()
    warm = ROOT/'block-1.npz'
    if not warm.exists():raise ValueError('Complete scheduled actual coaching first')
    root = ROOT/'exam';root.mkdir(exist_ok=True)
    for c in p['source_diagnostics']:
        dest = root/f"source-final-{c['id']}.json.gz"
        if not dest.exists():
            write_result(dest, native(c, p['shots'][str(c['id'])], warm))
    gains = sum(_read(root/f"source-final-{c['id']}.json.gz")['summary']['legal']
                for c in p['source_diagnostics']) > sum(
        _read(ROOT/'source'/f"initial-{c['id']}.json.gz")['summary']['legal'] for c in p['source_diagnostics'])
    fresh = p['fresh']  # Parent amendment: all8, independent of source outcomes.
    for scope, cards in (('fresh', fresh), ('retention', p['retention'])):
        for c in cards:
            for role, model in (('direct', None), ('initial', fit.MODEL), ('final', warm)):
                dest = root/f"{scope}-{c['id']}-{role}.json.gz"
                if dest.exists():continue
                # Finish every parent-assigned frozen test; native episode caps stay original.
                if model is None:
                    got = source.run_one((c, p['shots'][str(c['id'])], 'direct'))
                else:
                    got = native(c, p['shots'][str(c['id'])], model)
                write_result(dest, dict(got, role=role, scope=scope))
    _write(ROOT/'exam-complete.json', dict(source_improved=bool(gains), fresh_points_per_role=len(fresh),
        retention_points_per_role=len(p['retention']), endpoint_sha256=_hash(warm), complete=True))


if __name__ == '__main__':
    parser = ArgumentParser();parser.add_argument('mode', choices=('seal', 'source', 'practice', 'exam'))
    a = parser.parse_args()
    if a.mode == 'seal':seal()
    else:
        p = _read(PLAN)
        if any(_hash(Path(f)) != h for f, h in p['pins'].items()):raise ValueError('Native source pin changed')
        if 'shared_helper_callable_sha256' in p:
            names = p['shared_helper_callable_sha256']
            actual = {v.name: hashlib.sha256(ast.dump(v, include_attributes=False).encode()).hexdigest()
                      for v in ast.parse(Path(source.__file__).read_text()).body
                      if isinstance(v, ast.FunctionDef) and v.name in names}
            if actual != names:raise ValueError('Acting helper callable changed')
        wall, cpu = monotonic(), process_time()
        try:
            dict(source=source_trials, practice=practice, exam=exam)[a.mode]()
        except BudgetComplete:
            print('Stopped at complete-point native budget', flush=True)
        finally:
            f = ROOT/f'{a.mode}-worker-clock.json'
            old = _read(f) if f.exists() else dict(segments=[])
            old['segments'].append(dict(cpu_s=process_time()-cpu, wall_s=monotonic()-wall))
            _write(f, old)
