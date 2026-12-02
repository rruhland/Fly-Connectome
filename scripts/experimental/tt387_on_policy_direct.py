"""Aggregate public-state stock corrections on real student-driven practice games."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_opponent as law, tt381_play as benchmark
from . import tt386_direct_rehearsal as direct
from . import tt388_direct_transfer as transfer
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt387_on_policy_direct')
PLAN = ROOT / 'protocol.json'
PRACTICE = ROOT / 'student-practice.json.gz'
AGGREGATE = ROOT / 'aggregated.npz'
HELD = ROOT / 'mixed.json.gz'
G, MP = law.G, law.G.MP
KEYS = ('features', 'labels', 'groups', 'phase')


def datasets(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: np.array(d[k]) for k in KEYS}


def seal(base):
    if direct.checked()['fixed_policy'] != _hash(base):
        raise ValueError('The unchanged TT386 learned archive is required')
    fresh = transfer.assign()['decks']; candidate = law.seal()['full_active']
    practice = {c['id'] for c in fresh['practice']['assessment']}
    held = {c['id'] for c in fresh['held']['assessment'] + candidate['assessment']}
    old = datasets(base)
    groups = set(old['groups'].tolist())
    if practice & (held | groups) or groups & held:
        raise ValueError('Training must exclude both the established mixed and independent held launches')
    paths = [base, Path(__file__), direct.PLAN, Path(direct.__file__), transfer.PLAN, law.PLAN, law.SOURCE, G.weights(law.SOURCE),
             Path(benchmark.__file__), G.COURSE.OPTIC, MP.BANK]
    doc = dict(schema='tt387-one-on-policy-aggregate-no-teacher-deployment-v1',
               base_path=str(base), inputs={str(x): _hash(x) for x in paths},
               practice=[c['id'] for c in fresh['practice']['assessment']],
               reused_mixed=[c['id'] for c in candidate['assessment']],
               untouched_fresh_held=[c['id'] for c in fresh['held']['assessment']],
               practice_policy='Complete eight TT388 practice points under unchanged mixed-height powered opponent. '
                               'The untouched TT386 student issues every real command. At each causal public packet a '
                               'frozen stock teacher can observe current RGB-tracker, encoders and prior issued reference, '
                               'and generates its own recommendation but never issues it. No future student frame, hidden '
                               'ball, physical event or expert-advanced plant is given to the teacher or fitted readout.',
               labels='On each original TT386 eligible public feature store the teacher first signed command and the '
                      'absolute reference implied by the next waypoint of its current lease, slew-limited from that first '
                      'reference. If no next waypoint is known use a one-clock hold. Keep all labelled eligible states, '
                      'regardless of the later real student score or teacher vote. Append once to exact original data. '
                      'Same TT386 stock-free readout and hyperparameters; no gradient fitting or simulated rollouts at deployment.',
               comparison='Compare against the unchanged TT386 policy on all completed reused TT381 mixed points, with no '
                          'observer, teacher or nominal near-arm search enabled in either deployed policy. Preserve exact '
                          'releases/physical draws/referee/cap. Report teacher query time and candidates separately from real '
                          'practice cost, actual legal own/far returns, median and same-input outcome changes. Keep TT388 '
                          'fresh held strictly outside training and leave it to the separately assigned independent test.')
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        if _read(PLAN) != doc:
            raise ValueError('The TT387 on-policy comparison changed after sealing')
    else:
        _write(PLAN, doc)
    return doc


class Query:
    """Non-actuating stock observer on each real student public packet."""

    def __init__(self, teacher, raw, stride, lower, upper, ready):
        self.teacher, self.raw = teacher, raw
        self.stride, self.lower, self.upper, self.ready = map(np.asarray, (stride, lower, upper, ready))
        self.sensed_inbound = False
        self.rows = []
        self.cpu_s = 0.
        self.count = Counter()

    def wire(self, goal, ref):
        return np.clip((np.clip(goal, self.lower, self.upper) - ref) / self.stride, -.8, .8)

    def __call__(self, tick, eye, x, q, ref, issued_u, feature, phase):
        started = process_time()
        teacher = self.teacher
        if x is not None and x[4] < -.9 and x[1] < -.90:
            self.sensed_inbound = True
        base = self.ready
        if x is not None and (x[4] < -.9 or (self.sensed_inbound and x[1] < .50)):
            target, confidence = self.raw.get(x, q)
            if target is not None:
                base = self.ready + confidence * (target - self.ready)
        before = len(teacher.notes)
        desired = teacher.step(tick, eye, x, q, ref, base)
        self.count['public_packets'] += 1
        self.count['stock_search_clocks'] += len(teacher.notes) - before
        if feature is not None and phase in (-1, 1):
            u = self.wire(desired, ref)
            ref1 = np.clip(ref + u * self.stride, self.lower, self.upper)
            age = tick - teacher.tick
            known = bool(teacher.best is not None and 0 <= age < teacher.lease - 1 and age + 1 < len(teacher.best))
            ref2 = ref1.copy()
            if known:
                next_u = self.wire(teacher.best[age+1], ref1)
                ref2 = np.clip(ref1 + next_u * self.stride, self.lower, self.upper)
            self.count['labelled_control_packets'] += 1
            self.count['label_with_next_waypoint'] += known
            self.count['label_where_teacher_u_differs'] += bool(np.any(u != issued_u))
            self.count[f'phase_{phase}_labels'] += 1
            self.rows.append(dict(tick=tick, feature=np.asarray(feature).tolist(),
                                  label=np.r_[u[:5], ref2[:5]].tolist(), phase=int(phase),
                                  hypothetical_teacher_u=u.tolist(), actual_student_u=np.asarray(issued_u).tolist(),
                                  next_teacher_waypoint_known=known))
        self.cpu_s += process_time() - started


def practice(base):
    doc = seal(base)
    policy = direct.Direct(base)
    if PRACTICE.exists() and any(r['tt387']['protocol_sha256'] != _hash(PLAN) for r in _read(PRACTICE)['rows']):
        raise ValueError('This practice checkpoint used a different public policy or label rule')

    def play(*args, **kwargs):
        actor, raw = args[10], args[9]
        before = actor.serial
        actor.begin()
        actor.serial = before  # Direct runtime writes the normal game serial exactly once.
        observer = Query(actor, raw, *args[3:7])
        row = direct.play(policy, observer=observer)(*args, **kwargs)
        for v in observer.rows:
            actual = np.asarray(row['actions'][v['tick']], dtype='<f8').tobytes()
            if actual != np.asarray(v['actual_student_u'], dtype='<f8').tobytes():
                raise ValueError('Teacher query changed or failed to capture the actual student command')
        row['tt387'] = dict(protocol_sha256=_hash(PLAN), stock_query_cpu_s=observer.cpu_s,
                            candidates=int(actor.diag.get('native_candidates', 0)),
                            counts=dict(observer.count), corrections=observer.rows)
        print('TT387 on-policy', args[7]['id'], row['score']['learner'],
              observer.count['labelled_control_packets'], row['tt387']['candidates'],
              round(observer.cpu_s, 3), flush=True)
        return row

    with transfer.assignment('practice'), patch.object(MP, 'play', play):
        benchmark.play(law.SOURCE, PRACTICE, 'mixed')
    result = law.h.finished(PRACTICE, len(doc['practice']))
    if [c['id'] for c in result['cards']] != doc['practice']:
        raise ValueError('Practice did not complete the originally reserved independent deck')
    return result


def aggregate(base):
    doc = seal(base)
    z = law.h.finished(PRACTICE, len(doc['practice']))
    if [c['id'] for c in z['cards']] != doc['practice']:
        raise ValueError('Wrong distinct on-policy practice recordings')
    original = datasets(base)
    real = {k: [] for k in KEYS}; timing = []; counts = Counter()
    for c, r in zip(z['cards'], z['rows'], strict=True):
        d = r['tt387']
        if d['protocol_sha256'] != _hash(PLAN):
            raise ValueError('Label provenance did not match the fixed teacher and policy')
        timing.append(dict(id=c['id'], own=r['score']['learner'], far=r['score']['opponent'],
                           stock_query_cpu_s=d['stock_query_cpu_s'], practice_cpu_s=r['runtime_cpu_s'],
                           practice_cpu_excluding_stock_queries_s=r['runtime_cpu_s'] - d['stock_query_cpu_s'],
                           candidates=d['candidates'], counts=d['counts']))
        counts.update(d['counts'])
        for row in d['corrections']:
            real['features'].append(row['feature'])
            real['labels'].append(row['label'])
            real['phase'].append(row['phase'])
            real['groups'].append(c['id'])
    if not real['groups']:
        raise ValueError('No physically encountered public states were labelled')
    combined = {}
    for k in KEYS:
        points = np.asarray(real[k], dtype=original[k].dtype)
        if not np.all(np.isfinite(points)) or points.shape[1:] != original[k].shape[1:]:
            raise ValueError(f'Unexpected TT386 {k} feature or label format')
        combined[k] = np.concatenate((original[k], points))
    if AGGREGATE.exists():
        saved = datasets(AGGREGATE)
        if any(not np.array_equal(saved[k], combined[k]) for k in KEYS):
            raise ValueError('Existing aggregate altered the actual episodes or initial data')
    else:
        with np.load(base, allow_pickle=False) as d:
            np.savez_compressed(AGGREGATE, home=d['home'], **combined)
    receipt = dict(protocol_sha256=_hash(PLAN), training_tape_sha256=_hash(PRACTICE),
                   original_policy_sha256=_hash(base), policy_sha256=_hash(AGGREGATE),
                   old_rows=len(original['groups']), new_rows=len(real['groups']),
                   old_unique_releases=len(set(original['groups'].tolist())),
                   new_unique_releases=len(set(real['groups'])), counts=counts, per_point=timing,
                   stock_query_cpu_s=sum(r['stock_query_cpu_s'] for r in timing),
                   stock_candidates=sum(r['candidates'] for r in timing),
                   practice_cpu_s=sum(r['practice_cpu_s'] for r in timing))
    _write(ROOT / 'dataset.json', receipt)
    print('TT387 aggregate', receipt['old_rows'], receipt['new_rows'],
          receipt['stock_candidates'], round(receipt['stock_query_cpu_s'], 3), flush=True)
    return receipt


def held(base):
    receipt = aggregate(base)
    if _hash(AGGREGATE) != receipt['policy_sha256']:
        raise ValueError('The fitted policy is not the genuinely acquired practice archive')
    predictor = direct.Direct(AGGREGATE)
    if HELD.exists() and any(r['tt386']['policy_sha256'] != predictor.policy_hash for r in _read(HELD)['rows']):
        raise ValueError('Cannot resume another direct learner')
    with (patch.object(MP, 'DeepField', lambda *a, **kw: None), patch.object(G, 'ContinuePlayer', direct.Checkpoint),
          patch.object(MP, 'play', direct.play(predictor))):
        return benchmark.play(law.SOURCE, HELD, 'mixed')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('seal', 'practice', 'aggregate', 'held'))
    cli.add_argument('--base', type=Path, default=direct.POLICY)
    args = cli.parse_args()
    {'seal': seal, 'practice': practice, 'aggregate': aggregate, 'held': held}[args.stage](args.base)
