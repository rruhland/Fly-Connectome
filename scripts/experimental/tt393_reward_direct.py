"""Learn from actual legal returns by routing between two one-step joint policies."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_opponent as law, tt381_play as bench
from . import tt386_direct_rehearsal as pupil, tt388_direct_transfer as transfer
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt393_reward_direct')
PLAN = ROOT / 'protocol.json'
G, MP = law.G, law.G.MP
ROLES = ('practice-live', 'practice-blank', 'held-learned', 'held-blank')
POLICIES = ('raw', 'pupil')
SEED = 393021226
GATE_Y = .26
GATE_VY = -.9
RANDOM_FLOOR = .15
BASE_MASS = .35
SCALE = np.array([.34, .55, .25, 1.15, 1.75, 2.1])


def tape(role):
    return ROOT / f'{role}.json.gz'


def seal():
    pupil.checked()
    source = transfer.assign()['decks']
    paths = [Path(__file__), Path(pupil.__file__), pupil.PLAN, pupil.POLICY,
             transfer.PLAN, law.PLAN, law.SOURCE, G.weights(law.SOURCE), Path(MP.__file__), MP.BANK,
             G.COURSE.OPTIC, Path(bench.__file__)]
    priors = dict(beta_success=1., beta_failure=1., ball_scale=SCALE.tolist(),
                  tracking_lag_scale_rad=.23, tracking_lag_weight=.5,
                  minimum_global_weight=BASE_MASS, probability_slope=1.80,
                  exploration_floor_each_action=RANDOM_FLOOR, random_seed=SEED,
                  optical_gate_y_m=GATE_Y, optical_gate_vy_mps=GATE_VY)
    d = dict(schema='tt393-blank-payoff-learner-with-two-unchanged-direct-readouts',
             pins={str(p): _hash(p) for p in paths},
             assignments={k: [c['id'] for c in v['assessment']] for k, v in source.items()},
             members=list(POLICIES), priors=priors,
             selection='Start empty. Observe the first causal nearward optical fit with y < .26 and vy < -.9. '
                       'Choose exactly one of the original raw one-step field and TT386 one-step local readout. '
                       'Keep that branch for the entire attempted receive and recovery. Before the initial cue '
                       'use the original raw field. Posterior means start at Beta(1,1), weight genuine earlier '
                       'selected receiving outcomes by a Gaussian with .35 global minimum support. No prior '
                       'paid examples, manually marked lanes, planned action sequence or native near-side trials. '
                       'The two candidate rates share the actual issued reference and encoder history.',
             credit='A public far legal return marks an actual delivered opportunity. A following official own '
                    'legal return gives the chosen action +1. A natural point end without that own award gives '
                    '0 only if the far legal offer really occurred and a public control choice exists. '
                    'Never credit the launch as an own return; never penalize absent far deliveries, timeouts, '
                    'lets, safety caps or no-choice offers. Public referee messages reveal only kind and side. '
                    'Store at most one supervised value per resolved acted receive, no teacher logits or kinematics labels.',
             comparison='Eight complete actual mixed TT388 practice games with genuine live writes from blank versus '
                        'the identical blank actor with writes off. Then compare the actual frozen live endpoint '
                        'against a blank frozen actor on all eight complete reserved held mixed games, with no updates. '
                        'Share seed by chronological game index, then by observed inbound choice order, not outcome or '
                        'release ID. Interpret separate exact physical receipt grading and full-game trajectory effects. '
                        'The held launches were previously used to examine the two members independently; this is '
                        'a paired transfer result on releases unseen by the value learner, not a pristine policy-design holdout.',
             advance='Require a positive held total excluding its largest paired effect, nondecreasing median and count '
                     'at five, at least one exact newly paid-and-powered receipt, and no exact paid-and-powered regression.')
    if any(set(d['assignments'][a]) & set(d['assignments'][b]) for a,b in [('practice','held')]):
        raise ValueError('Carry crossed the experiment split')
    ROOT.mkdir(exist_ok=True, parents=True)
    if PLAN.exists() and _read(PLAN) != d:
        raise ValueError('Cannot change the sealed action choice, rewards or starts')
    if not PLAN.exists():
        _write(PLAN, d)
    return d


def context(x, q, ref):
    return np.r_[np.asarray(x) / SCALE, .5 * (np.asarray(ref[:5]) - q[:5]) / .23]


class Values:
    """An episodic contextual bandit with no knowledge of the counterfactual outcome."""

    def __init__(self, records=(), *, learn=False):
        self.records = list(records)
        self.learn = learn

    def probability(self, query):
        mass = np.full(2, 2.)
        weighted_reward = np.ones(2)
        for r in self.records:
            dz = query - r['context']
            weight = BASE_MASS + (1. - BASE_MASS) * np.exp(-.5 * (dz @ dz))
            i = r['action']
            mass[i] += weight
            weighted_reward[i] += weight * r['reward']
        q = weighted_reward / mass
        p = np.clip(.5 + 1.80 * (q[1] - q[0]), RANDOM_FLOOR, 1 - RANDOM_FLOOR)
        return q, float(p)

    def update(self, choice, reward):
        if self.learn:
            self.records.append(dict(context=choice['context'], action=choice['action'], reward=int(reward)))


class Router:
    """Two current-state readouts. The selected one and only one actuates the stock arm."""

    def __init__(self, raw, ready, direct, values, serial):
        self.raw, self.home, self.pupil, self.values = raw, ready, direct, values
        self.serial = serial
        self.policy_hash = digest_json([str(PLAN), _hash(PLAN), values.learn, values.records])
        self.begin()

    def begin(self):
        self.pupil.begin()
        self.rng = np.random.default_rng([SEED, self.serial])
        self.dist = self.pupil.dist
        self.calls = Counter()
        self.clock = 0
        self.active = None
        self.chosen = 0
        self.sensed_inbound = False
        self.far_owed = False
        self.decisions = []
        self.censored = []
        self.counts = Counter()
        self.hook_cpu_s = 0.

    def command(self, x, q, ref, stride, lower, upper):
        if self.active is None and x is not None and x[4] < GATE_VY and x[1] < GATE_Y:
            query = context(x, q, ref)
            means, p = self.values.probability(query)
            raw_draw = float(self.rng.random())
            self.chosen = int(raw_draw < p)
            self.active = dict(tick=self.clock, context=query.tolist(), action=self.chosen,
                               predicted_success=means.tolist(), p_pupil=p, draw=raw_draw, outcome=None)
            self.decisions.append(self.active)
        if x is not None and x[4] < -.9 and x[1] < -.90:
            self.sensed_inbound = True
        desired = self.home
        if x is not None and (x[4] < -.9 or (self.sensed_inbound and x[1] < .50)):
            target, confidence = self.raw.get(x, q)
            if target is not None:
                desired = self.home + confidence * (target - self.home)
        raw = np.clip((np.clip(desired, lower, upper) - ref) / stride, -.8, .8)
        learned, key, sig = self.pupil.command(x, q, ref, stride, lower, upper)
        u = learned if self.chosen else raw
        self.pupil.last = u.copy()  # Historical features always use the real rate, never its shadow.
        self.counts['shadow_distinct_controls'] += int(np.any(learned != raw))
        self.calls[POLICIES[self.chosen]] += 1
        self.clock += 1
        return u, key, sig

    def settle(self, reward):
        if not self.far_owed:
            return
        if self.active is not None:
            self.active.update(outcome=int(reward), end_of_credit_tick=self.clock - 1)
            self.values.update(self.active, reward)
            self.counts[f'{POLICIES[self.chosen]}_{"paid" if reward else "missed"}'] += 1
        else:
            self.counts['actual_offers_without_action_choice'] += 1
        self.active = None
        self.far_owed = False

    def feedback(self, messages):
        """Accept only publicly available referee words and sides."""
        start = process_time()
        for kind, side in messages:
            if kind == 'legal_return' and side == -1:
                if self.far_owed:
                    raise ValueError('Two unresolved powered legal returns')
                self.far_owed = True
                self.counts['real_far_offers'] += 1
            elif kind == 'legal_return' and side == 1:
                self.settle(1)
            elif kind == 'point':
                self.settle(0)
            elif kind in ('timeout', 'let'):
                self.counts['publicly_censored'] += self.far_owed
                self.far_owed = False
        self.hook_cpu_s += process_time() - start

    def finish(self):
        if self.active is not None and self.active['outcome'] is None:
            self.censored.append(dict(tick=self.active['tick'], actual_far_offer=self.far_owed, action=self.chosen))


def validate_course(role, d, ids, entrance):
    if [c['id'] for c in d['cards']] != ids:
        raise ValueError('Physical dataset was not the sealed full release set')
    learn = role == 'practice-live'
    current = entrance
    for r in d['rows']:
        check = r['tt393']
        if check['protocol'] != _hash(PLAN) or check['role'] != role or check['value_before'] != current:
            raise ValueError('Different role or broken chronological public value history')
        if any((r['planner'], r['searches'], r['tt386']['candidate_rollouts'], r['tt386']['runtime_training_only_observer'])):
            raise ValueError('A near-side planning teacher or future action generator entered the actor')
        decisions = [dict(context=v['context'], action=v['action'], reward=v['outcome'])
                     for v in check['decisions'] if v['outcome'] is not None]
        if check['value_after'] != current + (decisions if learn else []):
            raise ValueError('Unexpected writes, missed writes, or counterfactual feedback')
        if check['counts'].get('real_far_offers',0) != r['score']['opponent']:
            raise ValueError('Actor reward accounting differs from the actual far score')
        paid = sum(v['reward'] for v in decisions)
        if not 0 <= r['score']['learner'] - paid <= check['counts'].get('actual_offers_without_action_choice',0):
            raise ValueError('Had an unaccounted genuine legal near return or credited the initial feed')
        current = check['value_after']
    return current


def run(role):
    d = seal()
    stage = role.split('-')[0]
    ids = d['assignments'][stage]
    start = []
    if role == 'held-learned':
        donor = law.h.finished(tape('practice-live'), len(d['assignments']['practice']))
        start = validate_course('practice-live', donor, d['assignments']['practice'], [])
        if not start:
            raise ValueError('The actual online course has not produced any learned value')
    out = tape(role)
    cursor = _read(out) if out.exists() else None
    pending = start if cursor is None else validate_course(role, cursor, ids, start)
    serial = 0 if cursor is None else len(cursor['rows'])
    actor = pupil.Direct()
    values = Values(pending, learn=role == 'practice-live')

    def play(*args, **kwargs):
        nonlocal serial
        a = args[0]
        prior = list(values.records)
        router = Router(args[9], args[6], actor, values, serial)
        exchange = a.exchange

        def physical(u, far):
            result = exchange(u, far)
            router.feedback([(v['kind'], v.get('side')) for v in result[-1]['events']
                             if v['kind'] in ('legal_return', 'point', 'timeout', 'let')])
            return result

        with patch.object(a, 'exchange', physical):
            r = pupil.play(router)(*args, **kwargs)
        router.finish()
        r['tt393'] = dict(protocol=_hash(PLAN), role=role, ordinal=serial, value_before=prior,
                          value_after=list(values.records), decisions=router.decisions,
                          censored=router.censored, counts=dict(router.counts), score_hook_cpu_s=router.hook_cpu_s)
        print('TT393', role, args[7]['id'], r['score']['learner'], r['score']['opponent'],
              'choice histories', [(x['action'],x['outcome']) for x in router.decisions],
              'value rows', len(values.records), flush=True)
        serial += 1
        return r

    with (transfer.assignment(stage), patch.object(G, 'ContinuePlayer', pupil.Checkpoint),
          patch.object(MP, 'play', play)):
        bench.play(law.SOURCE, out, 'mixed')
    actual = law.h.finished(out, len(ids))
    validate_course(role, actual, ids, start)
    return actual


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('role', choices=('seal', *ROLES))
    phase = cli.parse_args().role
    (seal if phase == 'seal' else lambda: run(phase))()
