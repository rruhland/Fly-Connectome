"""Reward-screen per-joint, encoder-conditioned outbound stopping states."""
from argparse import ArgumentParser
from collections import deque
from copy import deepcopy
from pathlib import Path
from time import monotonic, process_time
from unittest.mock import patch
import os

import mujoco
import numpy as np

from . import tt38_joint_mpc as MP
from . import tt42_learning_course as COURSE
from . import tt46_continuous_season as SEASON
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_endurance import audit
from .tt29_safe_drive import PoseClearance
from .tt37_opponent import draw
from .tt39_opportunity_map import projected_height
from .tt40_long_low import same_trace
from .tt44_paired_credit import State, copyable
from .tt54_training_speedups import enabled

ROOT = Path('artifacts/tt201_outbound_stop')
PLAN, OUT = ROOT/'protocol.json', ROOT/'practice.json.gz'
SOURCE = Path('artifacts/tt75/forward-only/fresh-stock.json.gz')
CASES = ((2, 1, 'low miss'), (25, 2, 'low miss'),
         (1, 1, 'routine paid'), (3, 1, 'routine paid'))
TAU, SPAN, COEFFICIENT = .10, .35, .8


class Stopping:
    """Only ordinary visual fits, own joint encoders and issued refs enter."""
    def __init__(self, home):
        self.home = np.asarray(home)[:5].copy()
        self.qs = deque(maxlen=3)
        self.weights = np.zeros(5)
        self.last_tick = None
        self.stamp = None
        self.agree = 0
        self.inbound = False
        self.count = 0
        self.goal = None
        self.opened = None
        self.passes = []
        self.active_note = None

    def observe(self, tick, eye, x, q, reference):
        if tick == self.last_tick:
            return False
        self.last_tick = tick
        self.qs.append(np.asarray(q[:5]).copy())
        if x is not None and x[4] < -.9:
            self.inbound = True
            self.agree = 0
            if self.opened is not None:
                self.active_note['handoff'] = dict(tick=tick, q=q.tolist(), reference=reference.tolist(),
                    displacement_from_home=(q[:5]-self.home).tolist(), reason='observed inward')
                self.opened = None
                self.goal = None
        f = eye.latest
        if f is None or f.time == self.stamp:
            return False
        close = self.stamp is not None and 0 < f.time-self.stamp < .055
        self.stamp = f.time
        now = tick*MP.DT
        positive = False
        if -.001 <= now-f.time < .085 and f.rms < 2.10 and f.depth_sigma < .141:
            p, v = f.advance(now)
            positive = bool(v[1] > 1.15 and -1.35 < p[1] < 1.20)
        self.agree = (self.agree+1 if close else 1) if positive else 0
        if not (self.inbound and positive and self.agree >= 2):
            return False
        self.inbound = False
        self.count += 1
        self.opened = tick
        qdot = (self.qs[-1]-self.qs[0])/(MP.DT*max(1, len(self.qs)-1))
        displacement = np.clip(q[:5]+TAU*qdot-self.home, -SPAN, SPAN)
        self.active_note = dict(tick=tick, cue=self.count, q=q.tolist(), reference=reference.tolist(),
            qdot=qdot.tolist(), stopping_displacement=displacement.tolist(), moves=0, guard_rejected=False)
        self.passes.append(self.active_note)
        self.goal = displacement
        return True

    def desired(self, tick, usual, q, reference, limits, guard):
        if self.opened is None or not np.any(self.weights):
            return usual
        if tick-self.opened >= 90:
            self.active_note['handoff'] = dict(tick=tick, q=q.tolist(), reference=reference.tolist(), reason='90-clock timeout')
            self.opened = None
            self.goal = None
            return usual
        stride, lo, hi = limits
        target = np.clip(self.home+self.weights*self.goal, lo[:5], hi[:5])
        if 'target' not in self.active_note:
            self.active_note['target'] = target.tolist()
            self.active_note['weights'] = self.weights.tolist()
            if any(guard.violations(q[:5]+s*(target-q[:5])) for s in (0., .25, .5, .75, 1.)):
                self.active_note['guard_rejected'] = True
        if self.active_note['guard_rejected']:
            return usual
        answer = usual.copy()
        answer[:5] = target
        self.active_note['moves'] += 1
        return answer


class Receiver(SEASON.Player):
    def begin(self):
        super().begin()
        self.stopping = Stopping(self.ready)
        self.issued = []

    def step(self, tick, eye, x, q, reference, base):
        self.stopping.observe(tick, eye, x, q, reference)
        usual = super().step(tick, eye, x, q, reference, base)
        want = self.stopping.desired(tick, usual, q, reference, self.limits, self.stop_guard)
        if not np.array_equal(want, usual):
            stride, lo, hi = self.limits
            rate = lambda v: np.clip((np.clip(v, lo, hi)-reference)/stride, -.8, .8)
            self.issued.append(dict(tick=tick, actual=rate(want).tolist(), ordinary_same_state=rate(usual).tolist(),
                q=q.tolist(), reference=reference.tolist()))
        return want


def attrs(o, skip=()):
    return {k:deepcopy(v) for k,v in vars(o).items() if k not in skip and
            (copyable(v) or isinstance(v, (deque, Stopping)))}


class Fork:
    def __init__(self, a, actor, eye, tick, x, ref, seen, commands, photos):
        self.plant = State(a)
        self.eye = deepcopy(eye)
        self.tick, self.x, self.ref, self.seen = tick, x.copy(), ref.copy(), seen
        self.commands, self.photos = deepcopy(commands), photos
        self.actor = attrs(actor)
        self.engine = attrs(actor.engine, ('tracker',))
        self.twin = State(actor.engine.twin)
        self.body = mujoco.MjData(actor.engine.body_model)
        mujoco.mj_copyData(self.body, actor.engine.body_model, actor.engine.body_state)
        self.force = actor.engine.body_model.actuator_forcerange.copy()

    def restore(self, a, actor, weights):
        self.plant.restore(a)
        self.twin.restore(actor.engine.twin)
        actor.__dict__.update(deepcopy(self.actor))
        actor.engine.__dict__.update(deepcopy(self.engine))
        mujoco.mj_copyData(actor.engine.body_state, actor.engine.body_model, self.body)
        actor.engine.body_model.actuator_forcerange[:] = self.force
        eye = deepcopy(self.eye)
        actor.engine.tracker = eye.eye
        actor.stopping.weights = np.asarray(weights).copy()
        return eye, self.x.copy(), self.ref.copy(), self.seen


def resources(a, home, held):
    cam, rig, *limits = MP.resources(a)
    with np.load(MP.BANK) as b:
        raw = MP.DeepField(b, 'local')
    coverage = SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK))
    with patch.object(MP, 'Fragments', lambda b,e: COURSE.Carried(b,e,practice=[COURSE.PRACTICE],held=held)):
        actor = Receiver(MP.BANK, raw, variant='elastic', budget=28, coverage=coverage)
    actor.ready, actor.limits = np.asarray(home), limits
    COURSE.resume(actor, SEASON.CARRY.with_suffix('').with_suffix('.npz'), _read(SEASON.CARRY))
    return actor, raw, cam, rig


def command(a, actor, raw, eye, tick, x, ref, seen):
    q = a.joints
    if x is not None and x[4] < -.9 and x[1] < -.90:
        seen = True
    goal = actor.ready
    if x is not None and (x[4] < -.9 or (seen and x[1] < .50)):
        proposal, confidence = raw.get(x, q)
        if proposal is not None:
            goal = actor.ready+confidence*(proposal-actor.ready)
    desired = actor.step(tick, eye.eye, x, q, ref, goal)
    stride, lo, hi = actor.limits
    u = np.clip((np.clip(desired, lo, hi)-ref)/stride, -.8, .8)
    sent = np.clip(ref+stride*u, lo, hi)
    _, _, done, capped, _ = a.exchange(u, MP.FAR_COMMAND)
    return u.tolist(), sent, seen, done or capped


def prefix(a, actor, raw, cam, rig, card, row, leg):
    a.launch(row['shot'], card=card)
    a.partner.reset(seed=card['seed'])
    eye = MP.Vision(rig, a.control_dt, raw=True)
    eye.eye = MP.LearnedOptics(eye.eye, COURSE.OPTIC)
    actor.begin()
    ref, seen, commands, photos = actor.ready.copy(), False, [], 0
    for tick in range(800):
        frames = cam.capture() if tick%2 == 0 else None
        photos += int(frames is not None)
        x = MP.observed(eye, tick, frames, a.joints)
        opened = actor.stopping.observe(tick, eye.eye, x, a.joints, ref)
        if opened and actor.stopping.count == leg:
            expected = [e for e in row['events'] if e['time'] <= a.data.time+1.e-8]
            if commands != row['actions'][:tick] or digest_json(expected) != digest_json(a.events):
                raise ValueError('Literal ordinary control/physical prefix parity failed')
            if row['placements']['delivered'][leg-1]['near_contact']['time'] >= a.data.time:
                raise ValueError('Outbound cue preceded the completed own strike')
            return Fork(a, actor, eye, tick, x, ref, seen, commands, photos)
        u, ref, seen, terminal = command(a, actor, raw, eye, tick, x, ref, seen)
        commands.append(u)
        if terminal:
            break
    return None


def suffix(a, actor, raw, cam, entry, card, leg, weights):
    eye, x, ref, seen = entry.restore(a, actor, weights)
    commands, photos, telemetry = entry.commands.copy(), 0, []
    axes, dofs = a._arm_ids[1][0], a._near_dofs
    watch = a._event
    def event(kind, **fields):
        out = watch(kind, **fields)
        if kind == 'contact':
            telemetry.append(dict(event=deepcopy(a.events[-1]), q=a.data.qpos[axes].copy().tolist(),
                dq=a.data.qvel[dofs].copy().tolist()))
        return out
    with patch.object(a, '_event', event):
        for tick in range(entry.tick, entry.tick+220):
            if tick != entry.tick:
                frames = cam.capture() if tick%2 == 0 else None
                photos += int(frames is not None)
                x = MP.observed(eye, tick, frames, a.joints)
            u, ref, seen, terminal = command(a, actor, raw, eye, tick, x, ref, seen)
            commands.append(u)
            if terminal or a.rival_returns >= leg+2:
                break
    placements = a.point_placements()
    o = placements['delivered']
    target = o[leg] if len(o) > leg else None
    paid = bool(target and target['near_landed'])
    answered = bool(paid and len(o)>leg+1 and o[leg+1]['near_bounce'])
    if any(z['target'] != list(draw(card,j,'random',None)[0]) or z['draw'] != 'random'
           for j,z in enumerate(placements['requested'])):
        raise ValueError('Changed natural continuously random opponent')
    return dict(paid=paid, answered=answered, touch=bool(target and target['near_contact']),
        censored=not (terminal or a.rival_returns>=leg+2), actions=commands, events=deepcopy(a.events),
        score=audit(a.events,opening_side=1), placements=placements, stopping=deepcopy(actor.stopping.passes),
        changed=deepcopy(actor.issued), contact_body=telemetry, photos=photos,
        tail_controls=len(commands)-entry.tick, memory=actor.priors.digest())


def seal():
    if PLAN.exists():
        raise FileExistsError('Already sealed; no retrospective change')
    source = _read(SOURCE)
    cases = []
    for index, leg, role in CASES:
        card, row = source['cards'][index], source['rows'][index]
        offer = row['placements']['delivered'][leg]
        h = projected_height(offer['receive_line'])
        if (leg<1 or not row['placements']['delivered'][leg-1]['near_landed'] or
            ('low' in role and not (.95<h<1.00 and not offer['near_landed'])) or
            ('routine' in role and not (h>1.045 and offer['near_landed']))):
            raise ValueError('Wrong prespecified real next-ball stratum')
        cases.append(dict(index=index, leg=leg, id=card['id'], role=role, height=h))
    candidates = [dict(name='zero', weights=[0.]*5)]
    for joint in range(5):
        for sign, name in ((1.,'p'),(-1.,'m')):
            w = np.zeros(5); w[joint] = sign*COEFFICIENT
            candidates.append(dict(name=f'{name}{joint}', weights=w.tolist()))
    reserve = []
    rng = np.random.default_rng(201738105)
    for index in (4,5,7,8):
        card = dict(source['cards'][index], reply_seed=int(rng.integers(1,2**30)))
        reserve.append(dict(index=index, leg=1, card=card))
    files = [SOURCE, SEASON.CARRY, SEASON.CARRY.with_suffix('').with_suffix('.npz'), MP.BANK,
        COURSE.PRACTICE, COURSE.OPTIC, SEASON.fresh.RISK, Path(__file__)]
    plan = dict(schema='tt201-encoder-stopping-retention-1', sources={str(p):_hash(p) for p in files},
        ready=source['ready'], practice=cases, candidates=candidates, reserve=reserve, nice=5,
        tau=TAU, span=SPAN, coefficient=COEFFICIENT,
        rule='Distinct from prior fixed/encoder-selected hubs: each cue yields its own bounded q+.10*qdot stopping state, and signed per-joint retention weights are causally probed with actual reward. Two fresh supported outgoing fits after observed inbound, vy>1.15 and−1.35<y<1.20, start; first observed inbound or90control ticks releases. Ordinary MPC advances everytick, ordinary±.8/joint bounds remain, five straight-route CAD checks may abstain. No event/ball truth/seed/target/known scoring endpoint enters actor. Complete paid prior outgoing tape stays identical through cue and each actual next far contact/bounce/receive-line must match across fork. Four development contexts deliberately include two old low misses and two protected ordinary payments; no held claim. All11arms per context use exact solver/opponent/observer/actor snapshots and frozen starting CARRY. Prefixonce and all suffix controls/cameras/CPU charged. Zero literal command+event parity mandatory. Only actual legal own return+0.4 actual next opponent answer scores. For each joint, choose a signed coefficient only with positive mean paired utility vszero and no routine utility loss; otherwise0. Any composed policy must rescue an actual low miss and protect both routinecases on fresh physical repeats before opening the fixed four independently redrawn reserve contexts. If no low paid+answered rescue among individual probes, stop before fitting or reserve; no gain/radius/duration sweep. No whole games without actual reserve improvement and no paidloss. One nice5 native worker; maximum12000actualcontrols/500CPU/1800wall, check between completed suffixes; incomplete is notqualified.')
    ROOT.mkdir(exist_ok=True,parents=True)
    _write(PLAN, plan)
    print('sealed',_hash(PLAN), cases, flush=True)


def matched(row, zero, old, leg):
    keys = ('far_contact','near_bounce','receive_line','target')
    a, b = [r['placements']['delivered'][leg] for r in (zero,row)]
    if any(not same_trace(a[k],b[k]) for k in keys):
        raise ValueError('Recovery changed the supposedly identical next arrival')
    row['same_next_arrival_exact'] = {k:digest_json(a[k])==digest_json(b[k]) for k in keys}
    row['first_changed_tick'] = next((i for i,(x,y) in enumerate(zip(zero['actions'],row['actions'])) if x!=y),None)
    if not np.any(row.get('weights',[])):
        n = len(row['actions'])
        expected = [e for e in old['events'] if e['time'] <= n*MP.DT+1.e-8]
        if row['actions'] != old['actions'][:n] or digest_json(row['events']) != digest_json(expected):
            raise ValueError('Zero stopping action is not exact ordinary stock')


def run():
    plan = _read(PLAN)
    if OUT.exists():
        raise FileExistsError('Do not repeat/select a completed acquisition')
    if os.getpriority(os.PRIO_PROCESS,0) != plan['nice']:
        raise ValueError('Use exactly one nice5 worker')
    if any(_hash(Path(p)) != h for p,h in plan['sources'].items()):
        raise ValueError('Sealed sources changed')
    src = _read(SOURCE)
    result = dict(protocol=_hash(PLAN), rows=[], complete=False, actual_controls=0, photos=0)
    cpu, wall = process_time(), monotonic()
    def save():
        result.update(cpu_s=process_time()-cpu, wall_s=monotonic()-wall)
        _write(OUT,result)
    with enabled(), MP.centered(plan['ready']):
        side = MP.arena(detail='cad', width=64, height=48)
        try:
            guard = PoseClearance(side)
            for case in plan['practice']:
                a = MP.arena()
                actor, raw, cam, rig = resources(a, plan['ready'], {r['id'] for r in plan['practice']})
                actor.stop_guard = guard
                try:
                    old, card = src['rows'][case['index']], src['cards'][case['index']]
                    entry = prefix(a, actor, raw, cam, rig, card, old, case['leg'])
                    if entry is None:
                        raise ValueError('No actual public outgoing cue on assigned practice context')
                    result['actual_controls'] += entry.tick
                    result['photos'] += entry.photos
                    rec = dict(case=case, fork=entry.tick, prefix_exact=True, prefix_controls=entry.tick,
                        prefix_photos=entry.photos, arms={})
                    result['rows'].append(rec)
                    for candidate in plan['candidates']:
                        if result['actual_controls']>=12000 or process_time()-cpu>=500 or monotonic()-wall>=1800:
                            result['stop']='predeclared resource bound';save();return
                        r = suffix(a,actor,raw,cam,entry,card,case['leg'],candidate['weights'])
                        r['weights'] = candidate['weights']
                        result['actual_controls'] += r['tail_controls']
                        result['photos'] += r['photos']
                        zero = r if candidate['name']=='zero' else rec['arms']['zero']
                        matched(r,zero,old,case['leg'])
                        if r['memory'] != _read(SEASON.CARRY)['rows'][-1]['memory']['after']:
                            raise ValueError('Frozen ordinary motor memory changed')
                        rec['arms'][candidate['name']] = r
                        save()
                        print('TT201',case['id'],case['leg'],candidate['name'],r['paid'],r['answered'],
                            r['first_changed_tick'],len(r['changed']),r['stopping'][-1],flush=True)
                finally:
                    actor.close()
                    if cam.renderer._gl_context:
                        cam.renderer._gl_context.make_current()
                    cam.close();a.close()
        finally:
            side.close()
    gains = [dict(id=r['case']['id'],arm=k) for r in result['rows'] if 'low' in r['case']['role']
        for k,v in r['arms'].items() if k!='zero' and not r['arms']['zero']['paid'] and v['paid'] and v['answered']]
    result.update(complete=True,individual_low_paid_answered_gains=gains,
        next_stage='compose reward-earned weights then validate, only after review' if gains else 'stop: no individual actual low paid+answered gain; no fit/reserve/games')
    save()
    print('TT201 completed',gains,result['actual_controls'],result['cpu_s'],result['wall_s'],flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('seal','run'))
    globals()[p.parse_args().mode]()
