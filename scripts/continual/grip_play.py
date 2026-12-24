"""CL895. Recover a practiced action from what happened on the previous stroke."""
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys

import numpy as np

from . import grip_sessions as trial, flight_lessons_score as audit, tool_frame, lesson_capture
from .grip_sessions import job, engine, blade_rotation, paired_rosters

live = job.cuts.live
game = live.game.game
ROOT = Path('artifacts/cl895_grip_play')


def read(arm, shift, history):
    if not history:
        return None
    measurement = tool_frame.estimate(arm, shift, history)
    return None if measurement is None else measurement['angles'][0]


def practice(arm, shift, files):
    data = audit.load(trial.ROOT/'results.json', files)
    effects = 1.-np.array(data['binary']['effects'])[:, :, 0]
    means, cards = [], set()
    for i in range(len(effects)):
        old = audit.load(lesson_capture.ROOT/f'live-{i}.json.gz', files)
        readings = []
        for r in old['rows']:
            cards.add(r['id'])
            v = read(arm, shift, r['obs'][r['req']['tick']:])
            if v is not None:
                readings.append(v)
        assert readings
        means.append(float(np.median(readings)))
    return dict(centers=means, choices=effects.argmax(1).tolist(),
                pooled=int(effects.mean(0).argmax())), cards


class Player(live.Player):
    def cue(self, h, sign):
        super().cue(h, sign)
        self.initial = h['ref'].copy()
        self.entry['action'] = self.action

    def command(self, x, q, ref):
        j = len(self.track)
        command = super().command(x, q, ref)
        if self.action and j == live.revise.K:
            self.commands = trial.commands(self.commands, self.initial, self.bank.limits, self.clock)[self.action]
            return self.commands[j]
        return command


class Agent(live.Rally):
    def __init__(self, train, arm, shift, table, adaptive):
        self.player = Player('online', train)
        # CL486 disables the unused CL405 correction memory in live.context.
        self.player.memory.read = lambda key: np.zeros((46, 5))
        self.arm, self.shift, self.table, self.adaptive = arm, shift, table, adaptive
        self.history = []
        self.player.action = table['pooled']

    def finish(self):
        if self.history:
            reading = read(self.arm, self.shift, self.history)
            self.player.entry['observed'] = reading
            if reading is not None and self.adaptive:
                k = int(np.argmin(np.abs(np.subtract(self.table['centers'], reading))))
                self.player.action = self.table['choices'][k]
            self.history = []

    def step(self, receipt, x, q, ref):
        if receipt:
            self.finish()
        n = len(self.requests)
        command = super().step(receipt, x, q, ref)
        if self.history or n < len(self.requests):
            self.history.append((receipt, x, q[:5].copy()))
        return command


def block(slot, index, deck, agent, files):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from scripts.experimental import tt462_streak_match as feed, tt19_so101 as robot
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0, {core})
    start = process_time()
    plan = env.S.C.NEAR.source.PLAN
    ready = job.worker._read(plan)['ready']
    stand = game.cap.opening.live.base.stand
    sign = 1 if slot < 2 else -1
    angle = (0., sign*.20, -sign*.20, 0.)[index]
    files.add(plan)
    files.update(Path(m.__file__) for m in (robot, stand, w, w.W, w.N, far, env, roi,
                 roi.ROI, env.S.C, env.S.V, feed, feed.measured()[0]))
    games = []
    with stand.arena_context(), patch.object(robot, '_BLADE_TWIST', robot._BLADE_TWIST+angle):
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        blade_rotation.check_model(a.model, angle)
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for i in range(6*index, 6*(index+1)):
                points, count = [], 0
                agent.begin((-1, 1)[i%2])
                while True:
                    card, shot = feed.serve(deck, i, len(points))
                    p = game.point(a, res, env, roi, agent, shot, card, ready, count, len(points), w.W)
                    agent.finish()
                    points.append(p)
                    count = p['closing_count']
                    if p['reason'] == 'arm_fault':
                        break
                games.append(dict(points=points, returns=count, requests=agent.requests))
                print(slot, i, count, [r['revision']['action'] for r in agent.requests], flush=True)
    player = agent.player
    state = dict(gain=vars(player.gain), n=player.memory.n, action=player.action)
    job.worker._write(ROOT/f'play-{slot}-{index}.json.gz', dict(games=games, angle=angle, state=state,
        table=agent.table, feeds_sha256=audit.digest(feed.motor.G.FEEDS), cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):audit.digest(p) for p in files}))


def run(slot):
    from scripts.experimental import tt1065_rotary_transfer as body
    panel = paired_rosters.PANELS[slot//2][0]
    files = {ROOT/'PROTOCOL.md', Path(__file__), game.motor.BANK, body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (trial, trial.velocity_space, audit, blade_rotation, live,
        live.prior, live.base, live.base.fit, live.base.motor, live.revise, live.game.source, game,
        game.motor, game.credit_cue, game.motor.cam, lesson_capture, tool_frame, tool_frame.sensor,
        tool_frame.sensor.optical, tool_frame.sensor.optical.sensor, body, engine, paired_rosters, panel))
    deck = audit.load(panel.ALLOCATION, files)['deck']
    train = live.base.fit.load(files)
    arm, shift = body.Arm(), engine.load_shift()
    table, ids = practice(arm, shift, files)
    assert not (set(train[0][:, 0]) | ids) & {r['id'] for r in deck['assessment']}
    print(slot, table, flush=True)
    agent = Agent(train, arm, shift, table, slot%2 == 1)
    # Start each simulator in a clean process. Only player state crosses blocks.
    for j in range(4):
        proc = get_context('fork').Process(target=block, args=(slot, j, deck, agent, files))
        proc.start()
        proc.join()
        if proc.exitcode:
            raise RuntimeError((j, proc.exitcode))
        path = ROOT/f'play-{slot}-{j}.json.gz'
        state = audit.load(path, files)['state']
        vars(agent.player.gain).update(state['gain'])
        agent.player.memory.n = state['n']
        agent.player.action = state['action']


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
