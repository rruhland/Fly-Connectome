"""Assign a supervised physical outcome to direct commands following a short public sensor history."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from . import tt111_continual_retention as ordinary
from . import tt124_regulation_season as teacher
from . import tt132_sensor_action_recall as recall
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_turn_time import turn_time

tt = teacher.tt
ROOT = Path("artifacts/tt136_local_action_credit")
PLAN = ROOT / "protocol.json"
BANK = ROOT / "training.npz"
EVAL = ROOT / "assessment.npz"
STOCK = ordinary.ROOT / "live.json.gz"
PRACTICE = 36
HELD = 24


def seal():
    d = _read(teacher.PLAN)
    games = _read(ordinary.PLAN)["practice"]
    school = _read(teacher.OUT)["rows"][:PRACTICE]
    if len(school) != PRACTICE or d["cards"][:PRACTICE] != games[120:156]:
        raise ValueError("Expected assigned 36 paid teacher games")
    design = dict(
        practice=d["cards"][:PRACTICE],
        assessment=games[156 : 156 + HELD],
        stock=_hash(STOCK),
        teacher_plan=_hash(teacher.PLAN),
        rule="Acquire both rewarded and missed approaches using only stereo ball estimates, joint positions, and the arm's own immediately preceding issued actions. Each of 36 ordinary full teaching games was played by TT124 using expanded search. All offers count. Hold the next 24 release-disjoint ordinary games aside. Before paying for a changed course, test whether the recent public sensory and control history offers local support for both a historically losing ordinary action and a different historically successful motion. Use only the public sensor and command prefix before a decision. Replay initial states chronologically and check that labels correspond to actual terminals. An offline supported opportunity is not an improvement in game score.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Changing assigned learning stream")
    _write(PLAN, design)


def public_key(x, q, ref, past, stride, dt):
    if x is None or past[1] is None or not (-1.68 < x[1] < -0.5) or past[1][4] >= -0.9:
        return None
    state = recall.feature(x, q, ref)
    if state is None:
        return None
    cmd_history = (ref - past[3]) / stride / 2
    return np.r_[state, (q[:5] - past[2][:5]) / (2 * dt), cmd_history[:5]]


def credit(history, paid, reward, stride, dt):
    buf = list(history)
    if paid:
        hit = turn_time([(t, x) for t, x, *_ in buf])
    else:
        inside = [
            t
            for t, x, *_ in buf
            if x is not None and x[4] < -0.9 and -1.65 < x[1] < -0.65
        ]
        hit = inside[-1] + 1 if inside else None
    if hit is None:
        return []
    samples = []
    for k, (t, x, q, ref, u) in enumerate(buf):
        if k < 2 or not hit - 30 <= t <= hit + 1:
            continue
        key = public_key(x, q, ref, buf[k - 2], stride, dt)
        if key is not None:
            samples.append((key, u.copy(), paid, reward, t))
    return samples


def episode(a, cam, rig, limits, ready, card, row):
    a.launch(row["shot"], card=card)
    a.partner.reset(seed=card["seed"])
    eye = tt.mpc.Vision(rig, a.control_dt, raw=True)
    eye.eye = tt.mpc.LearnedOptics(eye.eye, tt.course.OPTIC)
    stride, low, high = limits
    ref = ready.copy()
    history = deque(maxlen=140)
    collected = []
    reward = 0
    open_receive = False

    for t, u0 in enumerate(row["actions"]):
        q = a.joints.copy()
        x = tt.mpc.observed(eye, t, cam.capture() if t % 2 == 0 else None, q)
        u = np.asarray(u0)
        history.append((t, x, q, ref.copy(), u))
        ref = np.clip(ref + u * stride, low, high)
        _, _, done, capped, info = a.exchange(u, tt.mpc.FAR_COMMAND)
        for e in info["events"]:
            if e["kind"] == "legal_return" and e["side"] == -1:
                open_receive = True
            if e["kind"] == "legal_return" and e["side"] == 1:
                scored = tt.mpc.audit(a.events, opening_side=1)["learner"]
                if scored > reward:
                    reward = scored
                    collected.extend(
                        credit(history, True, reward, stride, a.control_dt)
                    )
                    history.clear()
                open_receive = False
    if open_receive and done:
        collected.extend(credit(history, False, reward, stride, a.control_dt))
    if reward != row["score"]["learner"] or not recall.pilot.same_trace(
        a.events, row["events"]
    ):
        raise ValueError("Passive sensor collection diverged from the physical game")
    return collected


def collect(split):
    d = _read(PLAN)
    dest = BANK if split == "practice" else EVAL
    rows = (
        _read(teacher.OUT)["rows"][:PRACTICE]
        if split == "practice"
        else _read(STOCK)["rows"][156 : 156 + HELD]
    )
    cards = d[split]
    if len(rows) != len(cards) or (
        split == "assessment" and _hash(STOCK) != d["stock"]
    ):
        raise ValueError("Changed held assignments")
    ready = np.asarray(_read(tt.mpc.BANK.with_suffix(".json"))["ready"])
    values, actions, labels, tags = [], [], [], []
    with tt.school.enabled(), tt.mpc.centered(ready):
        a = tt.mpc.arena()
        cam, rig, *limits = tt.mpc.resources(a)
        try:
            for j, (card, row) in enumerate(zip(cards, rows, strict=True)):
                samples = episode(a, cam, rig, limits, ready, card, row)
                for key, action, paid, score, tick in samples:
                    values.append(key)
                    actions.append(action)
                    labels.append(paid)
                    tags.append((j, score, tick))
                print(j + 1, card["id"], len(samples), flush=True)
        finally:
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()
    np.savez_compressed(
        dest,
        states=np.array(values),
        actions=np.array(actions),
        labels=np.array(labels),
        tags=np.array(tags),
        plan=_hash(PLAN),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "practice", "assessment"))
    args = p.parse_args()
    if args.stage == "plan":
        seal()
    else:
        collect(args.stage)
