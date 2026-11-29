"""Apply and update locally supported camera-to-joint corrections in uninterrupted points."""

import argparse
from collections import deque
from contextlib import ExitStack
from shutil import copyfile
from unittest.mock import patch

import numpy as np

from . import tt136_action_value as motor
from . import tt136_local_action_credit as data
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize
from .tt116_validate_memory import read_bank

tt = data.tt
ROOT = data.ROOT
PLAN = ROOT / "live.protocol.json"
OUT = ROOT / "live.json.gz"
BASE = data.ordinary.ROOT / "live-156.npz"


def seal():
    score = _read(ROOT / "opportunity.json")
    if not score["advance"]:
        raise ValueError("The rule did not earn a paid deployment")
    lock = dict(
        assessment=_read(data.PLAN)["assessment"],
        rule=_hash(motor.RULE),
        support=_hash(ROOT / "opportunity.json"),
        training=_hash(data.BANK),
        ordinary_weights=_hash(BASE),
        ordinary=_hash(data.STOCK),
        rule_detail="Start at the exact original #156 state. Test the learned step-level motor association in the next 24 preassigned continuous games. On payment of a real hit and on a genuine terminal miss, store the same causal sensory and motor windows used during training. The ordinary motor memory also continues normally. Every game carries both memories onward. All interventions pass through original absolute joint and signed rate limits. Compare to ordinary points #157–180; no solver truth is used by the readout.",
    )
    if PLAN.exists() and lock != _read(PLAN):
        raise ValueError("Changing physical course")
    _write(PLAN, lock)


class Online:
    def __init__(self):
        x, u, p, _, groups = motor.unpack(data.BANK)
        self.data = {
            k: [
                (s, a, r)
                for s, a, r in zip(
                    x[groups == k], u[groups == k], p[groups == k], strict=True
                )
            ]
            for k in np.unique(groups)
        }
        self.next = int(groups.max()) + 1
        self.bank = motor.Memory(x, u, p, groups)
        self.history = deque(maxlen=140)
        self.changed = []
        self.updates = []

    def begin(self):
        self.history.clear()
        self.changed = []
        self.updates = []

    def observe(self, t, x, q, ref, ordinary, stride, lo, hi, dt):
        u = np.clip((np.clip(ordinary, lo, hi) - ref) / stride, -0.8, 0.8)
        wanted = ordinary
        if len(self.history) >= 2:
            key = data.public_key(x, q, ref, self.history[-2], stride, dt)
            if key is not None:
                state_value, action_value, new_u, changed = self.bank.predict(key, u)
                if changed:
                    proposed = ref + stride * new_u
                    achieved = np.clip(
                        (np.clip(proposed, lo, hi) - ref) / stride, -0.8, 0.8
                    )
                    if np.max(np.abs(achieved - u)) > 1e-9:
                        self.changed.append(
                            dict(
                                tick=t,
                                state=state_value,
                                ordinary=action_value,
                                size=float(np.max(np.abs(achieved - u))),
                            )
                        )
                        u = achieved
                        wanted = proposed
        self.history.append(
            (t, None if x is None else x.copy(), q.copy(), ref.copy(), u.copy())
        )
        return wanted

    def settle(self, paid, stride, dt):
        samples = data.credit(self.history, paid, 0, stride, dt)
        self.history.clear()
        if not samples:
            return
        self.data[self.next] = [(k, u, label) for k, u, label, *_ in samples]
        self.next += 1
        self.updates.append(dict(paid=paid, rows=len(samples)))
        if len(self.data) > 512:
            self.data.pop(min(self.data))
        self.rebuild()

    def arrays(self):
        rows = [
            (x, u, ok, g) for g, examples in self.data.items() for x, u, ok in examples
        ]
        return tuple(np.array(values) for values in zip(*rows, strict=True))

    def rebuild(self):
        self.bank = motor.Memory(*self.arrays())

    def save(self, path):
        keys, actions, labels, groups = self.arrays()
        np.savez_compressed(
            path, states=keys, actions=actions, labels=labels, groups=groups
        )
        return _hash(path)

    def restore(self, path, checksum):
        if _hash(path) != checksum:
            raise ValueError("Different learned local actions")
        with np.load(path) as f:
            x, u, ok, groups = (f[k] for k in ("states", "actions", "labels", "groups"))
        self.data = {
            g: [
                (xx, uu, yy)
                for xx, uu, yy in zip(
                    x[groups == g], u[groups == g], ok[groups == g], strict=True
                )
            ]
            for g in np.unique(groups)
        }
        self.next = int(groups.max()) + 1
        self.rebuild()


def run():
    lock = _read(PLAN)
    if _hash(data.BANK) != lock["training"] or _hash(BASE) != lock["ordinary_weights"]:
        raise ValueError("Changed practice bank")
    cards = lock["assessment"]
    stock = _read(data.STOCK)["rows"][156:180]
    ready = np.asarray(_read(tt.mpc.BANK.with_suffix(".json"))["ready"])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, "local")
    saved = dict(cards=cards, ready=ready.tolist(), plan=_hash(PLAN), rows=[])
    if OUT.exists():
        saved = _read(OUT)
        if saved["plan"] != _hash(PLAN) or saved["cards"] != cards:
            raise ValueError("Different continued schedule")
    start = len(saved["rows"])
    adapt = Online()
    prior = BASE
    expected = stock[0]["memory"]["before"]
    if start:
        prior = ROOT / f"motor-{start % 2}.npz"
        if _hash(prior) != saved["checkpoint_sha256"]:
            raise ValueError("Different chronological motor state")
        adapt.restore(ROOT / f"action-{start % 2}.npz", saved["local_sha256"])
        expected = saved["rows"][-1]["memory"]["after"]
    with tt.school.enabled(), tt.mpc.centered(ready):
        a = tt.mpc.arena()
        cam, rig, stride, lo, hi = tt.mpc.resources(a)
        limits = [stride, lo, hi]
        actor = tt.actor_factory(raw, limits, "stock", held=[c["id"] for c in cards])
        try:
            with np.load(prior) as f:
                actor.serial = int(f["serial"])
                actor.priors.online.clear()
                actor.priors.online.extend(read_bank(f))
            if actor.priors.digest() != expected:
                raise ValueError("Incorrect ordinary starting memory")
            original = actor.step
            keep = actor.priors.keep
            missed = getattr(actor, "missed", None)

            def step(t, eye, x, q, ref, base):
                normal = original(t, eye, x, q, ref, base)
                return adapt.observe(t, x, q, ref, normal, stride, lo, hi, a.control_dt)

            def paid(tape, tag):
                n = keep(tape, tag)
                adapt.settle(True, stride, a.control_dt)
                return n

            def failed(tape):
                if missed is not None:
                    missed(tape)
                adapt.settle(False, stride, a.control_dt)

            with ExitStack() as st:
                st.enter_context(patch.object(actor, "step", step))
                st.enter_context(patch.object(actor.priors, "keep", paid))
                st.enter_context(patch.object(actor, "missed", failed, create=True))
                for i, (card, r) in enumerate(
                    zip(cards[start:], stock[start:], strict=True), start
                ):
                    adapt.begin()
                    result = tt.mpc.play(
                        a,
                        cam,
                        rig,
                        *limits,
                        ready,
                        card,
                        r["shot"],
                        raw,
                        actor,
                        tt.course.OPTIC,
                        "live",
                        240,
                        20,
                    )
                    if i == 0:
                        first = next(
                            (
                                t
                                for t, (l, u) in enumerate(
                                    zip(result["actions"], r["actions"])
                                )
                                if l != u
                            ),
                            None,
                        )
                        if first != (
                            adapt.changed[0]["tick"] if adapt.changed else None
                        ):
                            raise ValueError(
                                "Different policy before the first learned correction"
                            )
                    result.update(
                        local_decisions=adapt.changed, local_updates=adapt.updates
                    )
                    saved["rows"].append(result)
                    if result["score"]["learner"] > 67:
                        copyfile(prior, ROOT / f"record-before-{i + 1}.npz")
                        if i:
                            copyfile(
                                ROOT / f"action-{i % 2}.npz",
                                ROOT / f"record-association-before-{i + 1}.npz",
                            )
                    prior = ROOT / f"motor-{(i + 1) % 2}.npz"
                    saved["checkpoint_sha256"] = tt.course.save(actor, prior)
                    saved["local_sha256"] = adapt.save(
                        ROOT / f"action-{(i + 1) % 2}.npz"
                    )
                    _write(OUT, saved)
                    print(
                        i + 1,
                        card["id"],
                        result["score"]["learner"],
                        len(adapt.changed),
                        len(adapt.updates),
                        flush=True,
                    )
            copyfile(prior, ROOT / "live.npz")
            copyfile(ROOT / f"action-{len(cards) % 2}.npz", ROOT / "local-final.npz")
        finally:
            actor.close()
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()


def report():
    doc = _read(OUT)
    cards = _read(PLAN)["assessment"]
    stock = _read(data.STOCK)["rows"][156:180]
    live = doc["rows"]
    if len(live) != len(stock) or doc["cards"] != cards:
        raise ValueError("Incomplete course")
    out = dict(
        stock=summarize(cards, stock),
        live=summarize(cards, live),
        paired=paired_delta(
            [
                v["score"]["learner"] - u["score"]["learner"]
                for u, v in zip(stock, live, strict=True)
            ]
        ),
        changed_controls=sum(len(r["local_decisions"]) for r in live),
        observed_rewards=sum(int(s["paid"]) for r in live for s in r["local_updates"]),
        observed_misses=sum(
            int(not s["paid"]) for r in live for s in r["local_updates"]
        ),
        shared_offers=matched_subset(stock, live),
    )
    _write(ROOT / "live-results.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "play", "report"))
    {"plan": seal, "play": run, "report": report}[p.parse_args().stage]()
