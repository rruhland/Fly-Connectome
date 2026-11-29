"""Test whether observed failed approaches distinguish poor joint actions within a familiar context."""

import argparse
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from . import tt136_local_action_credit as dataset
from .tt4_transfer_trial import _hash, _read, _write

ROOT = dataset.ROOT
RULE = ROOT / "readout.protocol.json"
GROUPS = (
    (0.063, 0.090, 0.052),
    (0.32, 0.48, 0.55),
    (0.20,) * 5,
    (0.22,) * 5,
    (0.7,) * 5,
    (0.55,) * 5,
)
SCALE = np.concatenate([np.asarray(q) * np.sqrt(len(q) * len(GROUPS)) for q in GROUPS])


def rule():
    d = dict(
        dataset=_hash(dataset.PLAN),
        state_group_scales=GROUPS,
        state_radius=1.15,
        action_width=0.26,
        min_advantage=0.065,
        max_command_correction=0.32,
        rule="Each neighboring achieved approach contributes at most one observed joint action and final outcome. Compare the current proposed action to actions from successful neighboring approaches. An alternative may be chosen only if two distinct successful approaches and one missed approach have support in the relevant state neighborhood, and the ordinary command resembles an actual miss. Apply a bounded direct joint correction. All distances are public camera/encoder and command history. Compare probability errors across withheld games both with and without the candidate action. Open a sequential physical comparison if including the candidate action improves held Brier error and the rule finds alternative actions in at least two separately missed held games. No trajectory changes are implied by this offline measurement.",
    )
    # Readback compares JSON-compatible data.
    d["state_group_scales"] = [list(a) for a in GROUPS]
    if RULE.exists() and _read(RULE) != d:
        raise ValueError("Changed support test")
    _write(RULE, d)


class Memory:
    def __init__(self, states, actions, labels, groups):
        self.states = states / SCALE
        self.actions = actions[:, :5]
        self.labels = labels.astype(float)
        self.groups = groups
        self.tree = cKDTree(self.states)

    def predict(self, state, actual):
        original = actual[:5]
        ds, ix = self.tree.query(state / SCALE, k=min(len(self.labels), 100))
        # Keep the nearest observation per attained physical approach.
        _, first = np.unique(self.groups[ix], return_index=True)
        first = np.sort(first)[:20]
        ix = ix[first]
        ds = ds[first]
        acts = self.actions[ix]
        labels = self.labels[ix]
        state_w = np.exp(-0.5 * (ds / 0.70) ** 2)
        mean = (state_w @ labels + 0.8) / (state_w.sum() + 1.0)
        commands = [original]
        supported = ds <= 1.15
        winners = supported & (labels > 0.5)
        losses = supported & (labels < 0.5)
        close = np.sqrt(np.mean((acts - original) ** 2, axis=1)) < 0.30
        if winners.sum() >= 2 and (losses & close).any():
            commands.extend(
                original + np.clip(action - original, -0.32, 0.32)
                for action in acts[winners]
            )
        commands = np.asarray(commands)
        delta = acts[:, None, :] - commands[None, :, :]
        weights = state_w[:, None] * np.exp(-0.5 * np.mean(delta**2, axis=2) / 0.26**2)
        rates = (labels @ weights + mean) / (weights.sum(axis=0) + 1.0)
        best = int(np.argmax(rates))
        use = best != 0 and rates[best] - rates[0] >= 0.065
        result = actual.copy()
        if use:
            result[:5] = commands[best]
        return mean, float(rates[0]), result, use


def unpack(path):
    with np.load(path) as f:
        if str(f["plan"]) != _hash(dataset.PLAN):
            raise ValueError("Capture differs from assigned dataset")
        states, actions, labels, tags = (
            f[k] for k in ("states", "actions", "labels", "tags")
        )
    # A terminal loss follows the last success; it is always a distinct experience.
    _, groups = np.unique(np.c_[tags[:, :2], labels], axis=0, return_inverse=True)
    return states, actions, labels, tags, groups


def assess():
    if _read(RULE)["dataset"] != _hash(dataset.PLAN):
        raise ValueError("Changed rule")
    state, action, reward, tags, group = unpack(dataset.BANK)
    policy = Memory(state, action, reward, group)
    x, u, y, tags, groups = unpack(dataset.EVAL)
    by = defaultdict(list)
    for key, motion, paid, tag, g in zip(x, u, y, tags, groups, strict=True):
        v, va, alternative, use = policy.predict(key, motion)
        by[int(g)].append(
            (
                int(tag[0]),
                bool(paid),
                (v - paid) ** 2,
                (va - paid) ** 2,
                use,
                np.max(np.abs(alternative - motion)),
            )
        )
    rows = []
    for values in by.values():
        a = np.asarray(values)
        rows.append(
            dict(
                game=int(a[0, 0]),
                paid=bool(a[0, 1]),
                state_brier=float(a[:, 2].mean()),
                action_brier=float(a[:, 3].mean()),
                changed_ticks=int(a[:, 4].sum()),
                max_action_change=float(a[:, 5].max()),
            )
        )
    state = float(np.mean([r["state_brier"] for r in rows]))
    conditioned = float(np.mean([r["action_brier"] for r in rows]))
    paid = sum(r["changed_ticks"] > 0 and r["paid"] for r in rows)
    failed = sum(r["changed_ticks"] > 0 and not r["paid"] for r in rows)
    _write(
        ROOT / "opportunity.json",
        dict(
            rule=_hash(RULE),
            training=_hash(dataset.BANK),
            assessment=_hash(dataset.EVAL),
            training_offers=len(np.unique(group)),
            held_offers=len(rows),
            held_games=len(np.unique(tags[:, 0])),
            state_brier=state,
            action_brier=conditioned,
            changed_paid=paid,
            changed_failed=failed,
            advance=conditioned < state
            and len({r["game"] for r in rows if not r["paid"] and r["changed_ticks"]})
            >= 2,
            per_offer=rows,
        ),
    )
    print(
        "offers",
        len(rows),
        "Brier",
        state,
        conditioned,
        "changes at paid/failed",
        paid,
        failed,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("rule", "assess"))
    {"rule": rule, "assess": assess}[p.parse_args().stage]()
