"""CL1867. Predict encoder changes using only the issued history and earlier receipts.

The first eight active intervals can have an additive response beyond the
stationary actuator impulse. The two parts share posterior uncertainty.
No simulator or stored device observations are imported here.
"""
from dataclasses import dataclass

import numpy as np

HISTORY = 8
WIDTH = 2 * HISTORY
NOISE = .75
CAPACITY = 8


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    covariance: np.ndarray


def prior(impulses, delayed=True, onset=True):
    """Estimate a continuous prior, leaving room beyond the practiced examples."""
    a = np.asarray(impulses, float)
    if a.ndim != 3 or not len(a) or a.shape[1:] != (3, HISTORY) or not np.isfinite(a).all():
        raise ValueError("Expected a finite population of three eight-tap responses")
    if delayed:
        a = np.concatenate([a, a, *(np.pad(a[:, :, :-d], ((0, 0), (0, 0), (d, 0)))
                                     for d in (1, 2))])
    w = np.zeros((3, WIDTH))
    w[:, :HISTORY] = a.mean(axis=0)
    p = np.zeros((3, WIDTH, WIDTH))
    residual = a - w[:, :HISTORY]
    p[:, :HISTORY, :HISTORY] = (np.einsum("tji,tjk->jik", residual, residual) / len(a)
                                + .0025*np.eye(HISTORY))
    if onset:
        p[:, HISTORY:, HISTORY:] = np.eye(HISTORY)
    return Model(w, p)


def receipt(v):
    x = np.asarray(v, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected three finite pitch measurements")
    return x


def weights(log_probability):
    raw = np.exp(log_probability - np.max(log_probability))
    return raw / raw.sum()


def forecast(w, x):
    """Current and two-read cumulative displacement, assuming no further write."""
    first = (w*x).sum(axis=1)
    following = ((w[:, 1:HISTORY] * x[:, :HISTORY-1]).sum(axis=1)
                 + (w[:, HISTORY+1:] * x[:, HISTORY:-1]).sum(axis=1))
    return np.stack([first, first+following])


class Memory:
    """A new response competes with the latest and earlier remembered responses."""

    def __init__(self, initial, mode="full"):
        if mode not in ("full", "pooled", "latest", "reset"):
            raise ValueError("Unknown memory rule")
        self.initial = initial
        self.mode = mode
        self.bank = []
        self.next_id = 0
        self.ongoing = False

    def begin(self):
        if self.ongoing:
            raise RuntimeError("Finish the previous movement first")
        old = self.bank
        if self.mode == "latest":
            old = old[-1:]
        if self.mode == "reset":
            old = []
        add = not old or self.mode != "pooled"
        self.keys = [k for k, _ in old]
        states = [v for _, v in old]
        if add:
            self.keys.append(self.next_id)
            states.append(self.initial)
        self.w = np.stack([state.mean for state in states])
        self.p = np.stack([state.covariance for state in states])
        if old and self.initial.covariance[0, HISTORY, HISTORY]:
            self.p[:len(old), :, HISTORY:, HISTORY:] += .25*np.eye(HISTORY)
        mass = np.ones(len(states))
        if old and add:
            mass[:-1] = .3/len(old)
            mass[-2] += .4
            mass[-1] = .3
        self.log_mass = np.log(mass)
        self.x = np.zeros((3, WIDTH))
        self.age = 0
        self.pending = False
        self.ongoing = True
        self.opening = None

    def estimate(self):
        return np.einsum("n,njk->jk", weights(self.log_mass), self.w)

    def predict(self, issued, *, active=True):
        """Return forecasts before observing the response to this issued change."""
        if not self.ongoing or self.pending:
            raise RuntimeError("One forecast per new command")
        change = receipt(issued)
        if not active and self.opening is not None:
            raise ValueError("Preparation cannot follow activation")
        self.x[:, 1:HISTORY] = self.x[:, :HISTORY-1].copy()
        self.x[:, 0] = change
        self.x[:, HISTORY:] = 0.
        if active:
            if self.opening is None:
                self.opening = self.estimate()
            if self.age < HISTORY:
                self.x[:, HISTORY+self.age] = 1.
            self.age += 1
        self.pending = True
        return forecast(self.estimate(), self.x)

    def controls(self):
        """Preserve the learned state while varying only the active readout."""
        if not self.pending or self.opening is None:
            raise RuntimeError("No active prediction")
        wrong = self.estimate()
        wrong[:, HISTORY:] = np.roll(wrong[:, HISTORY:], HISTORY//2, axis=1)
        return forecast(self.opening, self.x), forecast(wrong, self.x)

    def observe(self, increment):
        if not self.ongoing or not self.pending:
            raise RuntimeError("No issued command awaiting an observation")
        error = receipt(increment) - np.einsum("nji,ji->nj", self.w, self.x)
        projection = np.einsum("njik,jk->nji", self.p, self.x)
        variance = NOISE**2 + np.einsum("nji,ji->nj", projection, self.x)
        # The likelihood uses each pre-update prediction and its uncertainty.
        cost = .5*(np.log(variance)+5.*np.log1p(error**2/(4.*variance)))
        self.log_mass -= cost.sum(axis=1)
        gain = projection / variance[:, :, None]
        self.w += gain * error[:, :, None]
        self.p -= gain[:, :, :, None] * projection[:, :, None, :]
        self.pending = False

    def finish(self):
        if not self.ongoing or self.pending or self.opening is None:
            raise RuntimeError("Need a complete active movement")
        i = int(np.argmax(self.log_mass))
        winner = self.keys[i]
        if winner == self.next_id:
            self.next_id += 1
        keep = self.bank if self.mode == "full" else []
        keep = [item for item in keep if item[0] != winner]
        state = Model(self.w[i].copy(), self.p[i].copy())
        self.bank = (keep+[(winner, state)])[-CAPACITY:]
        self.ongoing = False
        return winner
