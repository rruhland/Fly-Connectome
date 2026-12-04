"""Continuous predictive-state observer and direct joint readout, without BP.

The deployment observer consumes only the current public key and its own
previously issued command. Future commands/encoders supervise training only.
"""
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import solve

from .tt487_teacher_residual import Observation

ROOT = Path('artifacts/tt499_predictive_state')
RANK, OBS_WIDTH, ACTION_WIDTH = 12, 64, 256
RIDGE, MAX_STATE_NORM = .20, .98
DT, HORIZON = 1/60, 5


def regression(x, y, weight):
    gram = x.T@(weight[:, None]*x)
    gram.flat[::len(gram)+1] += RIDGE
    return solve(gram, x.T@(weight[:, None]*y), assume_a='pos')


class Features:
    def __init__(self, model):self.model = model

    @classmethod
    def fit(cls, x, width, seed):
        rng = np.random.default_rng(seed)
        return cls(dict(center=x.mean(0), scale=np.maximum(x.std(0), .15),
            projection=rng.normal(size=(x.shape[1], width))*1.5/np.sqrt(x.shape[1]),
            bias=rng.uniform(-1., 1., width)))

    def apply(self, x):
        m = self.model
        z = np.clip((np.atleast_2d(x)-m['center'])/m['scale'], -6., 6.)
        return np.c_[np.ones(len(z)), z, np.tanh(z@m['projection']+m['bias'])]


def history(public, action, observation):
    """Predictive-state identification history; all commands strictly precede t."""
    n = len(public)
    lag2 = public[np.maximum(np.arange(n)-2, 0)]
    lag5 = public[np.maximum(np.arange(n)-5, 0)]
    prev = np.vstack((np.zeros((1, 5)), action[:-1]))
    prev2 = np.vstack((np.zeros((2, 5)), action[:-2]))[:n]
    return np.c_[observation, public-lag2, public-lag5, prev, prev2]


def replay(observer, observation, action):
    """Causal estimated state, never initialized/reset from its future target.

    In archived replay the observed motion and previous actually issued action
    are the TEACHER's. This is not an autonomous physical student rollout.
    """
    state = np.zeros(RANK)
    previous = np.zeros(5)
    out = []
    for phi, issued in zip(observation, action, strict=True):
        state = state@observer['A'] + phi@observer['B'] + previous@observer['C']
        out.append(state.copy());previous = issued
    return np.asarray(out)


def train(tapes, include_encoder):
    """One fixed rank/feature/regularization fit; no parameter selection."""
    keys = np.concatenate([d['keys'] for d in tapes])
    feature = Features.fit(keys, OBS_WIDTH, 49961)
    phi = [feature.apply(d['keys']) for d in tapes]
    past = [history(d['keys'], d['u'], f) for d, f in zip(tapes, phi, strict=True)]
    weights = [(.35+np.minimum(1., abs(d['u']).mean(1)/.20))/len(d['keys']) for d in tapes]
    total = sum(len(d['keys']) for d in tapes)
    weights = [w*total/len(tapes) for w in weights]
    X = np.concatenate([v[:-HORIZON] for v in past])
    F = np.concatenate([d['future'][:, :45 if include_encoder else 25] for d in tapes])
    w = np.concatenate([v[:-HORIZON] for v in weights])
    center = np.average(F, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((F-center)**2, axis=0, weights=w)), .10)
    future = (F-center)/scale
    predict = regression(X, future, w)
    gram = X.T@(w[:, None]*X)
    value, vectors = np.linalg.eigh(predict.T@gram@predict)
    basis = vectors[:, -RANK:]
    norm = np.sqrt(np.maximum(value[-RANK:]/w.sum(), 1.e-8))
    target_map = (predict@basis)/norm
    target = [p@target_map for p in past]
    observer_x, observer_y = [], []
    for h, f, d in zip(target, phi, tapes, strict=True):
        previous_h = np.vstack((np.zeros((1, RANK)), h[:-1]))
        previous_u = np.vstack((np.zeros((1, 5)), d['u'][:-1]))
        observer_x.append(np.c_[previous_h, f, previous_u])
        observer_y.append(h)
    ow = np.concatenate(weights)
    observer_coef = regression(np.concatenate(observer_x), np.concatenate(observer_y), ow)
    raw_A = observer_coef[:RANK]
    u, sv, v = np.linalg.svd(raw_A, full_matrices=False)
    A = (u*np.minimum(sv, MAX_STATE_NORM))@v
    observer = dict(A=A, B=observer_coef[RANK:RANK+phi[0].shape[1]], C=observer_coef[-5:])
    estimated = [replay(observer, f, d['u']) for d, f in zip(tapes, phi, strict=True)]
    actor_x = []
    for d, h in zip(tapes, estimated, strict=True):
        prev = np.vstack((np.zeros((1, 5)), d['u'][:-1]))
        actor_x.append(np.c_[d['keys'], h, prev])
    actor_x = np.concatenate(actor_x)
    action_feature = Features.fit(actor_x, ACTION_WIDTH, 49962)
    actor_y = np.concatenate([d['u']-d['base_u'] for d in tapes])
    coef = regression(action_feature.apply(actor_x), actor_y, ow)
    # A separate linear decoder scores the information retained in the causal
    # observer; its future targets are never exposed to the actor at runtime.
    valid_state = np.concatenate([h[:-HORIZON] for h in estimated])
    information = regression(np.c_[np.ones(len(valid_state)), valid_state],
        np.concatenate([d['future'] for d in tapes]), w)
    model = dict(observation=feature.model, action_feature=action_feature.model,
        observer=observer, action_coef=coef, information=information)
    audit = dict(rows=total, target_dimensions=F.shape[1], rank=RANK,
        raw_state_operator_norm=float(sv.max()), bounded_state_operator_norm=float(np.linalg.norm(A, 2)),
        training_state_rms=float(np.sqrt(np.mean((np.concatenate(estimated)-np.concatenate(target))**2))),
        future_decoder_dimensions=45, width=ACTION_WIDTH,
        observer_input='Current public key and actual previously issued command; zero state at reset.')
    return model, audit


def predict(model, tape):
    obs = Features(model['observation']).apply(tape['keys'])
    states = replay(model['observer'], obs, tape['u'])
    previous = np.vstack((np.zeros((1, 5)), tape['u'][:-1]))
    features = Features(model['action_feature']).apply(np.c_[tape['keys'], states, previous])
    action = np.clip(tape['base_u']+features@model['action_coef'], tape['low_u'], tape['high_u'])
    information = np.c_[np.ones(len(states)), states]@model['information']
    return action, information


def save(path, model):
    arrays = {f'{name}_{k}': v for name in ('observation', 'action_feature', 'observer')
              for k, v in model[name].items()}
    arrays.update(action_coef=model['action_coef'], information=model['information'])
    np.savez_compressed(path, **arrays)


def load(path):
    with np.load(path) as z:
        model = {name: {k: z[f'{name}_{k}'].copy() for k in names} for name, names in (
            ('observation', ('center', 'scale', 'projection', 'bias')),
            ('action_feature', ('center', 'scale', 'projection', 'bias')),
            ('observer', ('A', 'B', 'C')))}
        model.update(action_coef=z['action_coef'].copy(), information=z['information'].copy())
    return model


class Player:
    def __init__(self, path):
        self.model = load(path)
        self.observation_feature = Features(self.model['observation'])
        self.action_feature = Features(self.model['action_feature'])
        self.reset()

    def reset(self):
        self.public = Observation()
        self.state = np.zeros(RANK)
        self.previous_u = np.zeros(5)
        self.armed = False
        self.calls, self.cpu = 0, 0.

    def command(self, x, q, ref, stride, lo, hi):
        clock = process_time()
        base = self.public.base(x, q).copy()
        key = self.public.key(x, q, ref, base)
        phi = self.observation_feature.apply(key)[0]
        o = self.model['observer']
        self.state = self.state@o['A']+phi@o['B']+self.previous_u@o['C']
        output = np.clip((np.clip(base, lo, hi)-ref)/stride, -.8, .8)
        self.armed |= x is not None and x[4] < -.9
        if self.armed:
            f = self.action_feature.apply(np.r_[key, self.state, self.previous_u])[0]
            output[:5] += f@self.model['action_coef']
        output = np.clip(output, np.maximum(-.8, (lo-ref)/stride), np.minimum(.8, (hi-ref)/stride))
        # This is the final actually issued control, never the expert/decoder's
        # action or the unclipped intended reference.
        self.previous_u = output[:5].copy()
        self.calls += 1;self.cpu += process_time()-clock
        return output
