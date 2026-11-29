"""Contract checks for forward-only composition; no live arena steps."""
from types import SimpleNamespace

import numpy as np

from scripts.experimental.tt75_forward_install import attach, install


class Flight:
    time = 0.
    bounced = False

    def __init__(self, pv):
        self.pv = pv

    def advance(self, now):
        return self.pv[:3], self.pv[3:]


class Engine:
    def __init__(self):
        self.twin = SimpleNamespace(control_dt=1/60)
        self.calls = []

    def observe(self, *args):
        self.calls.append(args)


class Actor:
    def __init__(self):
        self.engine = Engine()
        self.serial = 4
        self.inputs = []
        self.priors = object()

    def begin(self):
        self.serial += 1

    def step(self, tick, eye, x, q, reference, base):
        self.inputs.append((x, base))
        return self.engine.observe(tick, eye, q, reference)


class Session:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.starts = 0

    def begin(self):
        self.starts += 1

    def fit(self, now):
        return next(self.answers)


def test_disabled_install_has_no_effect_on_callers_factories():
    host = SimpleNamespace(play=object(), MPC=object(), Fragments=object(), resume=object())
    before = vars(host).copy()
    with install(host, enabled=False):
        assert vars(host) == before
    assert vars(host) == before


def test_forward_only_preserves_motor_inputs_and_exact_fallback():
    model = Actor()
    old = np.array([.02, -.6, .9, -.1, -3., 1.])
    new = old + np.array([.001, .002, -.001, .01, -.02, .03])
    angular = np.array([15., -8., 4.])
    estimate = SimpleNamespace(time=0., bounce=None,
        state=lambda now: (new, angular))
    session = Session([None, ((new, angular), estimate)])
    eye = SimpleNamespace(latest=Flight(old), filter=SimpleNamespace())
    x, q, reference, base = old.copy(), np.zeros(6), np.ones(6), np.full(6, .2)
    original_step = model.step.__func__
    original_observe = model.engine.observe.__func__
    priors = model.priors
    with attach(model, session) as audit:
        model.begin()
        assert model.serial == 5 and session.starts == 1
        model.step(0, eye, x, q, reference, base)
        model.step(1, eye, x, q, reference, base)
        assert model.step.__func__ is original_step
        assert model.priors is priors
        assert all(a is x and b is base for a, b in model.inputs)
        assert model.engine.calls[0][1] is eye
        assert model.engine.calls[1][1] is not eye
        assert np.array_equal(model.engine.calls[1][1].latest.advance(1/60)[0], new[:3])
        assert all(a[2] is q and a[3] is reference for a in model.engine.calls)
        assert [d['source'] for d in audit['decisions']] == ['legacy', 'dense']
    assert model.engine.observe.__func__ is original_observe
    assert model.step.__func__ is original_step


def test_disabled_attachment_does_not_start_camera_or_wrap_methods():
    model, session = Actor(), Session([])
    observe = model.engine.observe.__func__
    begin = model.begin.__func__
    with attach(model, session, enabled=False):
        assert model.engine.observe.__func__ is observe
        assert model.begin.__func__ is begin
        model.begin()
    assert session.starts == 0
    assert model.serial == 5
