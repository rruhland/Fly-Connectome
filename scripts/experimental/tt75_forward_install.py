"""Scoped forward-only optics; callers retain their MPC, memory and restorer.

`with install(course.mpc, enabled=True): ordinary_course(args)` wraps only the
existing play entry point. `attach(model, session)` supports a custom physical
prefix/fork host which owns its camera session. Neither API replaces `step`,
Fragments, raw motor inputs, reward credit, save/load or the caller's MPC factory.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt75_observer_adapter as sensing
from .tt83_observer_adapter import PublicTracker
from .tt91_packed_retina import CulledMonoRetina


class Session(sensing.ExposureSession):
    def __init__(self, *args, **kwargs):
        self.points = []
        with patch.object(sensing, 'Retina', CulledMonoRetina):
            super().__init__(*args, **kwargs)

    def begin(self):
        self.points.clear()
        super().begin()

    def capture(self, now):
        point, _, _ = self.retina.capture(now)
        self.flight.ingest(now, point)
        self.next_image += self.retina.period
        self.points.append(dict(time=float(now),
            point=None if point is None else point.tolist()))


@contextmanager
def attach(model, session, *, enabled=True):
    """Install before model.begin/actual prefix; close the session in its host.

    Public observation history must come from that actual prefix. This helper
    does not reset a physical fork, synthesize unseen history or initialize from
    simulator state. Exiting restores the exact original bound methods.
    """
    audit = dict(enabled=bool(enabled), decisions=[])
    if not enabled:
        yield audit
        return
    begin, observe = model.begin, model.engine.observe
    public = None

    def start():
        nonlocal public
        begin()
        public = None
        audit['decisions'].clear()
        session.begin()

    def update(tick, legacy, q, reference):
        nonlocal public
        if public is None:
            public = PublicTracker(legacy)
        else:
            public.legacy = legacy
        now = tick * model.engine.twin.control_dt
        fit = session.fit(now)
        public.update(now, None, fit)
        used = public.dense is not None
        previous = legacy.latest
        pv = None if previous is None else np.r_[*previous.advance(now)].tolist()
        rotation = getattr(getattr(legacy, 'filter', None), 'rotation', None)
        # OpticalClinic._refresh starts angular velocity at zero and overrides
        # it only when the actual tracker supplies this callback.
        old_spin = np.zeros(3).tolist() if not callable(rotation) else None
        note = dict(tick=int(tick), legacy_pv=pv, legacy_spin=old_spin,
            legacy_has_rotation_callback=callable(rotation),
            legacy_time=None if previous is None else float(previous.time),
            legacy_bounced=None if previous is None else bool(previous.bounced),
            source='dense' if used else 'legacy',
            dense_pv=None if not used else np.asarray(fit[0][0]).tolist(),
            dense_spin=None if not used else np.asarray(fit[0][1]).tolist(),
            encoders=q.tolist(), reference=reference.tolist())
        audit['decisions'].append(note)
        # q and reference retain identity. The caller's step and all of its
        # original x/base/motor-memory operations remain entirely untouched.
        return observe(tick, public if used else legacy, q, reference)

    with patch.object(model, 'begin', start), patch.object(model.engine, 'observe', update):
        yield audit


@contextmanager
def install(mpc, *, enabled=False, settings=None):
    """Wrap the currently installed ordinary play; never replace MPC/Fragments.

    Full games use fresh physical/camera resources exactly as the qualified
    TT75 runner. A custom contact-fork host should instead use attach() on its
    existing actor and actual exposure session.
    """
    if not enabled:
        yield
        return
    if settings is None:
        import json
        settings = json.loads(Path('artifacts/tt75/protocol.json').read_text())['settings']
    ordinary = mpc.play

    def play(*pos, **kwargs):
        arena = mpc.arena()
        wide, rig, stride, lower, upper = mpc.resources(arena)
        session = None
        try:
            if not all(np.array_equal(a, b) for a, b in zip((stride, lower, upper), pos[3:6])):
                raise ValueError('Forward optics changed ordinary physical installation')
            session = Session(arena, rig, wide, settings)
            model = pos[10]
            step = getattr(model.step, '__func__', model.step)
            priors = model.priors
            with attach(model, session) as audit:
                row = ordinary(arena, wide, rig, stride, lower, upper, *pos[6:], **kwargs)
            row['forward_optics'] = dict(session.stats(), **audit, public_points=session.points,
                counts={name: sum(d['source']==name for d in audit['decisions']) for name in ('dense','legacy')},
                policy_step_unchanged=step is getattr(model.step, '__func__', model.step),
                memory_object_unchanged=priors is model.priors,
                caller_factory_and_restorer_unmodified=True)
            return row
        finally:
            if session is not None:
                session.close()
            if wide.renderer._gl_context is not None:
                wide.renderer._gl_context.make_current()
            wide.close()
            arena.close()

    with patch.object(mpc, 'play', play):
        yield
